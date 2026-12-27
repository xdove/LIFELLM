#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		train_causallm.py
@Time    :   	2024/12/17 16:26:19
@Author  :   	Yong Bai
@Contact :   	baiyong at genomics.cn
@License :   	(C)Copyright 2023-2024, Yong Bai

    Licensed under the Apache License, Version 2.0 (the 'License');
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an 'AS IS' BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

@Desc    :   	 training script

"""

import copy
import sys
import os
import logging
import math
import torch.nn.functional as F


import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import torch
import datasets
from transformers import (
    HfArgumentParser,
    set_seed,
    EvalPrediction,
    PreTrainedModel,
    AutoModelForSequenceClassification
)
import transformers
from transformers.utils import check_min_version
from transformers.trainer_utils import get_last_checkpoint

import evaluate

sys.path.append('..')

from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from training.data_config import GenoMixDataConfig
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from genomix.data_builder.datasets import (
    GenoMixDataIterableDatasetV1,
    GenoMixDataIterableDatasetV2,
    GenoMixDataDataset,
    GenoMixTextFileDataset,
    ceate_hg_dataset,
)
from genomix.data_builder.data_collator import GenoMixDataCollatorForCausalLM

from genomix.models.genomix_modeling import (GenoMixForCausalLM,GenoMixForMaskedLM)
from genomix.models.genomix_config import (
    GenoMixConfig,
    GenoMixMamba2SSMConfig,
    GenoMixAttnConfig,
    GenoMixMoEConfig,
    GenoMixLongTermConfig,
    GenoMixInputEmbeddingConfig,
    GenoMixMamba2InitializerConfig,
    GenoMixMamba2BiDirectionalConfig,
    GenoMixDwonstreamingTaskConfig,
)
from genomix.trainer.trainer import GenoMixTrainer
from torch.utils.data import DataLoader,Dataset
from datasets import load_from_disk
from typing import Optional
import torch.nn as nn

from peft import get_peft_model, LoraConfig, PeftModel, PeftConfig

TRITON_CACHE_DIR = "/tmp/.triton/cache"

logger = logging.getLogger(__name__)


def main():
    parser = HfArgumentParser((
        GenoMixTrainingConfig,
    ))

    training_args, = parser.parse_args_into_dataclasses()
    

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if training_args.should_log:
        # The default of training_args.log_level is passive, 
        # so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()
    log_level = training_args.get_process_log_level() # log_level = 20
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    set_seed(training_args.seed)

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )

    
    model_max_length = training_args.model_input_max_len

    
    ################################################################################
    # load tokenizer
    ################################################################################
    # This is only used for save the tokenizer once the training is done.
    # because we have already tokenized the data, we don't need to train the tokenizer
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = model_max_length,
        add_bos_token = False,
        add_eos_token = False,
    ))

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_SVN_1024_best_410"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    #print(tokenized_dataset_dir)
    #clm_tokenized_ds = load_dataset(tokenization_config.tokenized_dataset_dir)
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    
    train_dataset = clm_tokenized_ds["train"] 

    eval_dataset = clm_tokenized_ds["val"]
    
    
    train_dataset = train_dataset.select_columns(['input_ids', 'input_ner', 'location'])
    eval_dataset = eval_dataset.select_columns(['input_ids', 'input_ner', 'location'])

    if training_args.do_eval:
        if training_args.max_eval_samples is not None:
            if use_streaming:
                eval_dataset = eval_dataset.take(training_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))

        
        # preprocess logits for metric when evaluation
        def preprocess_logits(logits, labels):
            if isinstance(logits, tuple):
                # Depending on the model and config, logits may contain extra tensors,
                # like past_key_values, but logits always come first
                logits = logits[0]

            # NOTE: important:
            # https://discuss.huggingface.co/t/evalprediction-returning-one-less-prediction-than-label-id-for-each-batch/6958/6
            # https://github.com/huggingface/transformers/blob/198c335d219a5eb4d3f124fdd1ce1a9cd9f78a9b/src/transformers/trainer.py#L2647
            #
            # if isinstance(outputs, dict):
            #     logits = tuple(v for k, v in outputs.items() if k not in ignore_keys + ["loss"])
            # else:
            #     logits = outputs[1:]
            #
            # NOTE: This will discard the first element if your outputs is not a dictionary. 
            # My original outputs is a tensor and I wrap it to a dictionary to solve the question.
            #

            # print(f"logits shape: {logits.shape}")
            # >>> logits shape: torch.Size([68, 1024, 16]) # (batch_size, seq_len, vocab_size)

            return logits.argmax(dim=-1)
        
        metric_acc = evaluate.load("../training/metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):
            # for evaluation          
            preds, labels = eval_preds

            # >>> preds shape: torch.Size([68, 1024]) # (batch_size, seq_len)
            # >>> labels shape: torch.Size([68, 1024]) # (batch_size, seq_len)

            # preds have the same shape as the labels, after the argmax(-1) has been calculated
            # by preprocess_logits_for_metrics but we need to shift the labels
            labels = labels[:, 1:].reshape(-1)
            preds = preds[:, :-1].reshape(-1)
            return metric_acc.compute(predictions=preds, references=labels)
    
    ############################################################################
    # config model start
    ############################################################################
    
    d_model = training_args.model_embedding_dim
    d_intermediate = d_model * 2
    # NOTE: this is the number of layers in the backbone
    lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers 
    #n_layers = training_args.model_n_layers                  # recommended a number that is divisible by 4                       
    ssm_headdim = d_model // 8 
    assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"
    
    attn_num_heads = 8
    attn_head_dim = d_model // attn_num_heads
    attn_rotary_emb_dim = min(attn_head_dim, 64)    # 64 is the max rotary emb dim
    
    # if bidirectional is True, then using MLM
    bidirectional = True

    # MOE layer config
    moe_num_experts = training_args.model_moe_num_experts
    moe_num_experts_per_tok = training_args.model_moe_num_experts_per_tok
    router_aux_loss_coef=training_args.model_router_aux_loss_coef

    input_embedding_cfg = GenoMixInputEmbeddingConfig(
        use_tabular_embedding=False,
    )
    bidirectional_cfg = GenoMixMamba2BiDirectionalConfig(
        bidirectional=bidirectional,
        bidirectional_strategy='add',
    )
    
    long_term_cfg = GenoMixLongTermConfig(
        # enable_long_term= True if model_max_length > 2014 * 10 else False,
        # lt_conv_sampling_rate=model_max_length // (1024 * 10),
        lt_conv_sampling_rate=training_args.model_lt_sampling_rate,   # conv1d kernel size 
        lt_init_encoder_d_intermediate=d_intermediate,
        lt_conv_groups= d_model,
        lt_conv_ds_kernel_size = training_args.model_lt_conv_ds_kernel_size,
        lt_conv_bias = False,
    )

    ssm_cfg = GenoMixMamba2SSMConfig(
        d_state=64,
        headdim=ssm_headdim,
    )
    attn_cfg = GenoMixAttnConfig(
        num_heads=attn_num_heads,
        head_dim=attn_head_dim,
        rotary_emb_dim=attn_rotary_emb_dim,
    )
    moe_cfg = GenoMixMoEConfig(
        moe_num_experts=moe_num_experts,
        moe_num_experts_per_tok=moe_num_experts_per_tok,
        moe_d_intermediate=d_intermediate,
    )
    initializer_cfg = GenoMixMamba2InitializerConfig(
        initializer_range=0.1,
        rescale_prenorm_residual=True,
    )
    downstreaming_task_cfg = GenoMixDwonstreamingTaskConfig(
        hidden_dropout_prob=0.1,
    )

   
    attn_layer_idx = []
    ffn_layer_idx = []
    moe_layer_idx = []

    # add attn layers 
    attn_layer_idx_interval = 4             # default 4
    ffn_idx_in_block_divisible_by = 1       # default 2, None means only attn layer has ffn layer
    moe_idx_in_block_divisible_by = 4       # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

    assert attn_layer_idx_interval >= moe_idx_in_block_divisible_by, 'MoE layer index must be less than Attn layer index'

    if attn_layer_idx_interval is not None and isinstance(attn_layer_idx_interval, int):
        idx1 = np.arange(0, n_layers, attn_layer_idx_interval)[1:]
        idx2 = np.arange(0, len(idx1))
        attn_idx = idx1 + idx2
        attn_idx = attn_idx[attn_idx<n_layers]
        attn_layer_idx = attn_idx.tolist()
        ffn_layer_idx = copy.deepcopy(attn_layer_idx)   # each attn layer must be followed by a ffn layer


    # mamba2 layer block idx
    extend_idx = np.array([-1] + attn_layer_idx + [n_layers])
    backbone_block_idx_start = extend_idx[:-1] + 1
    backbone_block_idx_end_inclusive = extend_idx[1:] - 1
    backbone_blocks_idx = tuple(zip(backbone_block_idx_start, backbone_block_idx_end_inclusive)) 
    end_1, end_2 = backbone_blocks_idx[-1]
    if end_1 > end_2:
        backbone_blocks_idx = backbone_blocks_idx[:-1]

    for layer_idx_start, layer_idx_end in backbone_blocks_idx:
        i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
        if layer_idx_start < n_layers:
            if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
                i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
                moe_layer_idx.extend(i_moe_idx.tolist())
            if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
                i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
                ffn_layer_idx.extend(i_ffn_idx.tolist())
    ffn_layer_idx = (np.array(ffn_layer_idx)[~np.in1d(np.array(ffn_layer_idx), np.array(moe_layer_idx))]).tolist()
    if len(ffn_layer_idx) > 0 and len(moe_layer_idx)>0:
        ffn_layer_idx = list(set(ffn_layer_idx)-set(moe_layer_idx))
        ffn_layer_idx = sorted(ffn_layer_idx)
        moe_layer_idx = sorted(moe_layer_idx)

    logger.info(f"number of layers: {n_layers}")
    logger.info(f"backbone_blocks_idx (end inclusive): {backbone_blocks_idx}")
    logger.info(f"attn_layer_idx: {attn_layer_idx}")
    logger.info(f"ffn_layer_idx: {ffn_layer_idx}")
    logger.info(f"moe_layer_idx: {moe_layer_idx}")

    ############################################################################
    # config model end
    ############################################################################
    
    genomix_config = GenoMixConfig(
        vocab_size=tokenization.tokenizer.vocab_size,
        d_model =d_model,
        d_intermediate=d_intermediate,
        n_layers = n_layers,

        enable_long_term= training_args.model_enable_lt_sampling,
        lt_pre_n_layers=lt_pre_n_layers,
        lt_post_n_layers=lt_post_n_layers,

        pad_token_id=tokenization.tokenizer.pad_token_id,
        bos_token_id=tokenization.tokenizer.bos_token_id,
        eos_token_id=tokenization.tokenizer.eos_token_id,

        attn_layer_idx = attn_layer_idx,
        ffn_enable_layer_idx = ffn_layer_idx,
        moe_layer_idx=moe_layer_idx,

        router_aux_loss_coef = router_aux_loss_coef,

        output_hidden_states = False,
        output_router_logits=True if len(moe_layer_idx)>0 else False,

        is_causal=not bidirectional,

        input_embedding_cfg=input_embedding_cfg.to_dict(),
        bidirectional_cfg=bidirectional_cfg.to_dict(),
        long_term_cfg=long_term_cfg.to_dict(),
        
        ssm_cfg=ssm_cfg.to_dict(),
        attn_cfg=attn_cfg.to_dict(),
        moe_cfg=moe_cfg.to_dict(),
        initializer_cfg=initializer_cfg.to_dict(),
        downstreaming_task_cfg = downstreaming_task_cfg.to_dict(),
    )   
    ############################################################################
    # config model end
    ############################################################################
    genomix_masked_model = GenoMixForMaskedLM(
        genomix_config
    )


    ############################################################################
    # config  fine tuneing mode
    ############################################################################
    class GenomixWithClassificationHead(PreTrainedModel):
        config_class =  GenoMixConfig
        def __init__(self, config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):
            super().__init__(config, **kwargs)

            if model_name_or_path is None:
                raise ValueError("Model name or path must be provided.")
            else:
                state_dict = torch.load(model_name_or_path, map_location=torch.device(training_args.device))
            #state_dict = torch.load(model_path_full, map_location=torch.device(training_args.device))
            #model_dict = mlm_model.state_dict()
            #logger.info(f"state_dict is {state_dict.keys()}")
            
            self.model = genomix_masked_model
            #config = PeftConfig.from_pretrained("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_combine/combine_T2T/genomix-masked_lm-1024-sr2-ks2/checkpoint-3000/pytorch_model.bin")
            lora_rank=8
            #lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
            lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
           
            # 如果要合并适配器到基础模型(永久改变基础模型)
            #model = model.merge_and_unload()
            #self.model.load_state_dict(new_state_dict)
            self.model = get_peft_model(self.model, lora_config)
            #print(f"Loading pre-trained model's weight is: {state_dict}")
            # Load the pre-trained model
            #print(self.model.named_modules())
        
            # Classification head
            hidden_size = config.d_model
            self.fc1 = nn.Linear(hidden_size, hidden_size)
            self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
            self.activation = nn.ReLU()  
            self.dropout = nn.Dropout(0.1)
            self.fc2 = nn.Linear(hidden_size, 2)  

        def forward(self, input_ids, attention_mask: Optional[torch.Tensor]=None, labels=None, location=None, input_ner=None, return_dict=False):
            #print(input_ids)
            # Get model outputs

            #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)   # 
            outputs = self.model(input_ids=input_ids, return_dict=True) 
            
            last_hidden_state = outputs.last_hidden_state

        
            x = self.fc1(last_hidden_state)
                #print(x)
            #print(x)
            x = self.layernorm(x)
            #print(x)
            x = self.activation(x)
            #print(x)
            x = self.dropout(x)
            #print(x)
            logits = self.fc2(x)
            #print(logits.shape)

            return logits
            
        def save_pretrained(self, save_directory, config_file_name="adapter_config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            print(f"save_directory:{save_directory}")
            
            model_path = os.path.join(save_directory, model_file_name)
            super().save_pretrained(save_directory)
        
           
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
    #
    # when calling torch.compile(), there raise an error:
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/site-packages/torch/_inductor/runtime/hints.py", line 36, in <module>
    # [rank8]:     attr_desc_fields = {f.name for f in fields(AttrsDescriptor)}
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/dataclasses.py", line 1198, in fields
    # [rank8]:     raise TypeError('must be called with a dataclass type or instance') from None
    # [rank8]: TypeError: must be called with a dataclass type or instance
    #
    # opt_genomix_causallm_model = torch.compile(genomix_causallm_model, mode='max-autotune')

    logger.info(f"device: {genomix_masked_model.device}")
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")

    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")


    

    # Initialize our Trainer
    from transformers import DataCollatorForLanguageModeling
    
    data_collator = DataCollatorForLanguageModeling(tokenization.tokenizer, mlm=False)
    
 
    my_dataset = eval_dataset
    print(len(my_dataset))
    dataloader = DataLoader(my_dataset, batch_size=100, shuffle=False, collate_fn=data_collator)
    
    last_checkpoint = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_combine/combine_T2T/genomix-masked_lm-1024-sr2-ks2/nonmask_result/checkpoint-7000"
    right = 0
    total = 0
    for batch in enumerate(dataloader):
        #print(batch)
        input_ids = batch[1]['input_ids'].to(training_args.device)
        #attention_mask = batch['attention_mask'].to(training_config.device)
        #print(f"ref_input_ids:{input_ids}")
        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(last_checkpoint, model_file_name)
    
        #if not os.path.isfile(model_path_full):
        #    raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
    
        mlm_model = GenomixWithClassificationHead(
            config=genomix_config, 
            model_name_or_path=model_path_full,
            #find_unused_parameters=find_unused_parameters
    ) 
            
        
        state_dict = torch.load(model_path_full, map_location=torch.device(training_args.device))
        mlm_model.load_state_dict(state_dict)
        mlm_model.to(training_args.device)
        with torch.no_grad():
            #train_result = trainer.train(resume_from_checkpoint=checkpoint, ignore_keys_for_eval=["aux_loss"])
            model_output = mlm_model(input_ids=input_ids, return_dict=True)
        if isinstance(model_output, tuple):
            print(f"model_output is tuple")
            logits = model_output[0]
        else:
            logits = model_output
        print(logits)
        probabilities = F.softmax(logits, dim=-1)
        print(probabilities)
        #positive_probabilities = probabilities[:, 1]
        predictions = torch.argmax(probabilities, dim=-1)
        #predictions = predictions.reshape(-1)
        print(predictions[predictions !=0])
        print(predictions.shape)
        print(torch.nonzero(predictions))
        location = batch[1]['location'].to(training_args.device)
        vali = []
        for row in range(predictions.size(0)):
            vali.append(predictions[row,location[row]])
        print(vali)
        input_ner = batch[1]['input_ner'].to(training_args.device)
        

        #input_ner = input_ner.reshape(-1)
        mask = input_ner != 0
        snv_labels = input_ner[mask]
        snv_logits = predictions[mask]
        print(f"snv_labels shape is :{snv_labels}   ;snv_logits shape is :{snv_logits}")
        right += torch.sum((snv_labels == snv_logits).float()).item()
        total += snv_labels.numel()
        '''
        prediction = predictions[:,:-1]
        print(input_id.shape)
        print(prediction.shape)
        position = input_id==prediction
        print(position)
        n_pos_same = torch.sum(position).item()
        print(n_pos_same)
        '''
        logger.info(f"prediction acc is: {right/total}")

        #pred_results['label'].extend(label.cpu().numpy())
        #pred_results['pred'].extend(predictions.cpu().numpy())
        #pred_results['positive_probabilities'].extend(positive_probabilities.cpu().numpy())
   

    logger.info("<<<<<<<<<<<<<<<<Done")




if __name__ == "__main__":
    # just used for triton cache
    # os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR

    # if not os.path.exists(TRITON_CACHE_DIR):
    #     os.makedirs(TRITON_CACHE_DIR, mode=0o777, exist_ok=True)

    main()



