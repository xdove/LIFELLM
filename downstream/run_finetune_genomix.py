#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		run_finetune_genomix.py
@Time    :   	2025/02/19 16:22:00
@Author  :   	dove xiao 
@Contact :   	dove xiao at genomics.cn
@License :   	(C)Copyright 2023-2024, Yong Bai

                Licensed under the Apache License, Version 2.0 (the "License");
                you may not use this file except in compliance with the License.
                You may obtain a copy of the License at

                    http://www.apache.org/licenses/LICENSE-2.0

                Unless required by applicable law or agreed to in writing, software
                distributed under the License is distributed on an "AS IS" BASIS,
                WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
                See the License for the specific language governing permissions and
                limitations under the License.

@Desc    :   	

Adapted from:
https://github.com/huggingface/transformers/blob/main/examples/pytorch/language-modeling/run_clm.py

"""

import logging
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import math
from pathlib import Path
import sys
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from transformers import Trainer
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
from transformers.optimization import get_scheduler
import torch.nn.functional as F
# import this FIRST, before anything from the pytorch or transformer libraries.
# ------------------------
# huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
# To disable this warning, you can either:
#   - Avoid using `tokenizers` before the fork if possible
#   - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
# ------------------------
# Caused by fast tokenizer in streaming mode or DataCollatorForLanguageModeling
# See: https://stackoverflow.com/questions/62691279/how-to-disable-tokenizers-parallelism-true-false-warning
# and  https://github.com/huggingface/transformers/issues/5486#issuecomment-833768404
#os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import copy
import torch
import datasets
import evaluate
import transformers
from datasets import load_dataset, IterableDatasetDict,load_from_disk
from transformers import (
    HfArgumentParser,
    EvalPrediction,
    set_seed,
)
from transformers import DataCollatorForLanguageModeling
from transformers.utils import check_min_version
from transformers.trainer_utils import get_last_checkpoint
from typing import Optional
import torch
import torch.nn as nn
from transformers import PreTrainedModel
from peft import get_peft_model, LoraConfig
from sklearn.metrics import roc_auc_score, f1_score,matthews_corrcoef


sys.path.append('..')

from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from downstream.finetune_config.data_config import GenoMixDataConfig
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from genomix.data_builder.datasets import (
    GenoMixDataIterableDatasetV1,
    GenoMixDataIterableDatasetV2,
    GenoMixDataDataset,
    GenoMixTextFileDataset,
    ceate_hg_dataset,
)
from genomix.data_builder.data_collator import GenoMixDataCollatorForCausalLM

from genomix.models.genomix_modeling import GenoMixForCausalLM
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
from peft import get_peft_model, LoraConfig
TRITON_CACHE_DIR = "/tmp/dove/.triton/cache"
FU_LABEL_DICT = {'gene': 0,'transcript': 1, 'exon': 2, 'CDS': 3, 'start_codon': 4, 'stop_codon': 5, 'five_prime_UTR': 6, 'three_prime_UTR': 7, 'promoter': 8, 'enhancer': 9, 'silencer': 10}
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
    logger.info(f"loading last pretrain model from:{training_args.pretrain_model_path}")
    last_checkpoint = None
    if os.path.isdir(training_args.pretrain_model_path):
        last_checkpoint = get_last_checkpoint(training_args.pretrain_model_path)
        if last_checkpoint is None and len(os.listdir(training_args.pretrain_model_path)) > 0:
            raise ValueError(
                f"Output directory ({training_args.pretrain_model_path}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
    
    model_max_length = training_args.model_input_max_len

    data_config = GenoMixDataConfig(
        training_args.model_training_data_name, 
        model_max_length, 
        training_args.model_training_data_root_dir
    )
    
    
    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/V3/combin_token_dataset_322"
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/NT2/promoter/tokenized_dataset"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    #print(tokenized_dataset_dir)
    #clm_tokenized_ds = load_dataset(tokenization_config.tokenized_dataset_dir)
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    if training_args.do_train:
        logger.info(f">>> loading Train DATASET")
        if "train" not in clm_tokenized_ds:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = clm_tokenized_ds["train"]
        if training_args.max_train_samples is not None:
            if use_streaming:
                train_dataset = train_dataset.take(training_args.max_train_samples)
            else:
                max_train_samples = min(len(train_dataset), training_args.max_train_samples)
                train_dataset =  train_dataset.select(range(max_train_samples))

    
    if training_args.do_eval:
        logger.info(f">>> loading EVAL DATASET")
        if "ver" not in clm_tokenized_ds:
            raise ValueError("--do_eval requires a validation dataset")
        # eval_dataset = clm_tokenized_ds["validation"]
        eval_dataset = clm_tokenized_ds["ver"]
        if training_args.max_eval_samples is not None:
            if use_streaming:
                eval_dataset = eval_dataset.take(training_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))
        '''
        train_dataset = train_dataset.select_columns(['seq', 'label'])
        eval_dataset = eval_dataset.select_columns(['seq', 'label'])

        train_dataset = train_dataset.rename_column("seq", "input_ids")
        eval_dataset = eval_dataset.rename_column("seq", "input_ids")
        print(train_dataset)
        print(eval_dataset)
        train_dataset = train_dataset.cast({'input_ids': 'float64'})
        eval_dataset = eval_dataset.cast({'input_ids': 'float64'})
        '''
        def preprocess_logits_for_metrics(logits, labels):
            if isinstance(logits, tuple):
                #print("logits is tuple")
                #print(logits)
                #print("~~~~~~~~~~~~~~~~~~~~")
                #print(logits[0])
                logits = logits[0]
            probabilities = F.softmax(logits, dim=1)
            return probabilities

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):

            preds, labels = eval_preds
            #logger.info(preds.shape)
            #logger.info(labels.shape)
            if not torch.is_tensor(preds):
                preds = torch.from_numpy(preds)
            if not torch.is_tensor(labels):
                labels = torch.from_numpy(labels)
            labels = labels.reshape(-1)
            preds = preds.reshape(-1, preds.shape[-1])
            logger.info(preds.shape)
            logger.info(labels.shape)
            preds_acc = preds.argmax(dim=-1)
            #_, preds_acc = torch.max(preds, dim=-1)
            preds_acc = preds_acc.reshape(-1) 
            accuracy = metric.compute(predictions=preds_acc, references=labels)
            logger.info(preds_acc.shape)
            logger.info(labels.shape)
            auc = roc_auc_score(labels, preds, multi_class='ovr')
            f1 = f1_score(labels, preds_acc, average='weighted') 
            print(f'auc = {auc} \n f1 = {f1}')
            mcc = matthews_corrcoef(labels, preds_acc)
            return {"accuracy": accuracy["accuracy"], "auc": auc, "f1": f1, "mcc": mcc}
            #return {"accuracy": accuracy["accuracy"]}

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
        add_bos_token = True,
        add_eos_token = False,
    ))
        
    logger.info(f"vocab size load by tokenizer: {tokenization.tokenizer.vocab_size}")

    ############################################################################
    # config model start
    ############################################################################
    
    d_model = training_args.model_embedding_dim # 128, 256
    d_intermediate = d_model * 2
    
    # NOTE: this is the number of layers in the backbone
    #n_layers = training_args.model_n_layers    # recommended a number that is divisible by 4 
    lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers                       
    ssm_headdim = d_model // 8 # or 16, 32
    assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"
    
    attn_num_heads = 8
    attn_head_dim = d_model // attn_num_heads
    attn_rotary_emb_dim = min(attn_head_dim, 64)    # 32 is the max rotary emb dim
    
    # if bidirectional is True, then causal is False
    bidirectional = False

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
        #enable_long_term= training_args.model_enable_lt_sampling,
        #lt_conv_sampling_rate=training_args.model_lt_sampling_rate,   # conv1d kernel size 
        #lt_init_encoder_d_intermediate=0,
        #lt_conv_groups= d_model,
        #lt_conv_ds_kernel_size = training_args.model_lt_conv_ds_kernel_size,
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

    # layer index config
    attn_layer_idx = []         
    ffn_layer_idx = []
    moe_layer_idx = []

    # add attn layers 
    attn_layer_idx_interval = 4                     # default 4
    ffn_idx_in_block_divisible_by = None            # default 2
    moe_idx_in_block_divisible_by = 4               # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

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
    
    for layer_idx_start, layer_idx_end in backbone_blocks_idx:
        i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
        if layer_idx_start < n_layers:
            if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
                i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
                ffn_layer_idx.extend(i_ffn_idx.tolist())
            if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
                i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
                moe_layer_idx.extend(i_moe_idx.tolist())

    # add moe layer to the last layer
    if (layer_idx_start < n_layers 
        and n_layers-1 not in moe_layer_idx
        and moe_idx_in_block_divisible_by is not None 
        and isinstance(moe_idx_in_block_divisible_by, int)):
        moe_layer_idx = moe_layer_idx + [n_layers-1]

    if len(ffn_layer_idx) > 0 and len(moe_layer_idx)>0:
        ffn_layer_idx = list(set(ffn_layer_idx)-set(moe_layer_idx))
        ffn_layer_idx = sorted(ffn_layer_idx)
        moe_layer_idx = sorted(moe_layer_idx)

    logger.info(f"number of layers: {n_layers}")
    logger.info(f"backbone_blocks_idx (end inclusive): {backbone_blocks_idx}")
    logger.info(f"attn_layer_idx: {attn_layer_idx}")
    logger.info(f"ffn_layer_idx: {ffn_layer_idx}")
    logger.info(f"moe_layer_idx: {moe_layer_idx}")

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

        output_hidden_states = False,  # whether to return hidden states of all layers
        # Whether to return router logits of all MOE layers. 
        # Set to True when training MOE layers as we will use it to compute the aux loss
        output_router_logits = True if len(moe_layer_idx)>0 else False, 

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
    
    #logger.info(f"GenoMix config: \n{genomix_config.to_json_string(use_diff=True)}")  
    ############################################################################
    # config model end
    ############################################################################

    ############################################################################
    # initialize mode
    ############################################################################
    genomix_causallm_model = GenoMixForCausalLM(
        genomix_config
    )
    
    #logger.info(f"model: \n{genomix_causallm_model}")
    logger.info(f"device: {genomix_causallm_model.device}")
    logger.info(f"num params: {genomix_causallm_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_causallm_model.num_parameters(only_trainable=True)}")

    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")
    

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

            self.model = genomix_causallm_model
            self.model.load_state_dict(state_dict)
            #print(f"Loading pre-trained model's weight is: {state_dict}")
            # Load the pre-trained model
            #print(self.model.named_modules())
            
        
            lora_rank=1
            #lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
            lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
            self.model = get_peft_model(self.model, lora_config)
        
            # Classification head
            hidden_size = config.d_model
            self.fc1 = nn.Linear(hidden_size, hidden_size)
            self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
            self.activation = nn.ReLU()  
            self.dropout = nn.Dropout(0.1)
            self.fc2 = nn.Linear(hidden_size, 11)  

        def forward(self, input_ids, attention_mask, labels=None, return_dict=False):
            #print(input_ids)
            # Get model outputs

            outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)   # 

            last_hidden_state = outputs.last_hidden_state

            #有效长度不一致时
            mask_expanded = attention_mask.unsqueeze(-1).expand_as(last_hidden_state).float()
            #print(f"mask_expanded:{mask_expanded}")
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            #print(f"sum_embeddings:{sum_embeddings}")
            sum_mask = mask_expanded.sum(dim=1)
            #防止除以0
            sum_mask = torch.clamp(sum_mask, min=1e-9)
            #print(f"sum_mask:{sum_mask}")
            mean_hidden_state = sum_embeddings / sum_mask
        
            x = self.fc1(mean_hidden_state)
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
            
        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            print(f"save_directory:{save_directory}")
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
        
           
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
    ############################################################################
    # initialize fine tuneing mode
    ############################################################################
    model_file_name = "pytorch_model.bin"
    model_pretraied_local_path = os.path.join(last_checkpoint, model_file_name)       
    logger.info(f"use HF pretrained model: {model_pretraied_local_path}")
    clm_model = GenomixWithClassificationHead(
            config=genomix_config, 
            model_name_or_path=model_pretraied_local_path,
            #find_unused_parameters=find_unused_parameters
    )
    #print(clm_model)
    clm_model.config.use_cache = False
    #logger.info(f"finetuning model: \n{clm_model}")
    logger.info(f"finetuning model size: {sum(t.numel() for t in clm_model.parameters())/1000**2:.1f}M parameters")
    
    ############################################################################
    # data_collator
    ############################################################################

    class finetuneBioSeqDataCollatorCausalLM(DataCollatorForLanguageModeling):
        return_tensors: str = 'pt'
    
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:

            input_ids = [example["input_ids"] for example in examples]
            
            attention_mask = [example["attention_mask"] for example in examples]
        
            
            #input_ids = torch.tensor(input_ids, dtype=torch.long)
            #attention_mask = torch.tensor(attention_mask, dtype=torch.long)
            len_curbatch = 0
            for exa in examples:
                if len(exa["input_ids"])>len_curbatch:
                    len_curbatch = len(exa["input_ids"])
            len_curbatch = min(len_curbatch,model_max_length)
            #input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            
            padded_input_ids = torch.full((len(examples), len_curbatch), self.tokenizer.pad_token_id, dtype=torch.long)
            for i, ids in enumerate(input_ids):
                length = min(len(ids), len_curbatch)
                padded_input_ids[i, :length] = torch.tensor(ids[:length], dtype=torch.long)

            # 
            
            padded_mask = torch.full((len(examples), len_curbatch), 0, dtype=torch.long)
            for i, lbl in enumerate(attention_mask):
                length = min(len(lbl), len_curbatch)
                padded_mask[i, :length] = torch.tensor(lbl[:length], dtype=torch.long)
            
            
            labels = torch.tensor([example["label"] for example in examples], dtype=torch.long)
        
            
            batch = {
                "input_ids": padded_input_ids,
                "attention_mask": padded_mask,
                "labels": labels
            }
            #print(batch)
            return batch
        
    data_collator = finetuneBioSeqDataCollatorCausalLM(tokenization.tokenizer)

    ############################################################################
    # finetuning Trainer
    ############################################################################

    class finetuneBioSeqMambaCausalLMTrainer(Trainer):
        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            labels = inputs.pop("labels")
            attention_mask = inputs.pop("attention_mask")
            #logits = model(**inputs, labels=labels)
            #logits = model(input_ids=input_ids,attention_mask=attention_mask, labels=labels)
            logits = model(input_ids=input_ids,attention_mask=attention_mask)
            #logits = model(input_ids=input_ids,labels=labels)
            #print(num_items_in_batch)
            #print("~~~~~~~~~~~~compute loss~~~~~~~~~~")
            #print(logits.shape)
            #print(labels.shape)
            #logits = outputs.logits if isinstance(outputs, dict) else outputs[0]
            #logits = outputs.logits

            
            loss_fct = nn.CrossEntropyLoss()
            #print("Logits:", logits.shape)
            #print("Labels:", labels.shape)
            #loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            loss = loss_fct(logits.view(-1,11), labels.view(-1))

            #logger.info(f'loss is {loss}')
            #return (loss, logits) if return_outputs else loss
            return (loss, {"labels": logits}) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            # 保存模型和tokenizer
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

    trainer = finetuneBioSeqMambaCausalLMTrainer(
        model=clm_model,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        tokenizer=tokenization.tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics if training_args.do_eval else None,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics if training_args.do_eval else None,
        #remove_unused_columns = False,
    )

    ####################################################################
    # finetuning and evaluation
    ####################################################################

    logger.info(">>>>>>>>>>>>>>>>Start finetuning and evaluatoin......")
    
    #FINETUNE_OUTPUT_DIR = os.path.join("/home/share/huadjyin/home/xiaodefu/project/genomix", f"downstream/finetune_output/{training_args.model_training_data_name}/genomix_ft-clm-{model_max_length}")

    # >>>>>>>>>Training 
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint and os.path.isdir(training_args.output_dir):
            checkpoint = last_checkpoint = get_last_checkpoint(training_args.output_dir)
            print(f'resume trainning from checkpoint:{checkpoint}')
        train_result = trainer.train(resume_from_checkpoint=checkpoint, ignore_keys_for_eval=["aux_loss"])

        trainer.save_model(training_args.output_dir)  # Saves the tokenizer too for easy upload

        metrics = train_result.metrics

        max_train_samples = (
            training_args.max_train_samples if training_args.max_train_samples is not None else len(train_dataset)
        )

        metrics["train_samples"] = min(max_train_samples, len(train_dataset))

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()

    # Evaluation
    if training_args.do_eval:
        metrics = trainer.evaluate()

        max_eval_samples = training_args.max_eval_samples if training_args.max_eval_samples is not None else len(eval_dataset)
        
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    # logger.info("<<<<<<<<<<<<<<<<Done")

    
if __name__ == "__main__":
    main()

