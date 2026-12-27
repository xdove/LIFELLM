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
from peft import get_peft_model, LoraConfig,PeftModel
from sklearn.metrics import roc_auc_score, f1_score,matthews_corrcoef,r2_score,mean_squared_error,brier_score_loss,recall_score
from scipy.stats import pearsonr,spearmanr
from typing import Any, List, Mapping, NewType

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

from genomix.models.genomix_modeling import (GenoMixForCausalLM, GenoMixForMaskedLM)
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
from downstream.finetune_tools.Model_from_Genomix import GenomixPeftAFClass
from downstream.finetune_tools.datacollactor_for_Genomix import DataCollatorForMaskedAFClass
from downstream.finetune_tools.trainer_for_Genomix import GenomixMaskAFTrainerClass
from peft import get_peft_model, LoraConfig, PeftModel
from sklearn.utils.class_weight import compute_class_weight
TRITON_CACHE_DIR = "/tmp/dove/.triton/cache"
logger = logging.getLogger(__name__)

def downsample_dataset(dataset, label_col="AF_class", random_seed=42):
    # 获取每个类别的样本索引
    labels = dataset[label_col]
    class_counts = np.bincount(labels)
    
    # 确定少数类的样本数
    minority_class = np.argmin(class_counts)
    minority_count = class_counts[minority_class]
    
    # 对多数类进行下采样
    np.random.seed(random_seed)
    balanced_indices = []
    
    for class_label in range(len(class_counts)):
        class_indices = np.where(np.array(labels) == class_label)[0]
        
        if class_label == minority_class:
            # 保留所有少数类样本
            balanced_indices.extend(class_indices)
        else:
            # 对多数类随机下采样到与少数类相同数量
            downsampled_indices = np.random.choice(
                class_indices, size=minority_count, replace=False
            )
            balanced_indices.extend(downsampled_indices)
    
    # 创建平衡后的数据集
    balanced_dataset = dataset.select(balanced_indices)
    
    # 检查新的类别分布
    balanced_labels = balanced_dataset[label_col]
    print(f"下采样后类别分布: {np.bincount(balanced_labels)}")
    
    return balanced_dataset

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

    
    
    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    #print(tokenized_dataset_dir)
    #clm_tokenized_ds = load_dataset(tokenization_config.tokenized_dataset_dir)
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    
    train_dataset = clm_tokenized_ds["train"] 
    train_dataset = train_dataset.filter(lambda example: example["AF"] != [] and example["AF"] != None, num_proc=40)
    logger.info(f"train_dataset  dataset is {train_dataset}")
    eval_dataset = clm_tokenized_ds["val"]
    eval_dataset = eval_dataset.filter(lambda example: example["AF"] != [] and example["AF"] != None, num_proc=40)
    
    def reset_labels(example):
        if float(example["AF"][0]) <=0.01:
            example["AF_class"] = 0  
        else:
            example["AF_class"] = 1
        return example
    train_dataset = train_dataset.map(reset_labels)
    eval_dataset = eval_dataset.map(reset_labels)
    
    logger.info(f"eval_dataset  dataset is {eval_dataset}")
    if training_args.max_eval_samples is not None:
            if use_streaming:
                eval_dataset = eval_dataset.take(training_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))
    
    train_dataset = train_dataset.select_columns(['input_ids', 'AF_class', 'location'])
    eval_dataset = eval_dataset.select_columns(['input_ids', 'AF_class', 'location'])

    
    logger.info(f" train dataset after downsample is: {train_dataset}")
    '''
    train_dataset = train_dataset.rename_column('input_ner','label1')
    train_dataset = train_dataset.rename_column('location','label2')
    eval_dataset = eval_dataset.rename_column('input_ner','label1')
    eval_dataset = eval_dataset.rename_column('location','label2')
    '''
    logger.info(f"train dataset is: {train_dataset['AF_class'][0]}")
    logger.info(f"train dataset is: {eval_dataset}")
    if training_args.do_eval:
        def preprocess_logits_for_metrics(logits, labels):
            
            if isinstance(logits, tuple):
                logits = logits[0] 
            #logger.info(f"preds logits in preprocess_logits_for_metrics is : {logits.shape}, dtype: {logits.dtype}")
            probabilities = F.softmax(logits, dim=-1)
            return probabilities

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):

            preds, labels = eval_preds

            
            if not torch.is_tensor(preds):
                preds = torch.from_numpy(preds)
            if not torch.is_tensor(labels):
                labels = torch.from_numpy(labels)
            #logger.info(f"labels shape is : {labels.shape}")
            #logger.info(f"nonzore is :{torch.nonzero(labels)}")
            #logger.info(f"preds shape is : {preds.shape}")
            
            labels = labels.reshape(-1)
            preds = preds.reshape(-1, preds.shape[-1])
            
            preds_acc = preds.argmax(dim=-1)
            preds_acc = preds_acc.reshape(-1) 
            labels_mask = labels != -100
            
            valid_labels = labels[labels_mask]
            
            valid_preds = preds[labels_mask]
            
            valid_preds_acc = preds_acc[labels_mask]

            if len(valid_labels) > 0:
                accuracy = metric.compute(predictions=valid_preds_acc, references=valid_labels) 
                #auc = roc_auc_score(valid_labels, valid_preds, multi_class='ovr')
                auc = roc_auc_score(valid_labels, valid_preds[:,1])
                f1 = f1_score(valid_labels, valid_preds_acc, average='weighted') 
                #print(f'auc = {auc} \n f1 = {f1}')
                mcc = matthews_corrcoef(valid_labels, valid_preds_acc)
                recall =recall_score(labels, preds_acc, average='weighted')
            return {"accuracy": accuracy["accuracy"], "auc": auc, "f1": f1, "mcc": mcc, "recall": recall}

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
        
    logger.info(f"vocab size load by tokenizer: {tokenization.tokenizer.vocab_size}")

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

    ############################################################################
    # initialize mode
    ############################################################################
    if training_args.model_retrain_from_checkpoint:
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            last_checkpoint,
            config=genomix_config,
            local_files_only=True,
        )
    else:
        genomix_masked_model = GenoMixForMaskedLM(
        genomix_config
    )
    
    #logger.info(f"model: \n{genomix_causallm_model}")
    logger.info(f"device: {genomix_masked_model.device}")
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")

    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")
    

    
    ############################################################################
    # initialize fine tuneing mode
    ############################################################################

    
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_AF_Class4/restart_dict" 

    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    '''
    if os.path.isdir(model_finetune_local_path):
        last_checkpoint_ft = get_last_checkpoint(model_finetune_local_path)
        if last_checkpoint_ft is None and len(os.listdir(model_finetune_local_path)) > 0:
            raise ValueError(
                f"Output directory ({model_finetune_local_path}) already exists and is not empty. "
            )
    logger.info(f"training model from : {last_checkpoint_ft}")
    #model_file_name = "pytorch_model.bin"
    #model_pretraied_local_path = os.path.join(model_pretraied_local_path, model_file_name)
    '''
    mlm_model = GenomixPeftAFClass(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            #model_name_or_path = model_finetune_merge_path,
    ) 

    #logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(mlm_model.state_dict().keys())}")
    #mlm_model.load_pretrained(last_checkpoint_ft) 
    #mlm_model.config.use_cache = False
    #logger.info(f"finetuning model size: {sum(t.numel() for t in mlm_model.parameters())/1000**2:.1f}M parameters")
    k_folds = 20
    for i in range(k_folds):
        logger.info(f"circle_{i}>>>>>>>>>>>>>>>>>>>>>>>>start!!!!")

        train_dataset = downsample_dataset(train_dataset)
        data_collator = DataCollatorForMaskedAFClass(tokenization.tokenizer, mlm_probability=0.15)
        if i != 0 :
            mlm_model = GenomixPeftAFClass(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            ) 
            checkpoint_new = get_last_checkpoint(training_args.output_dir)
            mlm_model.load_pretrained(checkpoint_new) 
            print(f'loading model from checkpoint:{checkpoint_new}')

        trainer = GenomixMaskAFTrainerClass(
            model=mlm_model,
            args=training_args,
            train_dataset=train_dataset if training_args.do_train else None,
            eval_dataset=eval_dataset if training_args.do_eval else None,
            tokenizer=tokenization.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics if training_args.do_eval else None,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics if training_args.do_eval else None,
            
        )

        ####################################################################
        # finetuning and evaluation
        ####################################################################

        logger.info(">>>>>>>>>>>>>>>>Start finetuning and evaluatoin......")
        
        #FINETUNE_OUTPUT_DIR = os.path.join("/home/share/huadjyin/home/xiaodefu/project/genomix", f"downstream/finetune_output/{training_args.model_training_data_name}/genomix_ft-clm-{model_max_length}")

        # >>>>>>>>>Training 
        if training_args.do_train:
            checkpoint = None
            train_result = trainer.train(resume_from_checkpoint=checkpoint, ignore_keys_for_eval=["aux_loss"])

            #trainer.save_model(training_args.output_dir)  # Saves the tokenizer too for easy upload

            metrics = train_result.metrics

            max_train_samples = (
                training_args.max_train_samples if training_args.max_train_samples is not None else len(train_dataset)
            )

            metrics["train_samples"] = min(max_train_samples, len(train_dataset))

            trainer.log_metrics("train", metrics)
            #trainer.save_metrics("train", metrics)
            #trainer.save_state()

        # Evaluation
        if training_args.do_eval:
            metrics = trainer.evaluate()

            max_eval_samples = training_args.max_eval_samples if training_args.max_eval_samples is not None else len(eval_dataset)
            
            metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))
            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)
        logger.info(f"circle__{i}<<<<<<<<<<<<<<<<Done")
    # logger.info("<<<<<<<<<<<<<<<<Done")

    
if __name__ == "__main__":
    main()

