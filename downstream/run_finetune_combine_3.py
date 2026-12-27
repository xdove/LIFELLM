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
from sklearn.metrics import roc_auc_score, f1_score, matthews_corrcoef, r2_score, mean_squared_error, recall_score
from typing import Any, List, Mapping, NewType
from scipy.stats import pearsonr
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
from peft import get_peft_model, LoraConfig
from collections import namedtuple
from downstream.finetune_tools.Model_from_Genomix import GenomixMLMCombine
from downstream.finetune_tools.datacollactor_for_Genomix import DataCollatorMLMCombine
from downstream.finetune_tools.trainer_for_Genomix import TrainerMLMCombine
Outputs = namedtuple("Outputs", ["logits_dict"])
TRITON_CACHE_DIR = "/tmp/dove/.triton/cache"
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
    log_level = 20 #training_args.get_process_log_level() # log_level = 20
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
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnomad41_l024_tokened_vusintest_3X_910"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    #print(tokenized_dataset_dir)
    #clm_tokenized_ds = load_dataset(tokenization_config.tokenized_dataset_dir)
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    '''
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
        if "vali" not in clm_tokenized_ds:
            raise ValueError("--do_eval requires a validation dataset")
        # eval_dataset = clm_tokenized_ds["validation"]
        eval_dataset = clm_tokenized_ds["vali"]
        if training_args.max_eval_samples is not None:
            if use_streaming:
                eval_dataset = eval_dataset.take(training_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))
        
        train_dataset = train_dataset.select_columns(['seq', 'label'])
        eval_dataset = eval_dataset.select_columns(['seq', 'label'])

        train_dataset = train_dataset.rename_column("seq", "input_ids")
        eval_dataset = eval_dataset.rename_column("seq", "input_ids")
        print(train_dataset)
        print(eval_dataset)
        train_dataset = train_dataset.cast({'input_ids': 'float64'})
        eval_dataset = eval_dataset.cast({'input_ids': 'float64'})
    
        '''
    trn_ds = clm_tokenized_ds["train"] #.shuffle(seed=training_args.seed)   #.select([0,2500000])
    #train_dataset = train_dataset.rename_column('CLNSIG_id','label')
    tst_ds = clm_tokenized_ds["eval"]
    trn_ds = trn_ds.filter(lambda example: example["CLNSIG_id"] <= 3  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    tst_ds = tst_ds.filter(lambda example: example["CLNSIG_id"] <= 3  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    logger.info(f" The train dataset after filtering is: {trn_ds}")
    logger.info(f" The test dataset after filtering is: {tst_ds}")
    def reset_labels(example):
        if float(example["CLNSIG_id"]) <= 1:
            example["CLNSIG_class"] = 0  
        else:
            example["CLNSIG_class"] = 1
        return example
    trn_ds = trn_ds.map(reset_labels)
    tst_ds = tst_ds.map(reset_labels) 
    logger.info(f" The train dataset after reset_labels is: {trn_ds}") 
    logger.info(f" The CLNSIG_id of train dataset is: {trn_ds.unique('CLNSIG_class')}")   
    logger.info(f" The CLNSIG_id of test dataset is: {tst_ds.unique('CLNSIG_class')}")         
    if training_args.max_eval_samples is not None:
            if use_streaming:
                eval_dataset = eval_dataset.take(training_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))
    #.shuffle(seed=training_args.seed)   #.select([2500000,len(clm_tokenized_ds["train"])-1])
    #eval_dataset = eval_dataset.rename_column('CLNSIG_id','label')
    train_dataset = trn_ds.select_columns(['input_ids', 'input_ner','CLNSIG_id','CLNSIG_class','location'])
    eval_dataset = eval_dataset.select_columns(['input_ids', 'input_ner','CLNSIG_id','CLNSIG_class','location'])
    
    if training_args.do_eval:
        def preprocess_logits_for_metrics(logits, labels):
            #print(logits.shape)
            if isinstance(logits, tuple):
                logits = logits[0]
            logits_ner, logits_clnsig, logits_af = logits
            preds  = []
            #print(f"F.softmax(logits[0], dim=1) shape is :{F.softmax(logits[0].float(), dim=1).shape}")
            preds.append(F.softmax(logits_ner, dim=-1))
            preds.append(F.softmax(logits_clnsig, dim=-1))
            preds.append(F.softmax(logits_af, dim=-1))           
            return preds

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):

            #preds, labels = eval_preds
            #logger.info(f"eval_preds.predictions len is : {eval_preds.predictions}")
            #logger.info(f"eval_preds.label_ids len is : {eval_preds.label_ids}")
            logits1, logits2, logits3 = eval_preds.predictions

            labels1, labels2, labels3 = eval_preds.label_ids
            #labels1 = labels['labels1']
            #labels2 = labels['labels2']
            #labels3 = labels['labels3']
  
            
            if not torch.is_tensor(logits1):
                logits1 = torch.from_numpy(logits1)
                logits2 = torch.from_numpy(logits2)
                logits3 = torch.from_numpy(logits3)
            if not torch.is_tensor(labels1):
                labels1 = torch.from_numpy(labels1)
                labels2 = torch.from_numpy(labels2)
                labels3 = torch.from_numpy(labels3)

            labels1 = labels1.reshape(-1)
            logits1 = logits1.reshape(-1, logits1.shape[-1])
            #logger.info(f" is label1 equal  logits1: {torch.equal(labels1,logits1)}")
            preds1_acc = logits1.argmax(dim=-1)
            #_, preds_acc = torch.max(preds, dim=-1)

            preds1_acc = preds1_acc.reshape(-1) 
            accuracy1 = metric.compute(predictions=preds1_acc, references=preds1_acc)
            auc = roc_auc_score(labels1, logits1[:,1])
            f1 = f1_score(labels1, preds1_acc, average='weighted') 
            #print(f'auc = {auc} \n f1 = {f1}')
            mcc = matthews_corrcoef(labels1, preds1_acc)
            recall = recall_score(labels1, preds1_acc, average='weighted')

            labels2 = labels2.reshape(-1)
            logits2 = logits2.reshape(-1, logits2.shape[-1])
            preds2_acc = logits2.argmax(dim=-1)
            preds2_acc = preds2_acc.reshape(-1) 
            labels_mask = labels2 != -100
            valid_labels = labels2[labels_mask]
            valid_logits = logits2[labels_mask]
            valid_preds = preds2_acc[labels_mask]

            if len(valid_labels) > 0:
                accuracy2 = metric.compute(predictions=valid_preds, references=valid_labels)  
                if len(np.unique(valid_labels)) == valid_logits.shape[-1]:             
                    auc2 = roc_auc_score(valid_labels, valid_logits, multi_class='ovr')
                else:
                    auc2 = 0
                f12 = f1_score(valid_labels, valid_preds, average='weighted') 
                #print(f'auc = {auc} \n f1 = {f1}')
                mcc2 = matthews_corrcoef(valid_labels, valid_preds)
                recal2 = recall_score(valid_labels, valid_preds, average='weighted')
            '''    
            logits3= logits3.reshape(-1)
            labels3 = labels3.reshape(-1)
            valid_mask = labels3 != -100
            y_true_valid = labels3[valid_mask]
            y_pred_valid = logits3[valid_mask]
            
            #print(f"nonzero is {valid_labels[valid_labels != 0]}")
            if len(y_true_valid) > 0:
                mse1 = mean_squared_error(y_true_valid,y_pred_valid)
                
                r2_s = r2_score(y_true_valid,y_pred_valid)
                
                
                corr1 = pearsonr(y_pred_valid, y_true_valid)[0]
            '''
            labels3 = labels3.reshape(-1)
            logits3 = logits3.reshape(-1, logits3.shape[-1])
            preds3_acc = logits3.argmax(dim=-1)
            preds3_acc = preds3_acc.reshape(-1) 
            labels_mask = labels3 != -100
            valid_labels = labels3[labels_mask]
            valid_logits = logits3[labels_mask]
            valid_preds = preds3_acc[labels_mask]

            if len(valid_labels) > 0:
                accuracy3 = metric.compute(predictions=valid_preds, references=valid_labels) 
                if len(np.unique(valid_labels)) == valid_logits.shape[-1]:              
                    auc3 = roc_auc_score(valid_labels, valid_logits, multi_class='ovr')
                else:
                    auc3 = None
                f13 = f1_score(valid_labels, valid_preds, average='weighted') 
                #print(f'auc = {auc} \n f1 = {f1}')
                mcc3 = matthews_corrcoef(valid_labels, valid_preds)
                recal3 = recall_score(valid_labels, valid_preds, average='weighted')
            ner_metrics = {
                "ner_accuracy": accuracy1["accuracy"],
                "ner_auc": auc,  # 二分类AUC
                "ner_f1": f1,
                "ner_mcc": mcc,
                "ner_recall": recall
            }

            lansig_metrics = {
                "LANSIG_accuracy": accuracy2["accuracy"],
                "LANSIG_auc": auc2,  # 三分类AUC
                "LANSIG_f1": f12,
                "LANSIG_mcc": mcc2,
                "LANSIG_recall": recal2
            }
    
            # ===== 回归指标 =====
            '''
            af_metrics = {
                "AF_r2score":r2_s,
                "AF_pearsonr": corr1,
                "AF_mse": mse1
            }
            '''
            af_metrics = {
                "AF_accuracy":accuracy3["accuracy"],
                "AF_auc": auc3,
                "AF_f1": f13,
                "AF_mcc": mcc3,
                "AF_recall": recal3
            }
            return {**ner_metrics, **lansig_metrics, **af_metrics}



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
    # config  fine tuneing mode
    ############################################################################
    '''
    class GenomixWithCombine(PreTrainedModel):
        config_class =  GenoMixConfig
        def __init__(self, config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):
            super().__init__(config, **kwargs)
            
            if model_name_or_path is None:
                raise ValueError("Model name or path must be provided.")
            else:
                state_dict = torch.load(model_name_or_path, map_location=torch.device(training_args.device))

            self.model = genomix_masked_model
            self.model.load_state_dict(state_dict)
            
        
            lora_rank=8
            #lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
            lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
            self.model = get_peft_model(self.model, lora_config)
        
            hidden_size = config.d_model

            self.ner_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 2)  
        )
            self.clnsig_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 3)  
        )
            self.af_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 6)  
        )


        def forward(self, input_ids, attention_mask: Optional[torch.Tensor]=None, labels1=None, labels2=None, labels3=None, location=None,CLNSIG_id=None,input_ner=None,AF=None,return_dict=False):
            #print(input_ids)
            # Get model outputs

            #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)   # 
            outputs = self.model(input_ids=input_ids, return_dict=True) 
            
            last_hidden_state = outputs.last_hidden_state

        
            #x = self.fc1(mean_hidden_state)
            x = self.ner_head(last_hidden_state)
            y = self.clnsig_head(last_hidden_state)
            z = self.af_head(last_hidden_state)
                #print(x)
            #print(x)
            x = self.layernorm(x)
            #print(x)
            x = self.activation(x)
            #print(x)
            x = self.dropout(x)
            #print(x)
            logits1 = self.ner(x)
            if labels1 is not None:

                one_hot_labels1 = torch.nn.functional.one_hot(labels1, num_classes=self.ner.out_features).float()
            else:

                one_hot_labels1 = torch.nn.functional.softmax(logits1, dim=-1)
    
            joint_input = torch.cat([x, one_hot_labels1], dim=-1)

            logits2 = self.clnsig(joint_input)
            logits3 = self.fa(joint_input)

            loss_fct = nn.CrossEntropyLoss()
            loss_mse = nn.MSELoss()
            #loss_mse = nn.BCEWithLogitsLoss()
            #loss = loss_fct(logits.view(-1, 2), labels.view(-1))djob
            loss1 = loss_fct(logits1.view(-1,2), labels1.view(-1))

            loss2 = loss_fct(logits2.view(-1,3), labels2.view(-1))

            
            #label_af = torch.tensor(label_af, dtype=torch.float32).unsqueeze(-1)
            logits3 = F.sigmoid(logits3.float())
            valid_mask = labels3 != -100
            label_af = labels3[valid_mask]
            loss_af = logits3[valid_mask]
            #print(label_afs[label_afs != -100])
            loss3 = loss_mse(loss_af.view(-1).float(), label_af.view(-1).float())
            #loss3 = loss_mse(logits3.view(-1), labels3.view(-1))

            a=0.6
            b=0.2
            c=0.2
            loss = a*loss1+b*loss2+c*loss3
            return Outputs(
            logits_dict={
            "loss":loss,
            "logits1": logits1,
            "logits2": logits2,
            "logits3": logits3
        })
            #return (logits1, logits2, logits3)
            #return logit_ner,logit_clnsig,logit_af
          
        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            print(f"save_directory:{save_directory}")
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
        
           
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
    '''
    ############################################################################
    # initialize fine tuneing mode
    ############################################################################
    last_checkpoint_inter = '/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000'
    if training_args.model_retrain_from_checkpoint:
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            last_checkpoint_inter,
            config=genomix_config,
            local_files_only=True,
        )
    else:
        genomix_masked_model = GenoMixForMaskedLM(
        genomix_config
    )
    
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
    mlm_model = GenomixMLMCombine(
            model = genomix_masked_model,
            config=genomix_config, 
            lora_config = lora_config,
    )

    mlm_model.config.use_cache = False
    #logger.info(f"finetuning model: \n{clm_model}")
    logger.info(f"finetuning model size: {sum(t.numel() for t in mlm_model.parameters())/1000**2:.1f}M parameters")
    
    ############################################################################
    # data_collator
    ############################################################################
    '''
    class finetuneBioSeqDataCollatorCausalLM(DataCollatorForLanguageModeling):
        return_tensors: str = 'pt'
    
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:

            
            #vari_mask = torch.zeros(len(examples),len(examples[0]['input_ids']))
            CLNSIG_mask = torch.full((len(examples), len(examples[0]['input_ids'])), -100, dtype=torch.long)
            AF_mask = torch.full((len(examples), len(examples[0]['input_ids'])), -100, dtype=torch.float32)
            #vari_mask = torch.full((len(examples), len_curbatch), 0, dtype=torch.long)
            for x,exa in enumerate(examples):
                #print(exa['AF'] )
                
                exa['input_ids'][exa['location']]=self.tokenizer.mask_token_id
                #vari_mask[x,exa['location']] = 1
                CLNSIG_mask[x,exa['location']] = exa['CLNSIG_id'] 
                if 'AF' in exa and exa['AF'] !=[]:
                    #print(type(exa['AF'][0]))
                    AF_mask[x,exa['location']] =  float(exa['AF'][0]) 
                else:
                    AF_mask[x,exa['location']] = -100
            input_ids =  torch.tensor([example["input_ids"] for example in examples]) 
            input_ner =  torch.tensor([example["input_ner"] for example in examples])         
            
            
            #labels = torch.tensor([example["CLNSIG_id"] for example in examples], dtype=torch.long)
        
            
            batch = {
                "input_ids": input_ids,
                "labels1": input_ner,
                #"attention_mask": padded_mask,
                "labels2": CLNSIG_mask,
                "labels3":AF_mask,
                #"location":vari_mask
            }
            #print(batch)
            return batch
                 
    data_collator = finetuneBioSeqDataCollatorCausalLM(tokenization.tokenizer, mlm=False)

    class GenoMixDataCollatorForMaskedLM:
        """
        Data collator for GenoMix model.

        Take a list of samples from a Dataset and collate them into a batch.

        """
        def __init__(self, tokenizer=None, mlm_probability=0.15, add_bos_token=False, add_eos_token=False):
            self.tokenizer = tokenizer
            self.mlm_probability = mlm_probability

            self.add_bos_token = self.tokenizer.add_bos_token or add_bos_token
            self.add_eos_token = self.tokenizer.add_eos_token or add_eos_token
        
        # Adapted from transformers.DataCollatorForLanguageModeling
        def torch_mask_tokens(self, inputs, special_tokens_mask=None):

            labels = inputs.clone()
            # We sample a few tokens in each sequence for MLM training (with probability `self.mlm_probability`)
            probability_matrix = torch.full(labels.shape, self.mlm_probability)

            if special_tokens_mask is None:
                special_tokens_mask = [
                    self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
                ]
                special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
            else:
                special_tokens_mask = special_tokens_mask.bool()

            probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
            masked_indices = torch.bernoulli(probability_matrix).bool()
            labels[~masked_indices] = -100  # We only compute loss on masked tokens

            # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
            indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
            inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

            # 10% of the time, we replace masked input tokens with random word
            indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
            random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
            inputs[indices_random] = random_words[indices_random]

            # The rest of the time (10% of the time) we keep the masked input tokens unchanged
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            # # debug: print out the result
            # print(f"totel example: {len(examples)}")
            # for example in examples:
            #     print(f"length: {len(example['input_ids'])}, {example['input_ids'][:10]}")

            first = examples[0] 
            batch = {}

            # for k, v in first.items():
            #     if isinstance(v, torch.Tensor):
            #         batch[k] = torch.stack([example[k] for example in examples])
            #     elif isinstance(v, list):
            #         batch[k] = torch.tensor([example[k] for example in examples])
            #     elif isinstance(v, str):
            #         batch[k] = torch.tensor([
            #             list((map(int, example[k].split(',')))) for example in examples
            #         ], dtype=torch.long)
            #     else:
            #         raise ValueError(f"Unsupported type: {type(v)}")
            
            for k, v in first.items():
                print(k)
                batch_example = []
                for example in examples:
                    if isinstance(v, torch.Tensor):
                        k_example = example[k].tolist()
                    elif isinstance(v, list):
                        k_example = example[k]
                    elif isinstance(v, str):
                        k_example = list((map(int, example[k].split(','))))
                    elif isinstance(v, int):
                        k_example = example[k]
                    else:
                        raise ValueError(f"Unsupported type: {type(v)}")
                    
                    if self.add_bos_token:
                        if k == "input_ids":
                            k_example = [self.tokenizer.bos_token_id] + k_example
                        elif k == "attention_mask":
                            k_example = [1] + k_example
                        elif k == "special_tokens_mask":
                            k_example = [0] + k_example
                    if self.add_eos_token:
                        if k == "input_ids":
                            k_example = k_example + [self.tokenizer.eos_token_id]
                        elif k == "attention_mask":
                            k_example = k_example + [1]
                        elif k == "special_tokens_mask":
                            k_example = k_example + [0]

                    batch_example.append(k_example)

                batch[k] = torch.tensor(batch_example, dtype=torch.long)
            
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                )
            
            
            CLNSIG_mask = torch.full((len(examples), len(examples[0]['input_ids'])), -100, dtype=torch.long)
            AF_mask = torch.full((len(examples), len(examples[0]['input_ids'])), -100, dtype=torch.float32)
            for x,exa in enumerate(examples):
                batch["input_ids"][x,exa["location"]]=self.tokenizer.mask_token_id
                CLNSIG_mask[x,exa['location']] = exa['CLNSIG_id'] 
                if 'AF' in exa and exa['AF'] !=[]:
                    AF_mask[x,exa['location']] =  float(exa['AF'][0]) 
                else:
                    AF_mask[x,exa['location']] = -100
            batch["labels1"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)         
            batch["labels2"] = CLNSIG_mask
            batch["labels3"] = AF_mask
            
            #labels = torch.tensor([example["CLNSIG_id"] for example in examples], dtype=torch.long)
        
            
            #batch = {
            #    "input_ids": input_ids,
            #    "labels1": input_ner,
                #"attention_mask": padded_mask,
            #    "labels2": CLNSIG_mask,
            #    "labels3":AF_mask,
                #"location":vari_mask
            #}
            return batch
    '''   
    data_collator = DataCollatorMLMCombine(tokenization.tokenizer, mlm_probability=0.05)
    ############################################################################
    # finetuning Trainer
    ############################################################################
    '''
    class finetuneBioSeqMambaCausalLMTrainer(Trainer):
        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            label_ner = inputs.pop("labels1")
            #location = inputs.pop("location")
            label_clnsig = inputs.pop("labels2")
            label_afs = inputs.pop("labels3")
            #print(type(label_af))
            #label_afs = torch.tensor(label_af, dtype=torch.float32).unsqueeze(-1)
            #label_afs = label_af.float()
            #print(type(label_afs))
            logits = model(input_ids=input_ids,labels1=label_ner,labels2=label_clnsig,labels3=label_afs)
            
            logits1 = logits.logits_dict['logits1']
            logits2 = logits.logits_dict['logits2']
            logits3 = logits.logits_dict['logits3']
            #logger.info(f" model forward logit_ner shape is : {logits1.shape}")
            #logger.info(f" model forward  logit_clnsig shape is : {logits2.shape}")
            #logger.info(f" model forward logit_af shape is : {logits3.shape}")
            loss_fct = nn.CrossEntropyLoss()
            loss_mse = nn.MSELoss()
            #loss_mse = nn.BCEWithLogitsLoss()
            #loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            loss1 = loss_fct(logits1.view(-1,2), label_ner.view(-1))

            loss2 = loss_fct(logits2.view(-1,3), label_clnsig.view(-1))

            #print(f"logits3.shape is :{logits3.shape}")
            #print(f"logits3 sigmoid is ;{F.sigmoid(logits3.float())}")
            #logits3 = F.softmax(logits3.float(), dim=-1)
            logits3 = F.sigmoid(logits3.float())
            #print(f"logits3 softmax is :{logits3}")
            valid_mask = label_afs != -100
            label_af = label_afs[valid_mask]
            loss_af = logits3[valid_mask]
            #print(label_afs[label_afs != -100])
            loss3 = loss_mse(loss_af.view(-1).float(), label_af.view(-1).float())
            #logger.info(f"loss1 = {loss1}")
            #logger.info(f"loss2 = {loss2}")
            #logger.info(f"loss3 = {loss3}")
            #print(type(loss3))
            a=0.6
            b=0.2
            c=0.2
            loss = a*loss1+b*loss2+c*loss3  if None not in [loss1, loss2, loss3] else None
            #print(loss)
            #loss = loss.detach()
            #logger.info(f'total loss is :{loss}; ner_loss is: {loss1};CLNGIG_loss is: {loss2};AF_loss is: {loss3}')
            #return (loss, logits) if return_outputs else loss
            return (loss, {"labels1": label_ner,"labels2": label_clnsig,"labels3": label_afs}) if return_outputs else loss 
    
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
         
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            # 确保返回所有需要的输出
            with torch.no_grad(): 
                #print(f"inputs is {inputs}")
                outputs = model(**inputs)
                #print(f"outputs is : {outputs}")
                loss = outputs.logits_dict["loss"]
                logits = (outputs.logits_dict["logits1"],outputs.logits_dict["logits2"],outputs.logits_dict["logits3"])
                labels = {"labels1":inputs.get("labels1"),"labels2":inputs.get("labels2"),"labels3":inputs.get("labels3")}
            
                #if prediction_loss_only:
                #    return (loss, None, None)
                
                return (loss,logits,labels)
    '''      

    trainer = TrainerMLMCombine(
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

