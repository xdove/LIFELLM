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
from downstream.finetune_tools.Model_from_Genomix import GenomixMLMCRF, GenomixWithNerConft, GenomixMLMCombine3
from downstream.finetune_tools.datacollactor_for_Genomix import DataCollatorForCRF
from downstream.finetune_tools.trainer_for_Genomix import TrainerMLMCRF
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
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")
    
    def reset_labels(example):
            if float(example["CLNSIG_id"]) <= 1:
                example["CLNSIG_class"] = 0  
            elif float(example["CLNSIG_id"]) <= 3:
                example["CLNSIG_class"] = 1
            else:
                example["CLNSIG_class"] = 2
            return example 

    use_streaming = False
    if training_args.do_train:
        logger.info(f">>> loading Train DATASET")
        if "train" not in clm_tokenized_ds:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = clm_tokenized_ds["train"]
        train_dataset = train_dataset.filter(lambda example: example["CLNSIG_id"] <= 4  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
        train_dataset = train_dataset.map(reset_labels)
        train_dataset = train_dataset.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'ref', 'alt'])
        if training_args.max_train_samples is not None:
            if use_streaming:
                train_dataset = train_dataset.take(training_args.max_train_samples)
            else:
                max_train_samples = min(len(train_dataset), training_args.max_train_samples)
                train_dataset =  train_dataset.select(range(max_train_samples))

    
    if training_args.do_eval:
        logger.info(f">>> loading EVAL DATASET")
        if "eval" not in clm_tokenized_ds:
            raise ValueError("--do_eval requires a validation dataset")
        # eval_dataset = clm_tokenized_ds["validation"]
        eval_dataset = clm_tokenized_ds["eval"]
        eval_dataset = eval_dataset.filter(lambda example: example["CLNSIG_id"] <= 4  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
        eval_dataset = eval_dataset.map(reset_labels) 
        eval_dataset = eval_dataset.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'ref', 'alt'])
        if training_args.max_eval_samples is not None:
            if use_streaming:
                eval_dataset = eval_dataset.take(training_args.max_eval_samples)
            else:
                max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
                eval_dataset = eval_dataset.select(range(max_eval_samples))
        

        def preprocess_logits_for_metrics(logits, labels):
            #print(logits.shape)
            if isinstance(logits, tuple):
                logits = logits[0]  
            logits_ner, logits_clnsig = logits    
            preds  = []
            #print(f"F.softmax(logits[0], dim=1) shape is :{F.softmax(logits[0].float(), dim=1).shape}")

            preds.append(F.softmax(logits_ner, dim=-1))
            preds.append(F.softmax(logits_clnsig, dim=-1))      
            return preds
                   

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):

            
            logits1, logits2 = eval_preds.predictions
            #print(eval_preds.label_ids.shape)
            labels1, labels2  = eval_preds.label_ids
            if not torch.is_tensor(logits1):
                logits1 = torch.from_numpy(logits1)
                logits2 = torch.from_numpy(logits2)

            if not torch.is_tensor(labels1):
                labels1 = torch.from_numpy(labels1)
                labels2 = torch.from_numpy(labels2)

            logits = torch.tensor(logits1, dtype=torch.float32)
            logits = logits.cuda()
            
            paths = mlm_model.crf.decode(logits)
            paths = np.array(paths)
            paths = paths.reshape(-1) 
            #print(f"paths shape is :{paths.shape}")
            '''
            preds = np.zeros_like(label_ids)
            for i, p in enumerate(paths):
                preds[i, :len(p)] = p
            
            mask = label_ids != -100
            true = label_ids[mask].flatten()
            pred = preds[mask].flatten()
            '''
            marginals = mlm_model.compute_marginals_manual(logits, mlm_model.crf)
            #print(f"marginals shape is : {marginals.shape}")
            #probability = marginals.reshape(-1)
            #print(f"marginals shape is : {marginals.shape}")
            positive_probability = marginals[:,:, 1]
            positive_probability = positive_probability.reshape(-1)
            #predictions = (positive_probability > 0.55).long()
            predictions = positive_probability.cpu()
            logger.info(f"max of marginals in dim = -1 is:{torch.max(positive_probability)}")


            logits_ner = torch.tensor(marginals, dtype=torch.float32).cpu()
            labels1 = labels1.reshape(-1)
            logits_ner = logits_ner.reshape(-1, logits_ner.shape[-1])
            preds = logits_ner.argmax(dim=-1)
            
            # acc = (true == pred).mean()

            accuracy1 = metric.compute(predictions=preds, references=labels1)
            auc = roc_auc_score(labels1, logits_ner[:,1])
            f1 = f1_score(labels1, preds, average='weighted') 
            mcc = matthews_corrcoef(labels1, preds)
            recall = recall_score(labels1, preds)

            logits2 = torch.tensor(logits2, dtype=torch.float32)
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
                    auc2 = roc_auc_score(valid_labels, valid_logits, multi_class='ovr', average='weighted')
                else:
                    auc2 = 0
                f12 = f1_score(valid_labels, valid_preds, average='weighted') 
                #print(f'auc = {auc} \n f1 = {f1}')
                mcc2 = matthews_corrcoef(valid_labels, valid_preds)
                recal2 = recall_score(valid_labels, valid_preds, average='weighted')

            ner_metrics = {
                "ner_accuracy": accuracy1["accuracy"],
                #"ner_acc": acc,
                "ner_auc": auc,  # 二分类AUC
                "ner_f1": f1,
                "ner_mcc": mcc,
                "ner_recall": recall,
                "count_1": torch.sum(preds == 1).item(), 
                "max_mp": torch.max(positive_probability)
            }
            crf_metrics = {
                "crf_accuracy": metric.compute(predictions=paths, references=labels1)["accuracy"],
                "crf_f1": f1_score(labels1, paths, average='weighted'),
                "crf_mcc": matthews_corrcoef(labels1, paths),
                "crf_recall": recall_score(labels1, paths),
                "crf_count_1": np.sum(paths == 1) 
            }
            lansig_metrics = {
                "LANSIG_accuracy": accuracy2["accuracy"],
                "LANSIG_auc": auc2,  # 二分类AUC
                "LANSIG_f1": f12,
                "LANSIG_mcc": mcc2,
                "LANSIG_recall": recal2
            }
    

            return {**ner_metrics, **crf_metrics, **lansig_metrics}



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
    ner_model = GenomixMLMCombine3(
        model = genomix_masked_model,
        config=genomix_config, 
        lora_config = lora_config
    )
    last_checkpoint_finetune = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_combine_3X_3C_1010/genomix-masked_lm-1024/bestmodel_1026_infe'
    ner_model.load_pretrained(last_checkpoint_finetune)
    mlm_model = GenomixMLMCRF(
        model = ner_model,
        config=genomix_config, 
        num_labels = 2,
        pos_weight = 50.0
    )

    
    mlm_model.config.use_cache = False
    logger.info(f"finetuning model size: {sum(t.numel() for t in mlm_model.parameters())/1000**2:.1f}M parameters")
    
    data_collator = DataCollatorForCRF(tokenization.tokenizer, mlm_probability=0.05)
    ############################################################################
    # finetuning Trainer
    ############################################################################

    trainer = TrainerMLMCRF(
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

