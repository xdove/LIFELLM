#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		train_mlm.py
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
from torch.utils.data import DataLoader
# import this FIRST, before anything from the pytorch or transformer libraries.
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

#
# Why appear the following warning?
# ------------------------
# huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
# To disable this warning, you can either:
#   - Avoid using `tokenizers` before the fork if possible
#   - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
# ------------------------
# Caused by fast tokenizer in streaming mode or DataCollatorForLanguageModeling
# See: https://stackoverflow.com/questions/62691279/how-to-disable-tokenizers-parallelism-true-false-warning
# and  https://github.com/huggingface/transformers/issues/5486#issuecomment-833768404
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import torch.nn.functional as F
import torch
import datasets
from transformers import (
    HfArgumentParser,
    set_seed,
    EvalPrediction,
)
import transformers
from transformers.utils import check_min_version
from transformers.trainer_utils import get_last_checkpoint
from accelerate import Accelerator
import evaluate
import random
import sys
import os


sys.path.append('..')


from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization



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
# from transformers import JambaModel


TRITON_CACHE_DIR = "/tmp/.triton/cache"

logger = logging.getLogger(__name__)
from sklearn.metrics import roc_auc_score, f1_score,matthews_corrcoef,r2_score,mean_squared_error
from typing import Any, List, Mapping, NewType
from scipy.stats import pearsonr
from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from downstream.finetune_config.data_config import GenoMixDataConfig
from downstream.finetune_tools.Model_from_Genomix import GenomixWithClassfictionCombine
from downstream.finetune_tools.datacollactor_for_Genomix import DataCollatorForMaskedLMCombine
from downstream.finetune_tools.trainer_for_Genomix import GenomixMaskLMCombineTrainer
from peft import get_peft_model, LoraConfig, PeftModel

def main():
    parser = HfArgumentParser((
        GenoMixTrainingConfig,
    ))

    training_args, = parser.parse_args_into_dataclasses()

    assert training_args.model_type == "masked_lm", "model_type must be masked_lm"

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

    # Detecting last checkpoint.
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError(
                f"Output directory ({training_args.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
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
     

    if training_args.do_eval:
        
        # preprocess logits for metric when evaluation
        def preprocess_logits(logits, labels):
            logits1, logits2, logits3 = logits
            preds  = []

            preds.append(F.softmax(logits1.float(), dim=-1))
            preds.append(F.softmax(logits2.float(), dim=-1))
            preds.append(logits3.float())
            
            return preds

        
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):
            logits1, logits2, logits3 = eval_preds.predictions
            labels = eval_preds.label_ids
            labels1 = labels['labels1']
            labels2 = labels['labels2']
            labels3 = labels['labels3']
  
            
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
            accuracy1 = metric.compute(predictions=preds1_acc, references=labels1)


            auc = roc_auc_score(labels1, preds1_acc)
            f1 = f1_score(labels1, preds1_acc, average='weighted') 
            #print(f'auc = {auc} \n f1 = {f1}')
            mcc = matthews_corrcoef(labels1, preds1_acc)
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
                
                auc2 = roc_auc_score(valid_labels, valid_logits, multi_class='ovr')
                f12 = f1_score(valid_labels, valid_preds, average='weighted') 
                #print(f'auc = {auc} \n f1 = {f1}')
                mcc2 = matthews_corrcoef(valid_labels, valid_preds)
                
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
            ner_metrics = {
                "ner_accuracy": accuracy1["accuracy"],
                "ner_auc": auc,  # 二分类AUC
                "ner_f1": f1,
                "ner_mcc": mcc
            }

            lansig_metrics = {
                "LANSIG_accuracy": accuracy2["accuracy"],
                "LANSIG_auc": auc2,  # 三分类AUC
                "LANSIG_f1": f12,
                "LANSIG_mcc": mcc2
            }
    
            # ===== 回归指标 =====
            af_metrics = {
                "AF_r2score":r2_s,
                "AF_pearsonr": corr1,
                "AF_mse": mse1
            }

            return {**ner_metrics, **lansig_metrics, **af_metrics}
    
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

    # # layer index config
    # attn_layer_idx = []
    # ffn_layer_idx = []
    # moe_layer_idx = []

    # # add attn layers 
    # attn_layer_idx_interval = 4                     # default 4
    # ffn_idx_in_block_divisible_by = None            # default 2
    # moe_idx_in_block_divisible_by = 4               # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

    # if attn_layer_idx_interval is not None and isinstance(attn_layer_idx_interval, int):
    #     idx1 = np.arange(0, n_layers, attn_layer_idx_interval)[1:]
    #     idx2 = np.arange(0, len(idx1))
    #     attn_idx = idx1 + idx2
    #     attn_idx = attn_idx[attn_idx<n_layers]
    #     attn_layer_idx = attn_idx.tolist()
    #     ffn_layer_idx = copy.deepcopy(attn_layer_idx)   # each attn layer must be followed by a ffn layer
    
    # # mamba2 layer block idx
    # extend_idx = np.array([-1] + attn_layer_idx + [n_layers])
    # backbone_block_idx_start = extend_idx[:-1] + 1
    # backbone_block_idx_end_inclusive = extend_idx[1:] - 1
    # backbone_blocks_idx = tuple(zip(backbone_block_idx_start, backbone_block_idx_end_inclusive)) 
    
    # for layer_idx_start, layer_idx_end in backbone_blocks_idx:
    #     i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
    #     if layer_idx_start < n_layers:
    #         if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
    #             i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
    #             ffn_layer_idx.extend(i_ffn_idx.tolist())
    #         if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
    #             i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
    #             moe_layer_idx.extend(i_moe_idx.tolist())

    # # add moe layer to the last layer
    # if (layer_idx_start < n_layers 
    #     and n_layers-1 not in moe_layer_idx
    #     and moe_idx_in_block_divisible_by is not None 
    #     and isinstance(moe_idx_in_block_divisible_by, int)):
    #     moe_layer_idx = moe_layer_idx + [n_layers-1]

    # if len(ffn_layer_idx) > 0 and len(moe_layer_idx)>0:
    #     ffn_layer_idx = list(set(ffn_layer_idx)-set(moe_layer_idx))
    #     ffn_layer_idx = sorted(ffn_layer_idx)
    #     moe_layer_idx = sorted(moe_layer_idx)

    # layer index config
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
    logger.info(f"GenoMix config: \n{genomix_config.to_json_string(use_diff=True)}")  
    ############################################################################
    # config model end
    ############################################################################

    # initialize mode
    

    #
    # when calling torch.compile(), there raise an error:
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/site-packages/torch/_inductor/runtime/hints.py", line 36, in <module>
    # [rank8]:     attr_desc_fields = {f.name for f in fields(AttrsDescriptor)}
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/dataclasses.py", line 1198, in fields
    # [rank8]:     raise TypeError('must be called with a dataclass type or instance') from None
    # [rank8]: TypeError: must be called with a dataclass type or instance
    #
    # opt_genomix_causallm_model = torch.compile(genomix_causallm_model, mode='max-autotune')

    #logger.info(f"model: \n{genomix_masked_model}")
    # logger.info(f"device: {genomix_causallm_model.device}")
    #logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    #logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")

    #logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    #logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    #logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    #logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    ############################################################################
    # training
    ############################################################################
    # Initialize our Trainer

    logger.info(">>>>>>>>>>>>>>>>Start training and evaluatoin......")
    dataset_dir = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_SVN_1024_best_410'
    # 加载数据集
    dataset = datasets.load_from_disk(dataset_dir)

    # 设置随机种子以保证结果的可重复性
    np.random.seed(48)

    # 获取训练集
    train_datasets = datasets.concatenate_datasets([dataset['train'], dataset['val']])
    #train_datasets = datasets.DatasetDict()
    #train_datasets['train'] = dataset
    logger.info(train_datasets)
    k_folds = 5
    indices = np.arange(len(train_datasets))
    np.random.shuffle(indices)  # 打乱索引
    folds = np.array_split(indices, k_folds)
    # 创建10个DatasetDict对象来存储每个折叠的训练集和验证集
    for i in range(k_folds):
        # 验证集是当前折叠的索引
        genomix_masked_model = GenoMixForMaskedLM(
            genomix_config
        )
        lora_rank = 8
        lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
        ft_mlm_model_LINSIG = GenomixWithClassfictionCombine(
                model = genomix_masked_model,
                config=genomix_config, 
                lora_config = lora_config,
        )
        val_indices = folds[i]
        # 训练集是除了当前折叠之外的所有索引
        train_indices = np.concatenate(folds[:i] + folds[i+1:])
        train_lines = [str(number) + ',' for number in train_indices]
        val_lines = [str(number) + ',' for number in val_indices]
        with open(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/5_folds_420/5folds_{i}_train.txt', 'w') as f:
            f.writelines(train_lines)
        with open(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/5_folds_420/5folds_{i}_val.txt', 'w') as f:
            f.writelines(val_lines)
        # 使用这些索引来创建子数据集
        print(train_indices.shape)
        #train_indices = train_indices.tolist()
        #print(len(train_indices))
        #val_indices = val_indices.tolist()
        #train_list =np.random.choice(train_indices, size=1000000, replace=False).tolist()
        #val_list =np.random.choice(val_indices, size=100000, replace=False).tolist()
        #print(len(train_list))
        #print(len(val_list))
        #train_list = random.sample(train_indices, 100000)
        #val_list = random.sample(val_indices, 5000)
        train_dataset = train_datasets.select(train_indices)
        eval_dataset = train_datasets.select(val_indices)
        logger.info(f"train_dataset is: {train_dataset}")
        logger.info(f"eval_dataset is: {eval_dataset}")
        if training_args.max_eval_samples is not None:
            max_eval_samples = min(len(eval_dataset), training_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        #data_collator=GenoMixDataCollatorForMaskedLM(tokenizer=tokenization.tokenizer, mlm_probability=0.15)
        #dataloader = DataLoader(train_dataset, batch_size=4, shuffle=False, collate_fn=data_collator,num_workers=16)
        #for batch in dataloader:
        #    input_ids = batch['input_ids'].to(training_args.device)
        #    labels = batch['labels'].to(training_args.device)
        #    accelerator = Accelerator()
        #    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        #        model, optimizer, train_dataloader, eval_dataloader
        #    )
        #    output =  genomix_masked_model_i(input_ids=input_ids,  return_dict=True)
        #    loss = outputs.loss
        #    accelerator.backward(loss)

        #    optimizer.step()
        #    lr_scheduler.step()
        #    optimizer.zero_grad()
        #    progress_bar.update(1)
        #    if isinstance(alt_out, tuple):
        #        print(f"alt_out is tuple")
        #        alt_out = alt_out[0]

        #    alt_logits = alt_out.logits
        #    preds = logits.argmax(dim=-1)
        #    mask = labels != -100
        #    labels = labels[mask]
        #    preds = preds[mask]

        #    logger.info(metric_acc.compute(predictions=preds, references=labels))

        trainer = GenomixMaskLMCombineTrainer(
        model=ft_mlm_model_LINSIG,
        args=training_args,
        train_dataset=train_dataset if training_args.do_train else None,
        eval_dataset=eval_dataset if training_args.do_eval else None,
        processing_class=tokenization.tokenizer,
        data_collator= DataCollatorForMaskedLMCombine(tokenization.tokenizer, mlm_probability=0.15),
        compute_metrics=compute_metrics if training_args.do_eval else None,
        preprocess_logits_for_metrics=preprocess_logits if training_args.do_eval else None,
    )
        logger.info(f"current trainer's model is {trainer.model}")
        logger.info(f"fold_{i}<<<<<<<<<<<<<<<<Starting")
        if training_args.do_train:
            
            train_result = trainer.train(resume_from_checkpoint=None, ignore_keys_for_eval=["aux_loss"])

            #trainer.save_model(training_args.output_dir)  # Saves the tokenizer too for easy upload

            metrics = train_result.metrics

            max_train_samples = (
                training_args.max_train_samples if training_args.max_train_samples is not None else 10000
            )
            metrics["train_samples"] = max_train_samples

            trainer.log_metrics("train", metrics)
            trainer.save_metrics("train", metrics)
            trainer.save_state()


        # Evaluation
        
        if training_args.do_eval:

            logger.info(">>> GenoMix Start evaluation......")

            metrics = trainer.evaluate()

            max_eval_samples = training_args.max_eval_samples if training_args.max_eval_samples is not None else 100000
            
            metrics["eval_samples"] = max_eval_samples
            
            try:
                perplexity = math.exp(metrics["eval_loss"])
            except OverflowError:
                perplexity = float("inf")
            metrics["perplexity"] = perplexity

            trainer.log_metrics("eval", metrics)
            trainer.save_metrics("eval", metrics)

        # with training_args.main_process_first(desc="clean cache files"):
        #     trn_dat.cleanup_cache_files()
        logger.info(f"fold_{i}<<<<<<<<<<<<<<<<Done")


if __name__ == "__main__":
    # just used for triton cache
    # os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR

    # if not os.path.exists(TRITON_CACHE_DIR):
    #     os.makedirs(TRITON_CACHE_DIR, mode=0o777, exist_ok=True)

    main()



