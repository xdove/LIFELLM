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

import evaluate

sys.path.append('..')

from training.trainer_config import GenoMixTrainingConfig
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

TRITON_CACHE_DIR = "/tmp/.triton/cache"

logger = logging.getLogger(__name__)


def main():
    parser = HfArgumentParser((
        GenoMixTrainingConfig,
    ))

    training_args, = parser.parse_args_into_dataclasses()

    assert training_args.model_type == "causal_lm", "model_type must be causal_lm"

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

    data_config = GenoMixDataConfig(
        training_args.model_training_data_name, 
        model_max_length, 
        training_args.model_training_data_root_dir
    )

    logger.info(f"CAUSAL_LM training for {training_args.model_training_data_name} with input length {model_max_length} and d_model {training_args.model_embedding_dim}")

    logger.info(f"train file: {data_config.input_train_tokenized_input_ids_file}")
    logger.info(f"test file: {data_config.input_test_tokenized_input_ids_file}")
    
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
        # add_bos_token = True,
        # add_eos_token = True,
    ))

    with training_args.main_process_first(desc="loading tokenized data"):
        n_trn_samples_str = os.path.basename(data_config.input_train_tokenized_input_ids_file).split('.')[0].strip()
        # n_trn_samples_str = data_config.input_train_tokenized_input_ids_file.split('-')[-1].strip()
        if n_trn_samples_str.isnumeric():
            n_trn_samples = int(n_trn_samples_str)
        else:
            logger.info("calculate total input samples in training data......")
            with open(data_config.input_train_tokenized_input_ids_file, 'r') as f:
                n_trn_samples = sum(1 for _ in f)
        
        logger.info(f"total training samples: {n_trn_samples}")

        trn_dat = GenoMixDataIterableDatasetV1(
            data_config.input_train_tokenized_input_ids_file,
            total_examples = n_trn_samples,
        )
        # trn_dat = GenoMixDataIterableDatasetV2(
        #     data_config.input_train_tokenized_input_ids_file
        # )
        # trn_dat = GenoMixDataDataset(
        #     {"train": data_config.input_train_tokenized_input_ids_file},
        #     num_proc=10,
        # )
        # trn_dat = ceate_hg_dataset(
        #     {"train": data_config.input_train_tokenized_input_ids_file},
        #     num_proc=10,
        # )
        # logger.info(f"training data: \n{trn_dat}")

        n_tst_samples_str = os.path.basename(data_config.input_test_tokenized_input_ids_file).split('.')[0].strip()
        # n_tst_samples_str = data_config.input_test_tokenized_input_ids_file.split('-')[-1].strip()
        if n_tst_samples_str.isnumeric():
            n_tst_samples = int(n_tst_samples_str)
        else:
            logger.info("calculate total input samples in testing data......")
            with open(data_config.input_test_tokenized_input_ids_file, 'r') as f:
                n_tst_samples = sum(1 for _ in f)
        logger.info(f"total testing samples: {n_tst_samples}")

        # The following code will lead to Unkonwn number of samples
        tst_dat = GenoMixDataIterableDatasetV1(
            data_config.input_test_tokenized_input_ids_file,
            total_examples = n_tst_samples,
        )
        # tst_dat = GenoMixDataIterableDatasetV2(
        #     data_config.input_test_tokenized_input_ids_file
        # )
        # tst_dat = GenoMixDataDataset(
        #     {"test": data_config.input_test_tokenized_input_ids_file},
        #     num_proc=10,
        # )
        # tst_dat = ceate_hg_dataset(
        #     {"test": data_config.input_test_tokenized_input_ids_file},
        #     num_proc=10,
        # )
        # logger.info(f"testing data: \n{tst_dat}")

    if training_args.do_train:
        if training_args.max_train_samples is not None and training_args.max_train_samples < n_trn_samples:
            logging.info(f"Sampling the first {training_args.max_train_samples} samples in training dataset for training...")
            data_list = []
            for i, i_data in enumerate(trn_dat):
                data_list.append(i_data)
                if i > training_args.max_train_samples:
                    break
            trn_dat = data_list
            logging.info(f"DONE: sampling training samples in training dataset for training")

    if training_args.do_eval:
        if training_args.max_eval_samples is not None and training_args.max_eval_samples < n_tst_samples:
            logging.info(f"Sampling the first {training_args.max_eval_samples} samples in test dataset for evaluation...")
            data_list = []
            for i, i_data in enumerate(tst_dat):
                data_list.append(i_data)
                if i > training_args.max_eval_samples:
                    break
            tst_dat = data_list
            logging.info(f"DONE: sampling testing samples in test dataset for evaluation")

        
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
        
        metric_acc = evaluate.load("metrics/accuracy")

        def compute_metrics(eval_preds: EvalPrediction):
            # for evaluation          
            preds, labels = eval_preds

            # print(f"preds[:10,0:51], {preds[:10,:51]}")
            # print(f"labels[:10,1:51], {labels[:10,:51]}")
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
    
    d_model = training_args.model_embedding_dim # 128, 256
    d_intermediate = d_model * 2
    
    # NOTE: this is the number of layers in the backbone
    lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers         
    logger.info(f">>>number of lt_pre_layers: {lt_pre_n_layers}, mid_layers: {n_layers}, lt_post_layers: {lt_post_n_layers}.")
               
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

    # # backbone_block_idx_start = backbone_block_idx_start if backbone_block_idx_start[-1] < n_layers else backbone_block_idx_start[:-1]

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
    logger.info(f"GenoMix config: \n{genomix_config.to_json_string(use_diff=True)}")  
    ############################################################################
    # config model end
    ############################################################################

    # initialize mode
    if training_args.model_retrain_from_checkpoint:
        logger.info(f"retrain from checkpoint: {training_args.pretrain_checkpoint}")

        genomix_causallm_model = GenoMixForCausalLM.from_pretrained(
            training_args.pretrain_checkpoint,

            config=genomix_config,
            local_files_only=True,
        )
    else:
        genomix_causallm_model = GenoMixForCausalLM(genomix_config)
    #
    # when calling torch.compile(), there raise an error:
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/site-packages/torch/_inductor/runtime/hints.py", line 36, in <module>
    # [rank8]:     attr_desc_fields = {f.name for f in fields(AttrsDescriptor)}
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/dataclasses.py", line 1198, in fields
    # [rank8]:     raise TypeError('must be called with a dataclass type or instance') from None
    # [rank8]: TypeError: must be called with a dataclass type or instance
    #
    # opt_genomix_causallm_model = torch.compile(genomix_causallm_model, mode='max-autotune')

    logger.info(f"model: \n{genomix_causallm_model}")
    # logger.info(f"device: {genomix_causallm_model.device}")
    logger.info(f"num params: {genomix_causallm_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_causallm_model.num_parameters(only_trainable=True)}")

    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")
    
    logger.info(f"^^^^^^^^model config steps: {genomix_causallm_model.config.moe_cfg}")

    ############################################################################
    # training
    ############################################################################
    # Initialize our Trainer

    trainer = GenoMixTrainer(
        model=genomix_causallm_model,
        args=training_args,
        train_dataset=trn_dat if training_args.do_train else None,
        eval_dataset=tst_dat if training_args.do_eval else None,
        processing_class=tokenization.tokenizer,
        data_collator=GenoMixDataCollatorForCausalLM(tokenizer=tokenization.tokenizer),
        compute_metrics=compute_metrics if training_args.do_eval else None,
        preprocess_logits_for_metrics=preprocess_logits if training_args.do_eval else None,
    )

    logger.info(">>>>>>>>>>>>>>>>Start training and evaluatoin......")
    if training_args.do_train:
        checkpoint = None
        if not training_args.model_retrain_from_checkpoint:
            if training_args.resume_from_checkpoint is not None:
                checkpoint = training_args.resume_from_checkpoint
            elif last_checkpoint is not None:
                checkpoint = last_checkpoint
        
        train_result = trainer.train(resume_from_checkpoint=checkpoint, ignore_keys_for_eval=["aux_loss"])

        trainer.save_model(training_args.output_dir)  # Saves the tokenizer too for easy upload

        metrics = train_result.metrics

        max_train_samples = (
            training_args.max_train_samples if training_args.max_train_samples is not None else n_trn_samples
        )
        metrics["train_samples"] = max_train_samples

        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()


    # Evaluation
    if training_args.do_eval:

        logger.info(">>> GenoMix Start evaluation......")

        metrics = trainer.evaluate()

        max_eval_samples = training_args.max_eval_samples if training_args.max_eval_samples is not None else n_tst_samples
        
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

    logger.info("<<<<<<<<<<<<<<<<Done")


if __name__ == "__main__":
    # just used for triton cache
    # os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR

    # if not os.path.exists(TRITON_CACHE_DIR):
    #     os.makedirs(TRITON_CACHE_DIR, mode=0o777, exist_ok=True)

    main()



