#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		train_mlm_token_cls.py
@Time    :   	2025/09/08 16:58:09
@Author  :   	Yong Bai
@Contact :   	baiyong at genomics.cn
@License :   	(C)Copyright 2023-2025, Yong Bai

    Licensed under the Apache License, Version 2.0 (the 'License');
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an 'AS IS' BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

@Desc    :   	 fine-tuning SNP recognization and pathogenicity classification, (token classification problem)

"""


import copy
import sys
import os
import logging
import math
import json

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
from peft import LoraConfig, get_peft_model

from datasets import load_dataset,load_from_disk, Features, Sequence, Value

import evaluate

sys.path.append('..')

from training.trainer_config_token_cls import GenoMixTokenClsTrainingArgs
from training.data_config import GenoMixDataConfig
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from genomix.data_builder.datasets import (
    GenoMixDataIterableDatasetV1,
    GenoMixDataIterableDatasetV2,
    GenoMixDataDataset,
    GenoMixTextFileDataset,
    ceate_hg_dataset,
)
from genomix.data_builder.data_collator import GenoMixDataCollatorForTokenClassification

from genomix.models.genomix_modeling import (
    GenoMixModel,
    GenoMixForMaskedLM, 
    GenoMixMLMPeftModelForTokenClassification, 
    # GenoMixMLMPreTrainedModelForTokenClassification,
)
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
from genomix.trainer.trainer import (
    GenoMixTrainer,
    GenoMixContrastiveTrainer
)

TRITON_CACHE_DIR = "/tmp/.triton/cache"

logger = logging.getLogger(__name__)

def main():
    parser = HfArgumentParser((
        GenoMixTokenClsTrainingArgs,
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

    # with training_args.main_process_first(desc="loading tokenized data"):
        
    #     logger.info("loading samples......")
    #     datadict = load_from_disk(training_args.model_training_data_root_dir)
        
    #     trn_ds = datadict['train']
    #     tst_ds = datadict['vali']

    with training_args.main_process_first(desc="loading tokenized data"):
        
        logger.info("loading samples......")
        datadict = load_from_disk(training_args.model_training_data_root_dir)
        
        trn_ds = datadict['train']
        tst_ds = datadict['eval']

    trn_ds = trn_ds.filter(lambda example: example["CLNSIG_id"] <= 4  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    tst_ds = tst_ds.filter(lambda example: example["CLNSIG_id"] <= 4  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    logger.info(f" The trn_ds dataset after filtering is: {trn_ds}")
    logger.info(f" The test dataset after filtering is: {tst_ds}")
 
    def reset_labels(example):
        if int(example["CLNSIG_id"]) <= 1:
            example["CLNSIG_class"] = 0 
        elif int(example["CLNSIG_id"]) <= 3:
            example["CLNSIG_class"] = 1
        else:
            example["CLNSIG_class"] = 2
        return example
    trn_ds = trn_ds.map(reset_labels)
    tst_ds = tst_ds.map(reset_labels) 
    from collections import Counter
    logger.info(f" The Number of sample CLNSIG_id==0 is: {Counter(trn_ds['CLNSIG_class'])}") 
    logger.info(f" The CLNSIG_id of test dataset is: {trn_ds.unique('CLNSIG_class')}") 
    logger.info(f" The CLNSIG_id of test dataset is: {tst_ds.unique('CLNSIG_class')}") 
        
    if training_args.do_train:
        if training_args.max_train_samples is not None:
            logger.info(f"Sampling the first {training_args.max_train_samples} samples in training dataset for training...")
            trn_ds = trn_ds.select(range(training_args.max_train_samples))

    if training_args.do_eval:
        if training_args.max_eval_samples is not None:
            logger.info(f"Sampling the first {training_args.max_eval_samples} samples in test dataset for evaluation...")
            tst_ds = tst_ds.select(range(training_args.max_eval_samples))

        
        # # preprocess logits for metric when evaluation
        # def preprocess_logits(logits, labels):
        #     if isinstance(logits, tuple):
        #         # Depending on the model and config, logits may contain extra tensors,
        #         # like past_key_values, but logits always come first
        #         logits = logits[0]

        #     # print(f"metrics_labels:{labels.shape}")
        #     # print(f"metrics_logits:{logits.shape}")
        #     # NOTE: important:
        #     # https://discuss.huggingface.co/t/evalprediction-returning-one-less-prediction-than-label-id-for-each-batch/6958/6
        #     # https://github.com/huggingface/transformers/blob/198c335d219a5eb4d3f124fdd1ce1a9cd9f78a9b/src/transformers/trainer.py#L2647
        #     #
        #     # if isinstance(outputs, dict):
        #     #     logits = tuple(v for k, v in outputs.items() if k not in ignore_keys + ["loss"])
        #     # else:
        #     #     logits = outputs[1:]
        #     #
        #     # NOTE: This will discard the first element if your outputs is not a dictionary. 
        #     # My original outputs is a tensor and I wrap it to a dictionary to solve the question.
        #     #

        #     return logits.argmax(dim=-1)
        
        # metric_acc = evaluate.load("metrics/accuracy")
        f1_score = evaluate.load("metrics/f1")
        precision_score = evaluate.load("metrics/precision")
        recall_score = evaluate.load("metrics/recall")
        # auc_score = evaluate.load("metrics/roc_auc")

        def compute_metrics(eval_pred: EvalPrediction):
            logits, labels = eval_pred.predictions, eval_pred.label_ids
            # logits: ([B, seq_len, 2], [B, seq_len, 3]), labels: [B, seq_len, 2] 
            
            snp_logits = logits[0]  # snp_logits: numpy
            # logger.info(f"snp_logits: {snp_logits.shape}")
            snp_pred = snp_logits.argmax(axis=-1).reshape(-1)
            snp_labels = labels[..., 0].reshape(-1)
            # Compute per-label macro F1 (handles imbalance by averaging classes equally)
            f1_snp = f1_score.compute(predictions=snp_pred, references=snp_labels,average='macro')['f1']
            recall_snp = recall_score.compute(predictions=snp_pred, references=snp_labels, average='macro', zero_division=0.0)['recall']
            precision_snp = precision_score.compute(predictions=snp_pred, references=snp_labels,average='macro', zero_division=0.0)['precision']
            # auc_snp = auc_score.compute(references=snp_labels, prediction_scores=snp_logits.reshape(-1, snp_logits.shape[-1])[:,-1], multi_class='ovr')['roc_auc']

            if len(logits)>1:
                pathogenic_logits = logits[1]
                # logger.info(f"pathogenic_logits: {pathogenic_logits.shape}")
                pathogenic_pred = pathogenic_logits.argmax(axis=-1).reshape(-1)
                pathogenic_labels = labels[..., 1].reshape(-1)

                # Compute per-label macro F1 (handles imbalance by averaging classes equally)
                f1_pathogenic = f1_score.compute(predictions=pathogenic_pred, references=pathogenic_labels,average='macro')['f1']
                recall_pathogenic = recall_score.compute(predictions=pathogenic_pred, references=pathogenic_labels, average='macro', zero_division=0.0)['recall']
                precision_pathogenic = precision_score.compute(predictions=pathogenic_pred, references=pathogenic_labels,average='macro', zero_division=0.0)['precision']
                # auc_pathogenic = auc_score.compute(references=pathogenic_labels, prediction_scores=pathogenic_logits.reshape(-1, pathogenic_logits.shape[-1]), multi_class='ovr')['roc_auc']

            return {
                'f1_snp': f1_snp,
                'precision_snp': precision_snp,
                'recall_snp': recall_snp,
                # 'roc_auc_snp': auc_snp,
                'f1_pathogenic': f1_pathogenic if len(logits)>1 else 0.0,
                'precision_pathogenic': precision_pathogenic if len(logits)>1 else 0.0,
                'recall_pathogenic': recall_pathogenic if len(logits)>1 else 0.0,
                # 'roc_auc_pathogenic': auc_pathogenic if len(logits)>1 else 0.0

            }
    # original columns:['input_ids', 'input_ner', 'variant_type', 'variant_id', 'gene_name', 'CLNSIG_id', 'CLNSIG', 'AF', 'AF_id', 'MC', 'chr', 'pos', 'ref', 'alt', 'location']
    trn_ds = trn_ds.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'MC', 'chr', 'pos', 'ref', 'alt'])
    tst_ds = tst_ds.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'MC', 'chr', 'pos', 'ref', 'alt'])
    
    n_trn_samples = len(trn_ds)
    n_tst_samples = len(tst_ds)

    logger.info(f"trn_ds(n={n_trn_samples}): \n{trn_ds}")
    logger.info(f"tst_ds(n={n_tst_samples}): \n{tst_ds}")

    ############################################################################
    # loading pretrained base model
    ############################################################################
    # for name, module in base_genomix_masked_model.named_modules():
    #     if "fc1" in name or "fc2" in name:
    #         print(name)  

    base_model = GenoMixModel.from_pretrained(
            training_args.pretrain_checkpoint
            # local_files_only=True,
        )
    base_model.config.name_or_path = training_args.pretrain_checkpoint
    base_model.config.downstreaming_task_cfg = training_args.downstreaming_task_cfg

    peft_config = LoraConfig(**training_args.lora_cfg)
    genomix_snp_model = GenoMixMLMPeftModelForTokenClassification(base_model, peft_config)

    # peft_config = LoraConfig.from_pretrained('/home/share/huadjyin/home/baiyong01/projects/genomix/model_output/genomix-masked_lm-8192-finetuning-SNP-token-cls')
    # genomix_snp_model = GenoMixMLMPeftModelForTokenClassification.from_pretrained(
    #     base_model,
    #     model_id='/home/share/huadjyin/home/baiyong01/projects/genomix/model_output/genomix-masked_lm-8192-finetuning-SNP-token-cls',
    #     config=peft_config
    # )

    # logger.info(f'pretrained peft model: \n{genomix_snp_model}')
    
    logger.info(f"model: \n{genomix_snp_model}")
    logger.info(f"model config: \n{genomix_snp_model.base_model.config}")
    logger.info(f"num params: {genomix_snp_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_snp_model.num_parameters(only_trainable=True)}")
    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    ############################################################################
    # training
    ############################################################################
    # Initialize our Trainer
    # logger.info(f"{trn_ds.features}")
    # logger.info(f"{trn_ds[0].keys()}")
    trainer = GenoMixContrastiveTrainer(
        model=genomix_snp_model,
        args=training_args,
        train_dataset=trn_ds if training_args.do_train else None,
        eval_dataset=tst_ds if training_args.do_eval else None,
        processing_class=tokenization.tokenizer,
        data_collator=GenoMixDataCollatorForTokenClassification(
            # corrupted_flip_prob=contrastive_samples_cfg.get('flip_prob', 0.15), 
            # corruption_type=contrastive_samples_cfg.get('corruption_type', 'random_flip'),
        ),
        compute_metrics=compute_metrics if training_args.do_eval else None,
    )

    logger.info(">>>>>>>>>>>>>>>>Start training and evaluatoin......")
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint
        elif last_checkpoint is not None:
            checkpoint = last_checkpoint
        
        train_result = trainer.train(resume_from_checkpoint=checkpoint)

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

    with training_args.main_process_first(desc="clean cache files"):
        trn_ds.cleanup_cache_files()
        tst_ds.cleanup_cache_files()

    logger.info("<<<<<<<<<<<<<<<<Done")


if __name__ == "__main__":
    # just used for triton cache
    # os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR

    # if not os.path.exists(TRITON_CACHE_DIR):
    #     os.makedirs(TRITON_CACHE_DIR, mode=0o777, exist_ok=True)

    main()



