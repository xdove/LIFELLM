#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		trainer_config_token_cls.py
@Time    :   	2025/09/08 17:03:40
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

@Desc    :   	 trainer configuration for token classification

"""


import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional
from transformers import TrainingArguments  # 4.47.1

input_max_len = 8*1024   # [1024, 8*1024, 128*1024, 512*1024, 1024*1024]

# training data root dir
# random SNP position in the sequence
data_root_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnomad41_l024_tokened_vusintest_3X_910"
# data_root_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
# center SNP position in the sequence
# data_root_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnomad41_l024_tokened_vusintest_903"

# we only focus on masked lm model
model_type = "masked_lm" # "masked_lm" or "causal_lm"

BATCH_SIZE = 16

# /home/share/huadjyin/home/xiaodefu/project/genomix/training/train_mlm_token_cls.py

# =======================
# hyperparameter setting
DOWNSTREAMING_TASK_CFG = {
    "hidden_dropout_prob": 0.1,
    "num_labels": {'snp_classifier': 2, 'pathogenic_classifier': 3}, #
    # 'last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted'
    "pool_strategy": "first",                                 
    "pool_output_seq_len": 1,                                
    "sequence_problem_type": "token_classification",  
}

LORA_CFG={
    'r': 8, 
    'lora_alpha': 32,
    'lora_dropout':0.1,
    'target_modules': ["in_proj", "out_proj", "mlp.fc1", "mlp.fc2"],
    'modules_to_save': ['snp_classifier', 'pathogenic_classifier']   
}

LOSS_CFG={
    "supervised_loss":{
        'loss_type': 'focal_loss',  # focal_loss or ce_loss
        'class_weights': { # class_weights will become alpha for focal loss, or class_weight for ce loss
            'snp_classifier': [0.01, 0.99],  # 0: non-snp, 1: snp
            'pathogenic_classifier': [0.19, 0.31, 0.50] # 0: b, 1: p, 2:vus
        },
        'fl_gamma': 2.0,
        'fl_reduction': 'mean',
    },
    "contrastive_loss":{
        "sample_mode": 'in_batch', # in_batch or corruption

        "corruption_num_augments": BATCH_SIZE-1,
        'corruption_enable_masking': True,
        'corruption_masking_prob': 0.15,
        'corruption_flip_prob': 0.1,

        "loss_type": 'info_nce_loss', # info_nce_loss or moco_loss
        "temperature": 0.5,
        "lambda_contrast": 0.5,

        "info_nce_neg_sample_size": 512,

        "moco_queue_size": 4096,
        "moco_momentum": 0.999,
    },
}

# =======================

TRAIN_OUTPUT_DIR = os.path.join(
    os.path.expanduser('~'), 
    f"projects/genomix/model_output/genomix-{model_type}-{input_max_len}-finetuning-SNP-token-cls"
)

TRAIN_LOG_DIR = os.path.join(TRAIN_OUTPUT_DIR, "log")
if not os.path.exists(TRAIN_OUTPUT_DIR):
    os.makedirs(TRAIN_OUTPUT_DIR, exist_ok=True)
if not os.path.exists(TRAIN_LOG_DIR):
    os.makedirs(TRAIN_LOG_DIR, exist_ok=True)

# pre-trained GenoMix base model with T2T, ChnineseT2T and multi-species
PRETRAINED_MODEL_DIR = os.path.join(
    os.path.expanduser('~'), 
    "repo/genomix/model/mlm/integrated/checkpoint-16000")

@dataclass
class GenoMixTokenClsTrainingArgs(TrainingArguments):
    
    output_dir: str = TRAIN_OUTPUT_DIR
    overwrite_output_dir: bool = True 

    label_names: List[str] = field(default_factory=lambda: ["labels"])

    #   
    # NOTE: to complete the whole training data during one epoch, 
    # there needs  steps = (n_whole_training_samples / (per_device_train_batch_size * n_GPU * gradient_accumulation_steps))
    # 1 epoch ~= almost 4533 steps (T2T training, 512 token_seq_len) 
    #
    learning_rate: float = 6e-4 # 3e-4, 6e-4 
    # linear: transformers.get_linear_schedule_with_warmup
    # cosine: transformers.get_cosine_schedule_with_warmup
    # cosine_with_restarts: transformers.get_cosine_with_hard_restarts_schedule_with_warmup
    # polynomial: transformers.get_polynomial_decay_schedule_with_warmup
    # constant: transformers.get_constant_schedule
    # constant_with_warmup: transformers.get_constant_schedule_with_warmup
    # inverse_sqrt: transformers.get_inverse_sqrt_schedule
    # https://github.com/huggingface/transformers/blob/main/src/transformers/trainer_utils.py#L402 
    # lr_scheduler_type: str = "constant_with_warmup"
    # lr_scheduler_type: str = "linear"
    lr_scheduler_type: str = "cosine"
    cosine_with_restarts_num_cycles: int = 10

    resume_from_checkpoint: bool = False 
    # pretrained base model 
    pretrain_checkpoint: str = PRETRAINED_MODEL_DIR

    warmup_steps: int = 20 
    max_steps:int = 100  
    # num_train_epochs = 2  # https://discuss.huggingface.co/t/trainer-only-doing-3-epochs-no-matter-the-trainingarguments/19347/5

    dataloader_num_workers: int = 8  # the number of processes per GPU to use for data loading
    # dataloader_pin_memory: bool = True
    # dataloader_persistent_workers: bool = True

    per_device_train_batch_size: int = BATCH_SIZE
    per_device_eval_batch_size: int = BATCH_SIZE

    gradient_accumulation_steps: int = 10
    eval_accumulation_steps: int = 10

    # NOTE: config for evaluation
    evaluation_strategy: str = "steps"
    # evaluation_strategy: str = "no"  # no evaluation during training
    do_eval: bool = True

    #
    # if evaluation_strategy="steps". eval_steps will default to the same 
    # value as logging_steps if not set.
    # eval_steps must be an integer if bigger than 1
    eval_steps: int = 10
    
    # NOTE: logging config 
    # TensorBorad log dir
    logging_dir: str = TRAIN_LOG_DIR
    logging_steps: int = 10 #
    logging_strategy: str = "steps"
    report_to: str = "tensorboard" 

    save_steps: int = 20 
    save_strategy: str = "steps"
    save_total_limit: int = 3

    weight_decay: float = 0.1          # 0.1   
    adam_beta1:float = 0.9              # default for AdamW
    adam_beta2:float = 0.999            # default: 0.999
    adam_epsilon:float = 1e-8

    do_train: bool = True

    max_grad_norm:float = 1.0  # defult value

    # sharded_ddp: bool = True   # speed up training under multi-GPU
    ddp_backend: str = "nccl" # v 4.47.1
    ddp_timeout: int = 60 * 60 * 2 # 1-hour

    # find_unused_parameters in DistributedDataParallel
    # If set to True, it will detect the unused parameters and save memory
    # but it will slow down the training speed
    # see: https://github.com/pytorch/pytorch/issues/43259
    # NOTE: I noticed that if ddp_find_unused_parameters is set to False,
    # GPU calculation will be stuck after a while.
    # set to True if your model has flow control causing later iterations to have unused parameters.
    ddp_find_unused_parameters: bool = True

    seed: int = 42            # 1337, 3407
    data_seed: int =42        # 1337, 3407

    #
    # # If input does not contained labels, then we need to use this
    # include_inputs_for_metrics: bool = True

    #
    disable_tqdm: bool = True

    # # tf32: bool = True
    # fp16: bool = True         # fp16 may cause nan gradient norm
    # fp16_full_eval: bool = True

    # https://huggingface.co/allenai/longformer-large-4096/discussions/2
    bf16: bool = True # bf16 is compatible with fp32. If fp16 cuase nan gradient norm, then use bf16 
    bf16_full_eval: bool = True

    # ==============================
    # model settings
    model_type: str = model_type
    model_input_max_len: int = input_max_len
    model_training_data_root_dir: str = data_root_dir
    
    # # ==============================
    # # model hyperparameters
    # num_labels:dict = field(default_factory=dict)

    # model_classification_loss_type = 'focal_loss' # or 'bce_loss'
    # model_fl_gamma = 2.0
    # model_fl_reduction = 'mean'

    # model_class_weights :dict = field(default_factory=dict) # model_class_weights is alpha for focal loss, or class weight for ce loss

    # # for LoRA
    # model_lora_r = 8
    # model_lora_alpha = 32
    # model_lora_dropout=0.1

    # # for InfoNCE contrastive learning
    # auxiliary_contrastive_flip_prob = 0.15
    # auxiliary_contrastive_corruption_type = 'random_flip'

    # # contrastive loss weight, see GenoMixContrastiveTrainer.compute_loss()
    # auxiliary_lambda_contrastive:float = 0.1
    # auxiliary_contrastive_temperature: float = 0.5

    downstreaming_task_cfg: dict = field(default_factory=dict)
    lora_cfg: dict = field(default_factory=dict)
    loss_cfg: dict = field(default_factory=dict)

    # ==============================

    # By default, the Trainer will remove any columns from your dataset 
    # that are not accepted as arguments by the model's forward method. 
    # This is controlled by the remove_unused_columns argument in TrainingArguments, which is True by default.
    remove_unused_columns:bool = False

    # for debug
    max_train_samples: Optional[int] = field(
        default=10000,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    
    max_eval_samples: Optional[int] = field(
        default=600,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )

    def __post_init__(self):
        if self.lr_scheduler_type == "cosine_with_restarts":
            self.lr_scheduler_kwargs['num_cycles'] = self.cosine_with_restarts_num_cycles

        self.downstreaming_task_cfg = DOWNSTREAMING_TASK_CFG
        self.lora_cfg = LORA_CFG
        self.loss_cfg = LOSS_CFG

        super().__post_init__()






