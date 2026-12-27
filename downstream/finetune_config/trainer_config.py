#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		trainer_config.py
@Time    :   	2024/12/11 11:58:46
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

@Desc    :   	 transformer trainer config

"""
import os
import sys
from dataclasses import dataclass, field
from typing import Optional
from transformers import TrainingArguments

input_max_len = 1*1024   # [1024, 8*1024, 128*1024, 512*1024, 1024*1024]
# training data root dir
#data_root_dir = os.path.join(os.path.expanduser('~'), "repo/genomix") # "/home/share/huadjyin/home/baiyong01/repo/genomix"
data_root_dir = os.path.join("/home/share/huadjyin/home/baiyong01", "repo/genomix")
# training data name
data_name = "inter" # 1000g, multi_species, combine_T2T
model_type = "masked_lm" # "masked_lm" or "causal_lm"

embedding_dim = 256   # 128 or 256
moe_num_experts = 8
moe_num_experts_per_tok = 4
router_aux_loss_coef=0.01

use_deepspeed = False
# NOTE: Now we only train causal_lm model with LT sampling
ENABLE_LT_SAMPLING = True if model_type == "causal_lm" else True
BATCH_SIZE = {
    "causal_lm": { # input_seq_len: batch_size
        1024: 80,
        8*1024: 8,
        128*1024: 1, #1
        512*1024: 1,  #1      
        1024*1024: 1
    },
    "masked_lm": { # input_seq_len: batch_size 
        1024: 48, #48
        8*1024: 8,      # not tested yet
        128*1024: 1,    # not tested yet
        512*1024: 1,    # not tested yet        
        1024*1024: 1    # not tested yet
    }
}

N_LAYERS = { 
    1024: (12, 35, 12),         # parameters: 
    8*1024: (12, 35, 12),       # parameters: 87,271,360
    128*1024: (8, 45, 8),       # n_param: 86,234,560
    512*1024: (1, 55, 1), 
    1024*1024: (1, 55, 1)       # parameters: 
}

# Real lenth into backbone is input_max_len//LT_SAMPLING_RATE
LT_SAMPLING_RATE= { # input_seq_len: sampling_rate
    1024: 2,
    8*1024: 2,

    32*1024: 32,     # not test
    64*1024: 32,    # not test
    128*1024: 32, 

    512*1024: 128,        
    1024*1024: 128        
}

# NOTE: MUST >= LT_SAMPLING_RATE[input_max_len]
LT_CONV_KERNEL_SIZE= { # input_seq_len: sampling_rate
    1024: 2,
    8*1024: 2,
    128*1024: 32, 
    512*1024: 128,        
    1024*1024: 128,         
}
'''
N_LAYERS = { # input_seq_len: n_layers
    1024: 72,
    8*1024: 72,
    128*1024: 72,
    512*1024: 72,        
    1024*1024: 56    # very slow
}

# Real lenth into backbone is input_max_len//LT_SAMPLING_RATE
# NOTE: This is only used for CausalLM, NOT for MaskedLM
LT_SAMPLING_RATE= { # input_seq_len: sampling_rate
    1024: 2,
    8*1024: 2,
    128*1024: 64,
    512*1024: 64,        
    1024*1024: 128        
}
LT_CONV_KERNEL_SIZE= { # input_seq_len: sampling_rate
    1024: 3,
    8*1024: 3,
    128*1024: 65, 
    512*1024: 65,        
    1024*1024: 129        
}
'''
finetune_name = 'ft_crf_1028' #'Variant_CLNSIG /Variant_NER / Variant_AF /Variant_combine'
#PRETRAIN_OUTPUT_DIR = os.path.join(os.path.expanduser('~'), f"project/genomix/model_output/{data_name}/genomix-{model_type}-{input_max_len}-sr{LT_SAMPLING_RATE[input_max_len]}-ks{LT_CONV_KERNEL_SIZE[input_max_len]}")
PRETRAIN_OUTPUT_DIR = os.path.join("/home/share/huadjyin/home/xiaodefu", f"project/genomix/downstream/finetune_output/{finetune_name}/genomix-{model_type}-{input_max_len}")
#PRETRAIN_MODEL_DIR = os.path.join("/home/sdhare/huadjyin/home/xiaodefu", f"project/genomix/model_output/{data_name}/genomix-{model_type}-{input_max_len}-sr{LT_SAMPLING_RATE[input_max_len]}-ks{LT_CONV_KERNEL_SIZE[input_max_len]}")
PRETRAIN_MODEL_DIR = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample"  

PRETRAIN_LOG_DIR = os.path.join(PRETRAIN_OUTPUT_DIR, "log")
if not os.path.exists(PRETRAIN_OUTPUT_DIR):
    os.makedirs(PRETRAIN_OUTPUT_DIR, exist_ok=True)
if not os.path.exists(PRETRAIN_LOG_DIR):
    os.makedirs(PRETRAIN_LOG_DIR, exist_ok=True)

##DEEPSPEED_CONFIG = os.path.join(os.path.expanduser('~'), "project/genomix/training/deepspeed/dspeed_config.json")
DEEPSPEED_CONFIG = os.path.join("/home/share/huadjyin/home/xiaodefu", "project/genomix/training/deepspeed/dspeed_config.json")

@dataclass
class GenoMixTrainingConfig(TrainingArguments):
    deepspeed = DEEPSPEED_CONFIG if use_deepspeed else None 
    
    prediction_loss_only=False
    finetune_name = finetune_name
    output_dir: str = PRETRAIN_OUTPUT_DIR
    remove_unused_columns=False
    overwrite_output_dir: bool = True 
    pretrain_model_path: str = PRETRAIN_MODEL_DIR
    safe_serialization=False
    #   
    # NOTE: to complete the whole training data during one epoch, 
    # there needs  steps = (n_whole_training_samples / (per_device_train_batch_size * n_GPU * gradient_accumulation_steps))
    # 1 epoch ~= almost 4533 steps (T2T training, 512 token_seq_len) 
    #
    learning_rate: float = 6e-4 #1e-3 # 3e-4, 6e-4 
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

    warmup_steps: int = 1000 
    max_steps:int = 100000
    # num_train_epochs = 2  # https://discuss.huggingface.co/t/trainer-only-doing-3-epochs-no-matter-the-trainingarguments/19347/5

    dataloader_num_workers: int = 8  # the number of processes per GPU to use for data loading
    #dataloader_pin_memory: bool = Truedjob
    #dataloader_persistent_workers: bool = True
    model_type: str = model_type
    per_device_train_batch_size: int = BATCH_SIZE[model_type][input_max_len]
    per_device_eval_batch_size: int = BATCH_SIZE[model_type][input_max_len]  #

    gradient_accumulation_steps: int = 10
    eval_accumulation_steps: int = 50

    # NOTE: config for evaluation
    evaluation_strategy: str = "steps"  #"steps""epoch"
    #evaluation_strategy: str = "no"  # no evaluation during training
    do_eval: bool = True

    #
    # if evaluation_strategy="steps". eval_steps will default to the same 
    # value as logging_steps if not set.
    # eval_steps must be an integer if bigger than 1
    eval_steps: int = 100
    
    # NOTE: logging config 
    # TensorBorad log dir
    logging_dir: str = PRETRAIN_LOG_DIR
    logging_steps: int = 20 #
    #logging_strategy: str = "steps"
    #report_to: str = "tensorboard" 

    save_steps: int = 500 
    save_strategy: str = "steps"
    save_total_limit: int = 3
    #metric_for_best_model = 'eval_auc' # eval_auc\eval_accuracy
    #greater_is_better=True
    #load_best_model_at_end=True
    weight_decay: float = 0.1           
    adam_beta1:float = 0.9              # default for AdamW
    adam_beta2:float = 0.999            # default: 0.999
    adam_epsilon:float = 1e-8

    do_train: bool = True

    max_grad_norm:float = 1.0  # lib defult value

    #sharded_ddp: bool = True   # speed up training under multi-GPU
    ddp_backend: str = "nccl"
    ddp_timeout: int = 60 * 60 * 2 # 1-hour

    # find_unused_parameters in DistributedDataParallel
    # If set to True, it will detect the unused parameters and save memory
    # but it will slow down the training speed
    # see: https://github.com/pytorch/pytorch/issues/43259
    # NOTE: I noticed that if ddp_find_unused_parameters is set to False,
    # GPU calculation will be stuck after a while.
    # set to True if your model has flow control causing later iterations to have unused parameters.
    ddp_find_unused_parameters: bool = True
    resume_from_checkpoint: bool = False
    model_retrain_from_checkpoint:bool = True

    seed: int = 1337            # 1337, 3407
    data_seed: int =1337        # 1337, 3407

    #
    # # If input does not contained labels, then we need to use this
    # include_inputs_for_metrics: bool = True

    #
    disable_tqdm: bool = True

    # tf32: bool = True
    #fp16: bool = True         # fp16 may cause nan gradient norm
    bf16: bool = True
    #gradient_checkpointing: bool = True
    fp16_full_eval: bool = True

    model_input_max_len: int = input_max_len
    model_training_data_name: str = data_name
    model_training_data_root_dir: str = data_root_dir
    model_n_layers: int = N_LAYERS[input_max_len]

    model_enable_lt_sampling: bool = ENABLE_LT_SAMPLING

    model_embedding_dim: int = embedding_dim
    model_moe_num_experts: int = moe_num_experts
    model_moe_num_experts_per_tok: int = moe_num_experts_per_tok
    model_router_aux_loss_coef: float = router_aux_loss_coef

    model_lt_sampling_rate: int = LT_SAMPLING_RATE[input_max_len]
    model_lt_conv_ds_kernel_size: int = LT_CONV_KERNEL_SIZE[input_max_len]

    # for debug
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    
    max_eval_samples: Optional[int] = field(
        default=10000,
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
        super().__post_init__()

