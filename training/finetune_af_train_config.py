#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		finetune_af_train_config.py
@Time    :   	2025/07/29 16:37:15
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

@Desc    :   	 None

"""


import os
import sys
from dataclasses import dataclass, field
from typing import Optional
from transformers import TrainingArguments  # 4.47.1

# for AF prediction, we usee 1024 length model
input_max_len = 1024   # [1024, 8*1024, 128*1024, 512*1024, 1024*1024]

pretrained_model_type = "causal_lm" # "masked_lm" or "causal_lm"
pretrained_model_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/clm/integrated/1X1024/genomix-inter-causal_lm-8192-sr2-ks2/checkpoint-10000"





