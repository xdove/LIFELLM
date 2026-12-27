#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		09_generation_test.py
@Time    :   	2025/01/08 11:10:09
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

import sys

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

from transformers import Mamba2ForCausalLM, Mamba2Config

sys.path.append('..')

from genomix.models.genomix_modeling import GenoMixModel, GenoMixForCausalLM
from genomix.models.genomix_config import GenoMixConfig

from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization

model_name_or_path = '/home/share/huadjyin/home/baiyong01/projects/genomix/model_output/checkpoint-2000'

config = GenoMixConfig.from_pretrained(model_name_or_path, local_files_only=True)

model = GenoMixForCausalLM.from_pretrained(model_name_or_path, local_files_only=True)
model = model.to('cuda')

tokenization_config = GenoMixTokenizationConfig()
# tokenization_config.tokenizer_type = 'BPE_SLOW'
# tokenization_config.tokenizer_pretrained_model_path = "/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/tokens/20000_200/T2T/BPE/5008"

tokenization_config.model_max_length = 64
tokenization = GenoMixTokenization(tokenization_config)
tokenizer = tokenization.tokenizer

seq = 'CACCCTAAACCCTAACCCCTAACCCTAACCCT'

re = tokenizer(
    [seq], 
    max_length=64,
    truncation=True,
    # return_special_tokens_mask=False if self.streaming else True, # for performance improvement
    return_tensors='pt',
).to('cuda')
# model.prepare_inputs_for_generation()
# # AACCCTAACCCTAACCCTAACCCCTAAACCCT
# https://github.com/huggingface/blog/blob/main/how-to-generate.md
gerenate_ids = model.generate(**re, max_length=64, do_sample=True, top_k=4, top_p=0.95, temperature=2.0)
print(tokenizer.decode(gerenate_ids[0], skip_special_tokens=True))