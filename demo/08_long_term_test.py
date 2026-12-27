#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		08_long_term_test.py
@Time    :   	2024/12/28 09:38:11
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

@Desc    :   	 None

"""

import sys
import os
import logging
import glob
import time

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

TRITON_CACHE_DIR = "/tmp/.triton/cache"
os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR


import torch

sys.path.append('..')
from genomix.utils.common import cal_memory_usage
from genomix.models.genomix_sampling import (
    GenomixLongTermInitEnocder, DownSamplingProjection, GenomixLongTermLastDecoder)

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

logger = logging.getLogger(__name__)

if __name__ == "__main__":

    if not os.path.exists(TRITON_CACHE_DIR):
        os.makedirs(TRITON_CACHE_DIR, mode=0o777, exist_ok=True)

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO
    )

    b = 1               # batch size  
    l = 1000        # sequence length
    d = 256             # hidden size (d_model)

    toy_data = torch.randn(b, l, d).to("cuda")

    down_sample = DownSamplingProjection(
        d,                                      # input hidden size of the model, e.g., d_model of the model
        lt_conv_sampling_rate = 64,             # kernel_size of the conv1d
        lt_conv_ds_kernel_size=65,  # kernel size of the downsampling conv1d 
        lt_conv_groups = d,                # kernel_size of the conv1d                               # groups of the conv1d, 1 or hidden_size
    ).to("cuda")
    out = down_sample(toy_data)

    logger.info(f"toy_data: {toy_data.shape}")
    logger.info(f"down sample: {out.shape}")


    repeated = torch.repeat_interleave(out, repeats=64, dim=-2)

    remainder_length = torch.fmod(torch.tensor(l), torch.tensor(64)).item()

    logger.info(f"repeated: {repeated.shape}")
    logger.info(f"remainder_length: {remainder_length}")

    long_term_cfg = GenoMixLongTermConfig(
        # enable_long_term= True if model_max_length > 2014 * 10 else False,
        # lt_conv_sampling_rate=model_max_length // (1024 * 10),
        enable_long_term= True,
        lt_conv_sampling_rate=64,   # conv1d kernel size 
        lt_init_encoder_d_intermediate=0,
        lt_conv_groups= d,
        lt_conv_ds_kernel_size = 65,
    )

    genomix_config = GenoMixConfig(
        
        long_term_cfg=long_term_cfg.to_dict(),
    )

    logger.info(f"input_length: {out.size(-2)}")

    long_decoder = GenomixLongTermLastDecoder(genomix_config).to("cuda")
    rep_out = long_decoder._repeat_molecules(
        64,
        out, 
        l,
    )

    logger.info(f"rep_out sample: {rep_out.shape}")

    de_out = long_decoder(toy_data,out)
    logger.info(f"de_out: {de_out.shape}")


    free, total = torch.cuda.mem_get_info(toy_data.device)
    mem_used_mb = (total - free) / 1024 ** 2
    logger.info(f"Memory usage: {mem_used_mb:.2f} MB")

    

    # m = torch.nn.Conv1d(1, 1, 3, stride=3,padding=(3-1)).to("cuda")
    # input = torch.randn(1, 10, 1).to("cuda")
    # input = input.transpose(1, 2)
    # # output: torch.Size([20, 33, 24])
    # output = m(input)
    # output = output.transpose(1, 2)

    # logger.info(f"output: {output.shape}")
