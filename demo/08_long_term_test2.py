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
import numpy as np
import copy

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

TRITON_CACHE_DIR = "/tmp/.triton/cache"
os.environ["TRITON_CACHE_DIR"] = TRITON_CACHE_DIR


import torch

sys.path.append('..')
from genomix.utils.common import cal_memory_usage
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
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

    d_model = 256 # 128, 256
    d_intermediate = d_model * 2
    
    # NOTE: this is the number of layers in the backbone
    n_layers = 56    # recommended a number that is divisible by 4                       
    ssm_headdim = d_model // 8 # or 16, 32
    assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"
    
    attn_num_heads = 8
    attn_head_dim = d_model // attn_num_heads
    attn_rotary_emb_dim = min(attn_head_dim, 64)    # 32 is the max rotary emb dim
    
    # if bidirectional is True, then causal is False
    bidirectional = False

    # MOE layer config
    moe_num_experts = 8
    moe_num_experts_per_tok = 4
    router_aux_loss_coef=0.001   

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
        enable_long_term= True,
        lt_conv_sampling_rate=64,   # conv1d kernel size 
        lt_init_encoder_d_intermediate=0,
        lt_conv_groups= d_model,
        lt_conv_ds_kernel_size = 65,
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

    # layer index config
    attn_layer_idx = []         
    ffn_layer_idx = []
    moe_layer_idx = []

    # add attn layers 
    attn_layer_idx_interval = 4                     # default 4
    ffn_idx_in_block_divisible_by = None            # default 2
    moe_idx_in_block_divisible_by = 4               # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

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
    
    for layer_idx_start, layer_idx_end in backbone_blocks_idx:
        i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
        if layer_idx_start < n_layers:
            if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
                i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
                ffn_layer_idx.extend(i_ffn_idx.tolist())
            if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
                i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
                moe_layer_idx.extend(i_moe_idx.tolist())

    # add moe layer to the last layer
    if (layer_idx_start < n_layers 
        and n_layers-1 not in moe_layer_idx
        and moe_idx_in_block_divisible_by is not None 
        and isinstance(moe_idx_in_block_divisible_by, int)):
        moe_layer_idx = moe_layer_idx + [n_layers-1]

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
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = 1024*1024,
        add_bos_token = False,
        add_eos_token = False,
        # add_bos_token = True,
        # add_eos_token = True,
    ))

    genomix_config = GenoMixConfig(
        vocab_size=tokenization.tokenizer.vocab_size,
        d_model =d_model,
        d_intermediate=d_intermediate,
        n_layers = n_layers,
        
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
    genomix_causallm_model = GenoMixForCausalLM(
        genomix_config
    ).to("cuda")

    logger.info(f"model: \n{genomix_causallm_model}")

    input_ids = torch.randint(0, 4, (1, 1000), dtype=torch.long).to("cuda")
    output = genomix_causallm_model(input_ids)
    logger.info(f"output: {output[0].shape}")
    # m = torch.nn.Conv1d(1, 1, 3, stride=3,padding=(3-1)).to("cuda")
    # input = torch.randn(1, 10, 1).to("cuda")
    # input = input.transpose(1, 2)
    # # output: torch.Size([20, 33, 24])
    # output = m(input)
    # output = output.transpose(1, 2)

    # logger.info(f"output: {output.shape}")
