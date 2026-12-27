#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		genomix_sampling.py
@Time    :   	2024/12/20 22:39:54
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

@Desc    :   	 down sampling and up sampling for input_ids data

adapted from:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/canine/modeling_canine.py#L292

"""

import logging
# import copy
# from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# from .genomix_block import GenoMixMamba2Block

logger = logging.getLogger(__name__)

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    logger.warning(
        "Cannot import RMSNorm from mamba_ssm.ops.triton.layer_norm. "
        "Please make sure you have installed the Triton package."
    )
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


class DownSamplingConvProjection(nn.Module):
    """downsample the input_ids after embedding layer
    
    (B, L, D) -> (B, L//downsampling_rate, D)

    L//downsampling_rate is the length of the input_ids after down sampling, 

    NOTE: we do not need padding, as we are not using causal conv1d but normal conv1d just for downsampling   
    
    """
    
    def __init__(
        self, 
        hidden_size: int,                           # input hidden size of the model, e.g., d_model of the model
        lt_conv_sampling_rate: int = 4,             # kernel_size of the conv1d
        lt_conv_ds_kernel_size: int = 0,  # kernel size of the downsampling conv1d 
        lt_conv_groups: int = 1,                    # groups of the conv1d, 1 or hidden_size
        lt_conv_bias: bool = True,
        lt_conv_dilation: int = 1,                  # dilation of the conv1d 
        lt_causal: bool = True,                        # whether to use causal conv1d or not         
        rms_norm: bool = False,                     # whether to use RMSNorm or not
        norm_eps: float = 1e-12,              # eps of the layer norm
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        
        if lt_conv_ds_kernel_size <= 0:
            lt_conv_ds_kernel_size = lt_conv_sampling_rate
        assert lt_conv_ds_kernel_size >= lt_conv_sampling_rate, "lt_conv_ds_kernel_size must be >= lt_conv_sampling_rate"

        effective_kernel_size = (lt_conv_ds_kernel_size - 1) * lt_conv_dilation + 1

        if lt_causal:
            self.pad_left = (lt_conv_ds_kernel_size - 1) * lt_conv_dilation
            self.pad_right = 0
        else:
            total_pad = effective_kernel_size - lt_conv_sampling_rate # here lt_conv_sampling_rate is stride
            self.pad_left = total_pad // 2
            self.pad_right = total_pad - self.pad_left

        self.conv1d = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=lt_conv_ds_kernel_size,
            stride=lt_conv_sampling_rate,
            dilation=lt_conv_dilation,
            padding=0, # manually pad in forward      
            bias=lt_conv_bias,
            groups=lt_conv_groups,
            **factory_kwargs,
        )

        self.act = nn.SiLU()
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            hidden_size, eps=norm_eps, **factory_kwargs
        )

    def forward(self, x):
        """_summary_

        Parameters
        ----------
        hidden_states : Tensor
            (B, L, D) tensor of hidden states

        Returns
        -------
        (B, L//downsample_factor, D)
        """
        x = self.norm_f(x)
        x = rearrange(x, "b l d -> b d l")
        x = F.pad(x, (self.pad_left, self.pad_right))
        x = self.conv1d(x)
        x = rearrange(x, "b d l -> b l d")
        x = self.act(x)
        return x

#
# Adapt from
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/canine/modeling_canine.py#L338
#
class UpSamplingConvProjection(nn.Module):
    """
    Project representations from hidden_size*2 back to hidden_size across a window of w = config.upsampling_kernel_size
    characters.

    (batch, init_seq_len, hidden_size + hidden_size) -> (batch_size, init_seq_len, hidden_size)

    """

    def __init__(
        self, 
        hidden_size: int,
        lt_conv_sampling_rate: int = 4,             # kernel_size of the conv1d
        lt_conv_ds_kernel_size: int = 0,  # kernel size of the downsampling conv1d 
        lt_conv_bias: bool = True,                     # bias of the conv1d
        lt_conv_dilation: int = 1,                     # dilation of the conv1d
        rms_norm: bool = False,
        norm_eps: float = 1e-12,              # eps of the layer norm
        lt_causal: bool = True,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        if lt_conv_ds_kernel_size <= 0:
            lt_conv_ds_kernel_size = lt_conv_sampling_rate
        assert lt_conv_ds_kernel_size >= lt_conv_sampling_rate, "lt_conv_ds_kernel_size must be >= lt_conv_sampling_rate"

        # lt_conv_ds_kernel_size = 3
        # causal conv1d 
        # https://discuss.pytorch.org/t/causal-convolution/3456/13
        pad_amount = (lt_conv_ds_kernel_size - 1) * lt_conv_dilation # here lt_conv_dilation is the kernel size
        
        if lt_causal:
            self.pad_left = pad_amount
            self.pad_right = 0
        else:
            self.pad_left = pad_amount // 2
            self.pad_right = pad_amount - self.pad_left

        self.conv1d = nn.Conv1d(
            in_channels=hidden_size * 2,
            out_channels=hidden_size,
            kernel_size=lt_conv_ds_kernel_size,
            stride=1,
            # groups=lt_conv_groups,
            groups=1, # lt_conv_groups,
            padding=0, # manually pad in forward
            dilation=lt_conv_dilation,
            bias=lt_conv_bias,
            **factory_kwargs,
        )

        self.sampling_rate = lt_conv_sampling_rate
            
        self.act = nn.SiLU()
        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            hidden_size * 2, eps=norm_eps, **factory_kwargs
        )

    def forward(self,downsampled_hidden_states: torch.Tensor, init_hidden_state: torch.Tensor) -> torch.Tensor:

        # 1. upsample the hidden states
        # inputs: (B, L, D)
        outs = self._repeat_molecules(
            downsampling_rate=self.sampling_rate,
            hidden_state=downsampled_hidden_states,
            input_length=init_hidden_state.size(-2),
        )
        outs = torch.cat([outs, init_hidden_state], dim=-1)
        outs = self.norm_f(outs)

        # 2. projection
        # inputs has shape [batch, mol_seq, molecule_hidden_size+char_hidden_final]
        # we transpose it to be [batch, molecule_hidden_size+char_hidden_final, mol_seq]
        outs = rearrange(outs, "b m c -> b c m")
        outs = F.pad(outs, (self.pad_left, self.pad_right))
        outs = self.conv1d(outs)
        outs = rearrange(outs, "b c m -> b m c")
        outs = self.act(outs)
        return outs
    
    # 
    # Upsample the hidden states 
    # https://arxiv.org/pdf/2103.06874
    # 
    def _repeat_molecules(
        self,
        downsampling_rate: int,
        hidden_state: torch.Tensor, 
        input_length: torch.Tensor,
    ) -> torch.Tensor:
        """Repeats molecules to make them the same length as the char sequence."""

        rate = downsampling_rate
        # `repeated`: [batch_size, input_ids_len, molecule_hidden_size]
        repeated = torch.repeat_interleave(hidden_state, repeats=rate, dim=-2)

        if input_length % rate == 0:
            return repeated
        if repeated.size(-2) >= input_length:
            return repeated[:, :input_length, :]
        else:
            # So far, we've repeated the elements sufficient for any `input_ids_length`
            # that's a multiple of `sampling_rate`. Now we account for the last
            # n elements (n < `downsampling_rate`), i.e. the remainder of floor
            # division. We do this by repeating the last hidden_state a few extra times.
            last_hidden_state = hidden_state[:, -1:, :]
            remainder_length = torch.fmod(torch.tensor(input_length), torch.tensor(rate)).item()
            remainder_repeated = torch.repeat_interleave(
                last_hidden_state,
                repeats=remainder_length,
                dim=-2,
            )

            # `repeated`: [batch_size, input_ids_length, hidden_size]
            return torch.cat([repeated, remainder_repeated], dim=-2)


# # init encoder for the input_ids embedding 
# class GenomixLongTermEnocder(nn.Module):
#     def __init__(
#         self,
#         config,                     # genomix config
#         layer_ids: Union[int, List[int]] = 0,
#         d_intermediate: int = 0,    # intermediate size of the mlp, this allows to use a different intermediate size for the mlp
#         device=None,
#         dtype=None,
#     ):
#         factory_kwargs = {"device": device, "dtype": dtype}
#         super().__init__()

#         if isinstance(layer_ids, int):
#             layer_ids = [layer_ids]
        
#         self.lt_enoders = nn.ModuleList(
#             [
#                 GenoMixMamba2Block(
#                     config.d_model,
#                     layer_idx=layer_id,
#                     rms_norm=config.rms_norm,
#                     norm_epsilon=config.norm_epsilon,
#                     residual_in_fp32=config.residual_in_fp32, 
#                     fused_add_norm=config.fused_add_norm,
#                     ssm_cfg = config.ssm_cfg if config.ssm_cfg is not None else {},
#                     attn_enable = False,
#                     attn_cfg={},
#                     # mlp_attn_only = False,
#                     ffn_enable=True,           
#                     moe_enable=False,           # do not need moe
#                     moe_cfg={},
#                     bidirectional_cfg = config.bidirectional_cfg if config.bidirectional_cfg is not None else {},
#                     d_intermediate=d_intermediate,         
#                     **factory_kwargs,
#                 )
#                 for layer_id in layer_ids
#             ]
#         )
    
#     def forward(
#         self,
#         hidden_states,
#         residual: Optional[torch.Tensor] = None, 
#         inference_params=None, 
#         attention_mask: Optional[torch.Tensor] = None,
#         output_hidden_states:Optional[bool]=None,
#         output_router_logits:Optional[bool]=None,
#         **mixer_kwargs
#     ):
#         all_hidden_states = () if output_hidden_states else None
#         all_router_logits = () if output_router_logits else None

#         for layer in self.lt_enoders:
#             hidden_states, residual, router_logits = layer(
#                 hidden_states, 
#                 residual, 
#                 inference_params=inference_params,
#                 attention_mask=attention_mask,  
#                 **mixer_kwargs,
#             )
#             if output_hidden_states:
#                 if hidden_states is not None:
#                     all_hidden_states += (hidden_states, )
#             if output_router_logits:
#                 if router_logits is not None:
#                     all_router_logits += (router_logits, )
#         return hidden_states, residual, all_router_logits, all_router_logits
    
#     def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
#         return self.shallow_encoder.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

    
