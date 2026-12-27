#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		genomix_block.py
@Time    :   	2024/11/30 03:22:21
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

@Desc    :   	 Mamaba2 block

Adapted from:
- `create_block()` function in
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/models/mixer_seq_simple.py

- `Block` class in
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/block.py

"""

import logging
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange

from mamba_ssm.modules.mha import MHA

from .genomix_m2ext import GenoMixMamba2Extension
from .genomix_pooling import GatedMLP
from .genomix_moe import GenoMixSparseMoeBlock

logger = logging.getLogger(__name__)

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn
except ImportError:
    logger.warning(
        "Cannot import RMSNorm from mamba_ssm.ops.triton.layer_norm. "
        "Please make sure you have installed the Triton package."
    )
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


class GenoMixMamba2Block(nn.Module):
    """

    NOTE: Mamba2 module uses roughly 3 * expand * d_model^2 parameters if attention is disabled.
    https://github.com/state-spaces/mamba/issues/360


    reference:
    https://github.com/alxndrTL/mamba.py/blob/main/mambapy/mamba.py

    This is the structure of the torch modules for Mamba 1:
    - A Mamba model is composed of several layers, which are ResidualBlock.
    - A ResidualBlock is composed of a MambaBlock, a normalization, and a residual connection : ResidualBlock(x) = mamba(norm(x)) + x
    - This leaves us with the MambaBlock : its input x is (B, L, D) and its outputs y is also (B, L, D) (B=batch size, L=seq len, D=model dim).
    
    First, we expand x into (B, L, 2*ED) (where E is usually 2) and split it into x and z, each (B, L, ED).
        ED can be viewed as d_inner in Mamba1 config
    
    Then, we apply the short 1d conv to x, followed by an activation function (silu), then the SSM.
    We then multiply it by silu(z).
    See Figure 3 of the paper (page 8) for a visual representation of a MambaBlock.

    Input shape into the selective_scan after splitting:
    https://github.com/alxndrTL/mamba.py/blob/main/mambapy/mamba.py#L297
    # x : (B, L, ED)
    # Δ : (B, L, ED)
    # A : (ED, N)
    # B : (B, L, N)
    # C : (B, L, N)
    # D : (ED)
    # y : (B, L, ED)

    """

    def __init__(
        self, 
        d_model: int,
        layer_idx=0, 
        downsampling_layer=False,
        rms_norm=True,
        norm_epsilon=1e-5,
        residual_in_fp32=True, 
        fused_add_norm=True,
        ssm_cfg={},
        attn_enable=False,
        attn_cfg={},
        # mlp_attn_only=True,
        ffn_enable=True,
        moe_enable=False,
        moe_cfg={},
        d_intermediate=0,           # whether MLP is used
        bidirectional_cfg={},
        device=None,
        dtype=None,
    ):
        """GenoMix mixer block

        any combination of Mamaba2 or Attention and MLP. 

        Parameters
        ----------
        d_model : int
            input embedding dimension,

        layer_idx : int
            layer index

        downsampling_layer : bool, optional
            indicating whether using downsampling layer, by default False

        rms_norm : bool, optional
            indicating whether using RMSNorm, by default True

        norm_epsilon : float, optional
            epsilon for LayerNorm or RMSNorm, by default 1e-5

        residual_in_fp32 : bool, optional
            indicating whether keep residual in torch.flost32 type, by default True

        fused_add_norm : bool, optional
            indicating whether using `layer_norm_fn` function for performance improvement, by default True

        ssm_cfg: dict, optional
            Mamba2 parameters, by default {}
            if ssm_cfg = {}, then use default parameters for Mamba2
            see: mamba_ssm.modules.mamba2.Mamba2

        attn_enable : bool
            indicating whether using attention layer, by default False

        attn_cfg : dict, optional
            MHA parameters, by default {}
            if attn_cfg = {}, then use default parameters for MHA
            see: mamba_ssm.modules.mha.MHA
        
        mlp_attn_only : bool, optional
            indicating whether using GatedMLP(feedforward) layer only when using attention layer, by default True
        
        moe_enable : bool, optional
            indicating whether using MoE layer, by default False

        moe_cfg : dict, optional
            MoE parameters, by default {}
            if moe_cfg = {}, then use default parameters for MoE
        
        d_intermediate : int, optional
            indicating whether using GatedMLP(feedforward) layer, by default 0
            - 0: no GatedMLP layer

        device : _type_, optional
            device , by default None
        dtype : _type_, optional
            Tensor dtype, by default None
        """
        
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm

        # get the ssm_cfg
        ssm_cfg = ssm_cfg if ssm_cfg is not None else {}
        attn_cfg = attn_cfg if attn_cfg is not None else {}
        bidirectional_cfg = bidirectional_cfg if bidirectional_cfg is not None else {}
        
        bidirectional = bidirectional_cfg.get("bidirectional", False)
        bidirectional_strategy = bidirectional_cfg.get("bidirectional_strategy", "add")
        bidirectional_weight_tie = bidirectional_cfg.get("bidirectional_weight_tie", True)
        
        # deinfe mixer layer
        self.attn_enable = attn_enable
        self.mixer = GenoMixMamba2Extension(                # Mamba2 layer
            d_model,                        
            layer_idx=layer_idx, 
            bidirectional=bidirectional,
            bidirectional_strategy=bidirectional_strategy,
            bidirectional_weight_tie=bidirectional_weight_tie,
            downsampling_layer=downsampling_layer,
            ssm_cfg=ssm_cfg, 
            **factory_kwargs
        ) if not attn_enable else MHA(       # attention layer
            d_model,
            layer_idx=layer_idx,
            **attn_cfg, 
            **factory_kwargs
        )
        
        # define norm layer
        self.norm  = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model,
            eps=norm_epsilon, 
            **factory_kwargs
        )

        self.moe_enable = moe_enable

        # define mlp layer
        if d_intermediate == 0:
            # mlp_layer = nn.Identity
            self.mlp = None
        else:
            if ffn_enable or moe_enable: # each attn layer must be followed by a ffn layer
                self.norm2 = (nn.LayerNorm if not rms_norm else RMSNorm)(
                    d_model,
                    eps=norm_epsilon, 
                    **factory_kwargs
                )
                self.mlp = GatedMLP(
                    d_model,
                    hidden_features=d_intermediate, 
                    out_features=d_model, 
                    **factory_kwargs
                ) if not moe_enable else GenoMixSparseMoeBlock(
                    d_model,
                    **moe_cfg,
                    **factory_kwargs
                )
            else:
                self.mlp = None
            # if mlp_attn_only:
            #     if not isinstance(self.mixer, MHA):
            #         self.mlp = None
            #     else:
            #         self.norm2 = (nn.LayerNorm if not rms_norm else RMSNorm)(
            #             d_model,
            #             eps=norm_epsilon, 
            #             **factory_kwargs
            #         )
            #         self.mlp = GatedMLP(
            #             d_model,
            #             hidden_features=d_intermediate, 
            #             out_features=d_model, 
            #             **factory_kwargs
            #         ) if not moe_enable else GenoMixSparseMoeBlock(
            #             d_model,
            #             **moe_cfg,
            #             **factory_kwargs
            #         )
            # else:
            #     self.norm2 = (nn.LayerNorm if not rms_norm else RMSNorm)(
            #         d_model,
            #         eps=norm_epsilon, 
            #         **factory_kwargs
            #     )
            #     self.mlp = GatedMLP(
            #         d_model,
            #         hidden_features=d_intermediate, 
            #         out_features=d_model, 
            #         **factory_kwargs
            #     ) if not moe_enable else GenoMixSparseMoeBlock(
            #         d_model,
            #         **moe_cfg,
            #         **factory_kwargs
            #     )
        
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"
    
    def forward(
        self,
        hidden_states: Tensor, 
        residual: Optional[Tensor] = None, 
        inference_params=None, 
        attention_mask: Optional[torch.Tensor] = None,
        **mixer_kwargs
    ):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            hidden_states, residual = layer_norm_fn(
                hidden_states,
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True, # prenorm=True means that the residual is added before the normalization
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
                is_rms_norm=isinstance(self.norm, RMSNorm)
            )
        hidden_states = self.mixer(
            hidden_states, 
            inference_params=inference_params,
            attention_mask=attention_mask, 
            **mixer_kwargs
        ) if not self.attn_enable else self.mixer(
            hidden_states, 
            inference_params=inference_params, 
            **mixer_kwargs
        )   

        if self.mlp is not None: # GatedMLP or MoE, where GatedMLP is followed by MHA
            if not self.fused_add_norm:
                residual = hidden_states + residual
                hidden_states = self.norm2(residual.to(dtype=self.norm2.weight.dtype))
                if self.residual_in_fp32:
                    residual = residual.to(torch.float32)
            else:
                hidden_states, residual = layer_norm_fn(
                    hidden_states,
                    self.norm2.weight,
                    self.norm2.bias,
                    residual=residual,
                    prenorm=True,
                    residual_in_fp32=self.residual_in_fp32,
                    eps=self.norm2.eps,
                    is_rms_norm=isinstance(self.norm2, RMSNorm)
                )

            if self.moe_enable:
                hidden_states, router_logits = self.mlp(hidden_states)
                return hidden_states, residual, router_logits
            else: # GatedMLP
                hidden_states = self.mlp(hidden_states)  
                return hidden_states, residual, None 
        else:
            return hidden_states, residual, None

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
    
# def create_mamba2block(
#     config: GenoMixMamba2Config,
#     layer_idx,
#     device=None,
#     dtype=None,
# ):
#     """create Mamba2 block with attention layer

#     Parameters
#     ----------
#     config : GenoMixMamba2Config
#         config object
#     layer_idx : int
#         index of the layer
#     device : optional
#         by default None
#     dtype : _type_, optional
#         by default None

#     Returns
#     -------
#     Block
#         Mamba2 block
#     """
#     factory_kwargs = {"device": device, "dtype": dtype}
#     super().__init__()

#     # get attention layer index
#     attn_layer_idx = config.attn_layer_idx
#     if attn_layer_idx is None:
#         attn_layer_idx = []
#     # get the ssm_cfg
#     ssm_cfg = config.ssm_cfg if config.ssm_cfg is not None else {}
    
#     # define mix layer
#     if layer_idx not in attn_layer_idx:
#         # Mamba2 layer
#         mix_layer = partial(
#             Mamba2,
#             layer_idx=layer_idx, 
#             **ssm_cfg, 
#             **factory_kwargs
#         )
#     else:
#         attn_cfg = config.attn_cfg if config.attn_cfg is not None else {}
#         # attention layer
#         mix_layer = partial(
#             MHA,
#             layer_idx=layer_idx, 
#             **attn_cfg, 
#             **factory_kwargs
#         )
    
#     # define norm layer
#     norm_layer = partial(
#         nn.LayerNorm if not config.rms_norm else RMSNorm, 
#         eps=config.norm_epsilon, 
#         **factory_kwargs
#     )

#     # define MLP layer
#     if config.d_intermediate == 0:
#         mlp_layer = nn.Identity
#     else:
#         mlp_layer = partial(
#             GatedMLP, 
#             hidden_features=config.d_intermediate, 
#             out_features=config.d_model, 
#             **factory_kwargs
#         )

#     block = Block(
#         config.d_model,
#         mix_layer,
#         mlp_layer,
#         norm_cls=norm_layer,
#         fused_add_norm=config.fused_add_norm,
#         residual_in_fp32=config.residual_in_fp32,
#     )
#     block.layer_idx = layer_idx

#     return block