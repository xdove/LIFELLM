#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		genomix_modeling.py
@Time    :   	2024/11/27 10:17:30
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

@Desc    :      

Vallina Mamba2 + Attention(optional) + MLP(optional)

Adapated from: 
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py

"""

import os
import math
import logging
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PreTrainedModel
from transformers.generation.utils import GenerationMixin

from peft import get_peft_model, PeftModel, PeftConfig, LoraConfig

from .genomix_config import GenoMixConfig
from .genomix_block import GenoMixMamba2Block
from .genomix_pooling import GatedMLP, HiddenStatesPooling, GenoMixMLPHead

from .genomix_output import (
    GenoMixBackBoneOutput, 
    GenoMixCausalLMOutput, 
    GenoMixMaskedLMOutput,
    GenoMixTokenClassificationOutput, 
    GenoMixSequenceClassificationOutput,
    GenoMixMultipleChoiceOutput,
)
from .genomix_embedding import GenoMixTabularEmbedding
from .genomix_sampling import DownSamplingConvProjection, UpSamplingConvProjection

logger = logging.getLogger(__name__)

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    logger.warning(
        "Cannot import RMSNorm from mamba_ssm.ops.triton.layer_norm. "
        "Please make sure you have installed the Triton package."
    )
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

##
# NOTE: Triton with catch FileNotFoundError: 
# [rank3]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/site-packages/triton/runtime/cache.py", line 109, in put
# [rank3]:     os.replace(temp_path, filepath)
# [rank3]: FileNotFoundError: [Errno 2] No such file or directory: '/home/share/huadjyin/home/baiyong01/.triton/cache/8c4cc4f09876dc2a96c889dd587edceb/_state_passing_bwd_kernel.llir.tmp.pid_1010641_731384' -> '/home/share/huadjyin/home/baiyong01/.triton/cache/8c4cc4f09876dc2a96c889dd587edceb/_state_passing_bwd_kernel.llir'
#
#  resolved  by: 
# https://github.com/triton-lang/triton/issues/2688
# https://github.com/triton-lang/triton/issues/4002
# https://discuss.pytorch.org/t/torch-compile-when-home-is-a-read-only-filesystem/198961/12
# 
##
# This is similar to the following issue:
# Problem: when using huggingface datasets.map(), it raise: OSError: [Errno 16] Device or resource busy: '.__dpc000000007f6b48cc00007b76'.
#   Google said it would be related to linux file system. And when running lsof +D ~/tmp, we found there has process id that is also using the 
#   same file.
# Solution:
#   using the sytem tmp folder instead of the user tmp folder. ie. using /tmp instead of ~/tmp
# 
# Therefore, to resolve the Triton catch folder issue, we have to set the Triton cache folder to system-level folder.
#
### SOLUTION: 
# export TMPDIR='/tmp'
# export TRITON_CACHE_DIR='/tmp/.triton/cache'

# Copied from transformers.models.mixtral.modeling_mixtral.load_balancing_loss_func with gate->router
# reference: transformers.models.jamba.modeling_jamba.load_balancing_loss_func 
def load_balancing_loss_func(
    router_logits: Union[torch.Tensor, Tuple[torch.Tensor], None],
    num_experts: Optional[int] = None,
    top_k=2,
    attention_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, int]:
    r"""
    Computes auxiliary load balancing loss as in Switch Transformer - implemented in Pytorch.

    See Switch Transformer (https://arxiv.org/abs/2101.03961) for more details. This function implements the loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        router_logits:
            Logits from the `router`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`torch.Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if router_logits is None or not isinstance(router_logits, tuple):
        return 0

    if isinstance(router_logits, tuple):
        compute_device = router_logits[0].device
        concatenated_router_logits = torch.cat(
            [layer_router.to(compute_device) for layer_router in router_logits], dim=0
        )

    routing_weights = torch.nn.functional.softmax(concatenated_router_logits, dim=-1)

    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)

    expert_mask = torch.nn.functional.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_router_logits.shape[0] // (batch_size * sequence_length)

        # Compute the mask that masks all padding tokens as 0 with the same shape of expert_mask
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )

        # Compute the percentage of tokens routed to each experts
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )

        # Compute the mask that masks all padding tokens as 0 with the same shape of tokens_per_expert
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )

        # Compute the average probability of routing to these experts
        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


class GenoMixPreTrainedModel(PreTrainedModel):
    """An abstract class to handle weights initialization 
    and a simple interface for downloading and loading pretrained models. 

    reference:
    https://github.com/state-spaces/mamba/blob/main/mamba_ssm/models/mixer_seq_simple.py#L86

    """
    config_class = GenoMixConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["GenoMixMamba2Block"]
    supports_gradient_checkpointing = True
    _is_stateful = True

    def _init_weights(
        self, 
        module,
        # n_layers, # number of layers
        # initializer_range=0.02,  # Now only used for embedding layer
        # rescale_prenorm_residual=True,
        # n_residuals_per_layer=1,  # Change to 2 if we have MLP
    ):
        """Initialize the weights."""
        initializer_cfg = self.config.initializer_cfg
        initializer_range = initializer_cfg.get("initializer_range", 0.02)
        rescale_prenorm_residual = initializer_cfg.get("rescale_prenorm_residual", True)

        if isinstance(module, nn.Linear):
            if module.bias is not None:
                if not getattr(module.bias, "_no_reinit", False):
                    nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=initializer_range)

        if rescale_prenorm_residual:
            # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
            #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
            #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
            #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
            #
            # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
            for name, p in module.named_parameters():
                if name in ["out_proj.weight", "fc2.weight"]:
                    # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                    # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                    # We need to reinit p since this code could be called multiple times
                    # Having just p *= scale would repeatedly scale it down
                    nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                    with torch.no_grad():
                        n_residuals_per_layer = 1 if self.config.d_intermediate == 0 else 2
                        p /= math.sqrt(n_residuals_per_layer * self.config.n_layers)


class GenoMixModel(GenoMixPreTrainedModel):
    """ Mamba2 + Attention(optional) + MLP(optional)

    Adapated from:
    https://github.com/state-spaces/mamba/blob/main/mamba_ssm/models/mixer_seq_simple.py#L118

    """
    def __init__(
        self, 
        config: GenoMixConfig,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        input_embdding_cfg = config.input_embedding_cfg if config.input_embedding_cfg is not None else {}
        use_tabular_embedding = input_embdding_cfg.get("use_tabular_embedding", False)
        
        if use_tabular_embedding:
            config.tie_word_embeddings = False
        super().__init__(config)

        if use_tabular_embedding:
            fusion_type = input_embdding_cfg.get("fusion_type", "add")
            self.embeddings = GenoMixTabularEmbedding(
                config.vocab_size, config.d_model, fusion_type=fusion_type, **factory_kwargs
            )
        else:
            self.embeddings = nn.Embedding(config.vocab_size, config.d_model, **factory_kwargs)

        # We change the order of residual and layer norm:
        # Instead of LN -> Attn / MLP -> Add, we do:
        # Add -> LN -> Attn / MLP / Mixer, returning both the residual branch (output of Add) and
        # the main branch (output of MLP / Mixer). The model definition is unchanged.
        # This is for performance reason: we can fuse add + layer_norm.
        self.fused_add_norm = config.fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")
            
        attn_layer_idx = config.attn_layer_idx if config.attn_layer_idx is not None else []
        moe_layer_idx = config.moe_layer_idx if config.moe_layer_idx is not None else []
        ffn_enable_layer_idx = config.ffn_enable_layer_idx if config.ffn_enable_layer_idx is not None else []

        ssm_cfg = config.ssm_cfg if config.ssm_cfg is not None else {}

        if config.attn_cfg is not None:
            attn_cfg = config.attn_cfg
            if "causal" not in attn_cfg:
                attn_cfg["causal"] = config.is_causal
        else:
            attn_cfg = {"causal": config.is_causal}

        moe_cfg = config.moe_cfg if config.moe_cfg is not None else {}
        bidirectional_cfg = config.bidirectional_cfg if config.bidirectional_cfg is not None else {}

        # whether enable long term handling
        self.long_term_enable = config.enable_long_term
        n_layers = config.n_layers

        if self.long_term_enable:
            long_term_cfg = config.long_term_cfg if config.long_term_cfg is not None else {}

            lt_pre_n_layers = config.lt_pre_n_layers
            lt_post_n_layers = config.lt_post_n_layers
            
            # 1. long-term pre-encoder layers indices
            lt_pre_layers_idx = range(0, lt_pre_n_layers)

            # 2. long-term middle layers indices
            layers_idx_range = range(lt_pre_n_layers, lt_pre_n_layers+n_layers)
            attn_layer_idx = [i+lt_pre_n_layers for i in attn_layer_idx]
            moe_layer_idx = [i+lt_pre_n_layers for i in moe_layer_idx]
            ffn_enable_layer_idx = [i+lt_pre_n_layers for i in ffn_enable_layer_idx]

            # 3. long-term post layers indices
            lt_post_layers_idx = range(lt_pre_n_layers+n_layers, lt_pre_n_layers+n_layers+lt_post_n_layers)
            
            lt_init_encoder_d_intermediate = long_term_cfg.get("lt_init_encoder_d_intermediate", 0)

            # long term pre-encoder
            self.long_term_pre_encoder = nn.ModuleList(
                [
                    GenoMixMamba2Block(
                        config.d_model,
                        layer_idx=layer_id,
                        downsampling_layer=not config.enable_long_term,
                        rms_norm=config.rms_norm,
                        norm_epsilon=config.norm_epsilon,
                        residual_in_fp32=config.residual_in_fp32, 
                        fused_add_norm=config.fused_add_norm,
                        ssm_cfg = config.ssm_cfg if config.ssm_cfg is not None else {},
                        attn_enable = False,
                        attn_cfg=attn_cfg,
                        # mlp_attn_only = False,
                        # ffn_enable = True if layer_id % 2 == 0 else False, # False,          
                        # moe_enable = False, # True if layer_id % 2 == 0 else False, # False,  
                        ffn_enable = False, # True if layer_id % 2 == 0 else False, # False,          
                        moe_enable = True if layer_id % 2 == 0 else False, # False,         
                        moe_cfg=moe_cfg,
                        bidirectional_cfg = config.bidirectional_cfg if config.bidirectional_cfg is not None else {},
                        d_intermediate=lt_init_encoder_d_intermediate,         
                        **factory_kwargs,
                    )
                    for layer_id in lt_pre_layers_idx
                ]
            )
            # long term post-encoder
            self.long_term_post_encoder = nn.ModuleList(
                [
                    GenoMixMamba2Block(
                        config.d_model,
                        layer_idx=layer_id,
                        downsampling_layer=not config.enable_long_term,
                        rms_norm=config.rms_norm,
                        norm_epsilon=config.norm_epsilon,
                        residual_in_fp32=config.residual_in_fp32, 
                        fused_add_norm=config.fused_add_norm,
                        ssm_cfg = config.ssm_cfg if config.ssm_cfg is not None else {},
                        attn_enable = False,
                        attn_cfg=attn_cfg,
                        # mlp_attn_only = False,
                        ffn_enable = False, # True if layer_id % 2 == 0 else False, # False,          
                        moe_enable = True if layer_id % 2 == 0 else False, # False,           
                        moe_cfg=moe_cfg,
                        bidirectional_cfg = config.bidirectional_cfg if config.bidirectional_cfg is not None else {},
                        d_intermediate=lt_init_encoder_d_intermediate,         
                        **factory_kwargs,
                    )
                    for layer_id in lt_post_layers_idx
                ]
            )
            
            # (B, L, D) -> (B, L//lt_conv_sampling_rate, D)
            self.ds_proj = DownSamplingConvProjection(
                config.d_model,
                rms_norm = config.rms_norm,                     # whether to use RMSNorm or not
                norm_eps = config.norm_epsilon,                 # eps of the layer norm
                lt_causal = config.is_causal, 
                lt_conv_sampling_rate = long_term_cfg.get("lt_conv_sampling_rate"),            # kernel_size of the conv1d
                lt_conv_ds_kernel_size = long_term_cfg.get("lt_conv_ds_kernel_size"),  # kernel size of the downsampling conv1d 
                lt_conv_bias = long_term_cfg.get("lt_conv_bias"),                     # bias of the conv1d
                lt_conv_dilation = long_term_cfg.get("lt_conv_dilation"),    
                lt_conv_groups = long_term_cfg.get("lt_conv_groups"),
                **factory_kwargs,
            )

            # (B, L//lt_conv_sampling_rate, D) -> (B, L, D) 
            self.us_proj = UpSamplingConvProjection(
                config.d_model,
                rms_norm = config.rms_norm,                     # whether to use RMSNorm or not
                norm_eps = config.norm_epsilon,                 # eps of the layer norm
                lt_causal = config.is_causal, 
                lt_conv_sampling_rate = long_term_cfg.get("lt_conv_sampling_rate"),            # kernel_size of the conv1d
                lt_conv_ds_kernel_size = long_term_cfg.get("lt_conv_ds_kernel_size"),  # kernel size of the downsampling conv1d 
                lt_conv_bias = long_term_cfg.get("lt_conv_bias"),                     # bias of the conv1d
                lt_conv_dilation = long_term_cfg.get("lt_conv_dilation"),   
                 **factory_kwargs,
            )   
        else:  # no long term handling
            self.long_term_pre_encoder = None
            self.long_term_post_encoder = None
            self.ds_proj = None
            self.us_proj = None

            lt_pre_layers_idx = None
            lt_post_layers_idx = None
            layers_idx_range = range(n_layers)

        # mixer block
        self.layers = nn.ModuleList(
            [
                GenoMixMamba2Block(
                    config.d_model,
                    layer_idx=i,
                    downsampling_layer=config.enable_long_term,
                    rms_norm=config.rms_norm,
                    norm_epsilon=config.norm_epsilon,
                    residual_in_fp32=config.residual_in_fp32, 
                    fused_add_norm=config.fused_add_norm,
                    ssm_cfg=ssm_cfg,
                    attn_enable=True if i in attn_layer_idx else False,
                    attn_cfg=attn_cfg,
                    # mlp_attn_only = config.mlp_attn_only,
                    ffn_enable = True if i in ffn_enable_layer_idx else False,
                    moe_enable=True if i in moe_layer_idx else False,
                    moe_cfg=moe_cfg,
                    bidirectional_cfg = bidirectional_cfg,
                    d_intermediate=config.d_intermediate,         
                    **factory_kwargs,
                )
                for i in layers_idx_range
            ]
        )

        # self.residual_in_fp32 = config.residual_in_fp32

        # norm layer
        self.norm_f = (nn.LayerNorm if not config.rms_norm else RMSNorm)(
            config.d_model, eps=config.norm_epsilon, **factory_kwargs
        )

        self.config_use_return_dict = config.use_return_dict
        self.config_output_hidden_states = config.output_hidden_states
        self.config_output_router_logits = config.output_router_logits

        # Initialize weights and apply final processing
        self._register_load_state_dict_pre_hook(self.load_hook)
        self.post_init()
    
    def load_hook(self, state_dict, prefix, *args):
        for k in state_dict:
            if "embedding." in k:
                state_dict[k.replace("embedding.", "embeddings.")] = state_dict.pop(k)
                break
    
    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        if self.long_term_enable:
            return {
                "lt_pre_cache": {
                    i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
                    for i, layer in enumerate(self.long_term_pre_encoder)
                },
                "lt_post_cache": {
                    i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
                    for i, layer in enumerate(self.long_term_post_encoder)
                },
                "layers_cache": {
                    i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
                    for i, layer in enumerate(self.layers)
                }
            }
        else:
            return {
                "layers_cache": {
                    i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
                    for i, layer in enumerate(self.layers)
                }
            }
    
    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, new_embeddings):
        self.embeddings = new_embeddings
    
    def forward(
        self, 
        input_ids: Optional[torch.LongTensor]=None, 
        input_embeds=None, 
        output_hidden_states:Optional[bool]=None,
        output_router_logits:Optional[bool]=None,
        inference_params=None, 
        return_dict: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **mixer_kwargs
    ):
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config_output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config_output_router_logits
        )
        return_dict = return_dict if return_dict is not None else self.config_use_return_dict

        if (input_ids is None) ^ (input_embeds is not None):  # ^ is python for xor
            raise ValueError("You must specify exactly one of input_ids or input_embeds")

        if input_embeds is None:
            hidden_states = self.embeddings(input_ids)
        else: 
            hidden_states = input_embeds

        all_hidden_states = () if output_hidden_states else None
        all_router_logits = () if output_router_logits else None

        if output_hidden_states:
            all_hidden_states += (hidden_states, )  

        # 1. long term pre-encoder
        pre_residual = None 
        if self.long_term_enable:

            for lt_pre_layer in self.long_term_pre_encoder:
                hidden_states, pre_residual, router_logits = lt_pre_layer(
                    hidden_states, 
                    residual=pre_residual, 
                    inference_params=inference_params, 
                    attention_mask=attention_mask, 
                    **mixer_kwargs,
                )
                if output_hidden_states:
                    all_hidden_states += (hidden_states, )
                if output_router_logits and router_logits is not None:
                    all_router_logits += (router_logits, )
            
            pre_hidden_states = hidden_states.clone()
            # >>>>downsampling
            hidden_states = self.ds_proj(pre_hidden_states+pre_residual)

            if output_hidden_states:
                all_hidden_states += (hidden_states, )  # add long term encoding output

        # 2. mixer block  
        residual = None
        for layer in self.layers:
            hidden_states, residual, router_logits = layer(
                hidden_states, 
                residual, 
                inference_params=inference_params,
                attention_mask=attention_mask,  
                **mixer_kwargs,
            )
            if output_hidden_states:
                if hidden_states is not None:
                    all_hidden_states += (hidden_states, )
            if output_router_logits:
                if router_logits is not None:
                    all_router_logits += (router_logits, )
        
        # if not self.fused_add_norm:
        #     residual = (hidden_states + residual) if residual is not None else hidden_states
        #     hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        # else:
        #     # Set prenorm=False here since we don't need the residual
        #     hidden_states = layer_norm_fn(
        #         hidden_states,
        #         self.norm_f.weight,
        #         self.norm_f.bias,
        #         eps=self.norm_f.eps,
        #         residual=residual,
        #         prenorm=False,
        #         residual_in_fp32=self.residual_in_fp32,
        #         is_rms_norm=isinstance(self.norm_f, RMSNorm)
        #     )
        # if output_hidden_states:
        #     if hidden_states is not None:
        #         all_hidden_states += (hidden_states, )
        # mixer block end

        # 3. long term post-encoder
        if self.long_term_enable:
            # upsampling
            hidden_states = self.us_proj(hidden_states + residual, pre_hidden_states+pre_residual)

            if output_hidden_states:
                if hidden_states is not None:
                    all_hidden_states += (hidden_states, )
            residual = pre_residual
            for lt_post_layer in self.long_term_post_encoder:
                hidden_states, residual, router_logits = lt_post_layer(
                    hidden_states, 
                    residual = residual, 
                    inference_params=inference_params, 
                    attention_mask=attention_mask, 
                    **mixer_kwargs
                )
                if output_hidden_states:
                    all_hidden_states += (hidden_states, )
                if output_router_logits and router_logits is not None:
                    all_router_logits += (router_logits, )

            if output_hidden_states:
                if hidden_states is not None:
                    all_hidden_states += (hidden_states, )
            
            if not return_dict:
                return tuple(
                    v
                    for v in [hidden_states, all_hidden_states, all_router_logits]
                    if v is not None
                )
            return GenoMixBackBoneOutput(
                last_hidden_state=hidden_states,
                all_hidden_states=all_hidden_states,
                all_router_logits=all_router_logits,
            )
        
        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, all_hidden_states, all_router_logits]
                if v is not None
            )
        return GenoMixBackBoneOutput(
            last_hidden_state=hidden_states,
            all_hidden_states=all_hidden_states,
            all_router_logits=all_router_logits,
        )
    
    # def _forward_block(
    #     self,
    #     hidden_states,
    #     residual=None,
    #     output_hidden_states:Optional[bool]=None,
    #     output_router_logits:Optional[bool]=None,
    #     inference_params=None, 
    #     **mixer_kwargs
    # ):
    #     all_hidden_states = () if output_hidden_states else None
    #     all_router_logits = () if output_router_logits else None

    #     for layer in self.layers:
    #         hidden_states, residual, router_logits = layer(
    #             hidden_states, residual, inference_params=inference_params, **mixer_kwargs
    #         )
    #         if output_hidden_states:
    #             all_hidden_states += (hidden_states, )
    #         if output_router_logits:
    #             all_router_logits += (router_logits, )

    #     if not self.fused_add_norm:
    #         residual = (hidden_states + residual) if residual is not None else hidden_states
    #         hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
    #     else:
    #         # Set prenorm=False here since we don't need the residual
    #         hidden_states = layer_norm_fn(
    #             hidden_states,
    #             self.norm_f.weight,
    #             self.norm_f.bias,
    #             eps=self.norm_f.eps,
    #             residual=residual,
    #             prenorm=False,
    #             residual_in_fp32=self.residual_in_fp32,
    #             is_rms_norm=isinstance(self.norm_f, RMSNorm)
    #         )
    #     if output_hidden_states:
    #         all_hidden_states += (hidden_states, )

    #     return hidden_states, residual, all_hidden_states, all_router_logits
        

class GenoMixForCausalLM(GenoMixPreTrainedModel, GenerationMixin):
    _tied_weights_keys = []

    def __init__(
        self,
        config: GenoMixConfig,
        device=None,
        dtype=None,
    ) -> None:
        
        d_model = config.d_model
        vocab_size = config.vocab_size
        pad_vocab_size_multiple = config.pad_vocab_size_multiple

        factory_kwargs = {"device": device, "dtype": dtype}

        if vocab_size % pad_vocab_size_multiple != 0:
            vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)
            logger.warning(
                f"Vocab size is not a multiple of {pad_vocab_size_multiple}. "
                f"Changing vocab size to {vocab_size}."
            )
            config.vocab_size = vocab_size
        
        super().__init__(config)

        self.config_return_dict = config.return_dict

        self.config_output_hidden_states = config.output_hidden_states
        self.config_output_router_logits = config.output_router_logits

        self.num_experts = config.moe_cfg.get('moe_num_experts')
        self.num_experts_per_tok = config.moe_cfg.get('moe_num_experts_per_tok')
        self.router_aux_loss_coef = config.router_aux_loss_coef

        self.backbone = GenoMixModel(config, **factory_kwargs)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, **factory_kwargs)

        # Initialize weights and apply final processing
        self.post_init()
    
    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_input_embeddings(self):
        return self.backbone.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings):
        return self.backbone.set_input_embeddings(new_embeddings)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.backbone.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
    
    def prepare_inputs_for_generation(
        self,
        input_ids,
        input_embeds=None,
        past_key_values=None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        # Overwitten 
        # NOTE: we didn't use cache here, so we have to do it manually
        # Only take the last token for the next step prediction if we have past states  
        if past_key_values:  
            if input_embeds is not None:
                input_embeds = input_embeds[:, -1, :].unsqueeze(-2)
            else:
                input_ids = input_ids[:, -1].unsqueeze(-1) 
            if attention_mask is not None:  
                attention_mask = attention_mask[:, -1].unsqueeze(-1)  
                
        return {  
            "input_ids": input_ids,  
            "past_key_values": past_key_values,   
            "attention_mask": attention_mask,  
            "input_embeds": input_embeds,
        }  
    
        # return model_inputs

    def forward(
            self, 
            input_ids: Optional[torch.LongTensor] = None, 
            input_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None, 
            output_hidden_states: Optional[bool] = None,
            output_router_logits: Optional[bool] = None,
            position_ids: Optional[torch.LongTensor] = None, 
            inference_params=None, 
            return_dict: Optional[bool] = None,
            attention_mask: Optional[torch.Tensor] = None, # for generation
            num_logits_to_keep: Optional[Union[int, None]] = None, # for generation
            # **kwargs, # for now we need this for generation
        ):
        """
        "position_ids" is just to be compatible with Transformers generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """
        return_dict = return_dict if return_dict is not None else self.config_return_dict

        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config_output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config_output_router_logits
        )

        model_output = self.backbone(
            input_ids=input_ids, 
            input_embeds=input_embeds, 
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            inference_params=inference_params,
            return_dict=return_dict,
            attention_mask=attention_mask
        )
        last_hidden_state = model_output.last_hidden_state
        if num_logits_to_keep is None:
            logits = self.lm_head(last_hidden_state)
        else:
            logits = self.lm_head(last_hidden_state[..., -num_logits_to_keep:, :])
        # logits = self.lm_head(last_hidden_state.to(self.lm_head.weight.dtype)).float()

        loss = None
        if labels is not None:
            # move labels to correct device to enable model parallelism
            # trainer._prepare_input() has moved the labels to the correct device
            # labels = labels.to(logits.device)

            # shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                model_output.all_router_logits if return_dict else model_output[-1],
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask, # attention_mask is None, as we DID NOT pad in the training data.
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)  # make sure to reside in the same device
        # print(f"loss after adding aux_loss: {loss}")
        # >>> loss: 3.467231035232544, aux_loss: 4.026320457458496, self.router_aux_loss_coef = 0.001
        if not return_dict:
            output = (logits, model_output.last_hidden_state, model_output.all_hidden_states, model_output.all_router_logits)
            if output_router_logits:
                output = (aux_loss,) + output
            return ((loss,) + output) if loss is not None else output

        return GenoMixCausalLMOutput(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            last_hidden_state=model_output.last_hidden_state,
            hidden_states=model_output.all_hidden_states,
            router_logits=model_output.all_router_logits,
        )


class GenoMixForMaskedLM(GenoMixPreTrainedModel):
    _tied_weights_keys = []

    def __init__(
        self,
        config: GenoMixConfig,
        device=None,
        dtype=None,
    ) -> None:
        
        d_model = config.d_model
        vocab_size = config.vocab_size
        pad_vocab_size_multiple = config.pad_vocab_size_multiple

        factory_kwargs = {"device": device, "dtype": dtype}

        if vocab_size % pad_vocab_size_multiple != 0:
            vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)
            logger.warning(
                f"Vocab size is not a multiple of {pad_vocab_size_multiple}. "
                f"Changing vocab size to {vocab_size}."
            )
            config.vocab_size = vocab_size
        
        super().__init__(config)

        self.config_return_dict = config.return_dict

        self.vocab_size = config.vocab_size

        self.config_output_hidden_states = config.output_hidden_states
        self.config_output_router_logits = config.output_router_logits

        self.num_experts = config.moe_cfg.get('moe_num_experts')
        self.num_experts_per_tok = config.moe_cfg.get('moe_num_experts_per_tok')
        self.router_aux_loss_coef = config.router_aux_loss_coef

        self.backbone = GenoMixModel(config, **factory_kwargs)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, **factory_kwargs)

        # Initialize weights and apply final processing
        self.post_init()
    
    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_input_embeddings(self):
        return self.backbone.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings):
        return self.backbone.set_input_embeddings(new_embeddings)

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.backbone.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)

    def forward(
            self, 
            input_ids: Optional[torch.LongTensor] = None, 
            input_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None, 
            output_hidden_states: Optional[bool] = None,
            output_router_logits: Optional[bool] = None,
            position_ids: Optional[torch.LongTensor] = None, 
            attention_mask: Optional[torch.Tensor] = None,
            return_dict: Optional[bool] = None,
            inference_params=None,
            **kwargs 
            # **mixer_kwargs
        ):
        """
        "position_ids" is just to be compatible with Transformers generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """
        # print("Inputs to peft_model:", kwargs.keys())
        
        return_dict = return_dict if return_dict is not None else self.config_return_dict
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config_output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config_output_router_logits
        )

        model_output = self.backbone(
            input_ids=input_ids, 
            input_embeds=input_embeds, 
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            inference_params=inference_params,
            attention_mask=attention_mask
            # **mixer_kwargs
            )
        last_hidden_state = model_output.last_hidden_state
        logits = self.lm_head(last_hidden_state)
        # logits = self.lm_head(last_hidden_state.to(self.lm_head.weight.dtype)).float()

        loss = None
        if labels is not None:
            # move labels to correct device to enable model parallelism
            # trainer._prepare_input() has moved the labels to the correct device
            # labels = labels.to(logits.device)

            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.vocab_size), labels.view(-1))
        
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                model_output.all_router_logits if return_dict else model_output[-1],
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask, # attention_mask is None, as we DID NOT pad in the training data.
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)  # make sure to reside in the same device

        if not return_dict:
            output = (logits, model_output.last_hidden_state, model_output.all_hidden_states, model_output.all_router_logits)
            if output_router_logits:
                output = (aux_loss,) + output
            return ((loss,) + output) if loss is not None else output

        return GenoMixMaskedLMOutput(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            last_hidden_state=model_output.last_hidden_state,
            hidden_states=model_output.all_hidden_states,
            router_logits=model_output.all_router_logits,
        )
    

class GenoMixMLMPeftModelForTokenClassification(PeftModel):
    """Masked Model with a token classification head on top (a linear layer on top of the hidden-states output).

        subclass of PeftModel
    
    NOTE: 
    - This is primarily used for variant and its pathogenicity prediction (fine-tuning)

    """

    def __init__(
        self,
        model: GenoMixPreTrainedModel, # base model
        peft_config: PeftConfig,
        adapter_name: str = "default",
        low_cpu_mem_usage: bool = False,
        autocast_adapter_dtype: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        
        # Initialize the PEFT base class first (this handles adapter setup)
        # This is equivlent to 
        ## Use get_peft_model to wrap the base model with PEFT adapters
        # peft_model = get_peft_model(base_model, peft_config, adapter_name)
        # super().__init__(peft_model.base_model, peft_model.peft_config[adapter_name], adapter_name) # Initialize the PEFT base class with the wrapped model
        ##

        super().__init__(
            model, 
            peft_config, 
            adapter_name=adapter_name, 
            autocast_adapter_dtype=autocast_adapter_dtype,
            low_cpu_mem_usage=low_cpu_mem_usage)
        
        factory_kwargs = {"device": device, "dtype": dtype}

        base_model_config = model.config
        self.d_model = base_model_config.d_model

        # Token classification-specific setup
        downstreaming_task_cfg = base_model_config.downstreaming_task_cfg
        self.num_labels = downstreaming_task_cfg.get('num_labels', None)  # this should be dict with two elements
        if self.num_labels is None:
            raise ValueError(f'downstreaming_task_cfg ({downstreaming_task_cfg}) must have num_labels keys')
        if 'snp_classifier' not in self.num_labels.keys():
            raise ValueError(f'config.num_labels ({self.num_labels}) must have snp_classifier keys') 

        # SNP classification head
        self.snp_classifier = GenoMixMLPHead(
            self.d_model,
            hidden_features=self.d_model,
            out_features=self.num_labels['snp_classifier'],  # 2
            bias=True,
            dropout=downstreaming_task_cfg.get('hidden_dropout_prob',0.1),
            **factory_kwargs,
        )
         
        if 'pathogenic_classifier' in self.num_labels.keys():
            # SNP pathogenic classification head
            self.pathogenic_classifier = GenoMixMLPHead(
                self.d_model,
                hidden_features=self.d_model,
                out_features=self.num_labels['pathogenic_classifier'],  # 3
                bias=True,
                dropout=downstreaming_task_cfg.get('hidden_dropout_prob',0.1),
                **factory_kwargs,
            ) 
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None, 
        input_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None, 
        position_ids: Optional[torch.LongTensor] = None, 
        attention_mask: Optional[torch.Tensor] = None,
        inference_params=None,
        # **kwargs
        # **mixer_kwargs
    ):
        """
        "position_ids" is just to be compatible with Transformers generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """

        model_output = self.base_model(
            input_ids=input_ids, 
            input_embeds=input_embeds, 
            output_hidden_states=False,
            output_router_logits=False,
            inference_params=inference_params,
            attention_mask=attention_mask,
            return_dict=True,
            # **mixer_kwargs
        )
        last_hidden_state = model_output.last_hidden_state  # [batch_size, seq_len, d_model]

        # must have snp classification
        logits = (self.snp_classifier(last_hidden_state),)  # Supervised: [batch, seq_len, num_labels=2]
        if 'pathogenic_classifier' in self.num_labels.keys():
            logits += (self.pathogenic_classifier(last_hidden_state),)  # Supervised: [batch, seq_len, num_labels=2]
    
        # Loss computation can be moved to compute_loss; 
        return GenoMixTokenClassificationOutput(
            logits=logits,
            hidden_state=last_hidden_state,
        )
        

# class GenoMixMLMPreTrainedModelForTokenClassification(PreTrainedModel):  
#     """Masked Model with a token classification head on top (a linear layer on top of the hidden-states output).

#     subclass of PreTrainedModel (GenoMixPreTrainedModel is not working)
    
#     NOTE: 
#     - This is primarily used for variant and its pathogenicity prediction (fine-tuning)

#     """

#     def __init__(
#         self,
#         config: GenoMixConfig, # base model config,but adding classifier head parameters,
#         lora_config: PeftConfig=None,
#         device=None,
#         dtype=None,
#     ) -> None:
        
#         super().__init__(config)

#         factory_kwargs = {"device": device, "dtype": dtype}

#         base_model = GenoMixForMaskedLM.from_pretrained(
#             config.name_or_path
#             # local_files_only=True,
#         ).backbone

#         # DON'T apply LoRA here—defer to apply_lora() for flexibility during loading
#         self.peft_model = get_peft_model(base_model, lora_config)# Will be set after applying LoRA
        
#         # Token classification-specific setup
#         downstreaming_task_cfg = config.downstreaming_task_cfg
#         self.num_labels = downstreaming_task_cfg.get('num_labels', None)  # this should be dict with two elements
#         if self.num_labels is None:
#             raise ValueError(f'downstreaming_task_cfg ({downstreaming_task_cfg}) must have num_labels keys')
#         if 'snp_classifier' not in self.num_labels.keys():
#             raise ValueError(f'config.num_labels ({self.num_labels}) must have snp_classifier keys')

#         self.d_model = config.d_model # or self.base_model.config.d_model

#         # For contrastive embeddings (unused in inference)
#         self.projection = nn.Linear(self.d_model, self.d_model, **factory_kwargs)  
#         self.pooler = HiddenStatesPooling(
#             pool_strategy = downstreaming_task_cfg.get('pool_strategy','mean'),   
#             pool_output_seq_len = downstreaming_task_cfg.get('pool_output_seq_len', 1),
#             d_model=self.d_model, # [B, L, d_model] => [B, d_model]
#         )

#         # SNP classification head
#         self.snp_classifier = GenoMixMLPHead(
#             self.d_model,
#             hidden_features=self.d_model,
#             out_features=self.num_labels['snp_classifier'],  # 2
#             bias=True,
#             dropout=downstreaming_task_cfg.get('hidden_dropout_prob',0.1),
#             **factory_kwargs,
#         )
         
#         if 'pathogenic_classifier' in self.num_labels.keys():
#             # SNP pathogenic classification head
#             self.pathogenic_classifier = GenoMixMLPHead(
#                 self.d_model,
#                 hidden_features=self.d_model,
#                 out_features=self.num_labels['pathogenic_classifier'],  # 3
#                 bias=True,
#                 dropout=downstreaming_task_cfg.get('hidden_dropout_prob',0.1),
#                 **factory_kwargs,
#             ) 

#         # # TODO: check 
#         # if hasattr(self.peft_model, "modules_to_save"):
#         #     if self.peft_model.modules_to_save is None:
#         #         self.peft_model.modules_to_save=(
#         #             set(["snp_classifier",'pathogenic_classifier'])
#         #             if 'pathogenic_classifier' in self.num_labels.keys()
#         #             else set("snp_classifier")
#         #             )
#         #     else:
#         #         # self.peft_model.modules_to_save is set object
#         #         self.peft_model.modules_to_save.update("snp_classifier")
#         #         if 'pathogenic_classifier' in self.num_labels.keys():
#         #             self.peft_model.modules_to_save.update("pathogenic_classifier")
        
#         self.init_weights()
    
#     def init_weights(self):
#         """Override to initialize custom layers optimally."""
#         # Call super to handle base model
#         super().init_weights()

#         # Apply initialization recursively to all modules
#         self.apply(self._init_weights)  # Recursive: Good for sub-modules like MLP
    
#     def _init_weights(self, module):
#         """Helper function for optimal per-layer initialization."""
#         if isinstance(module, nn.Linear):
#             # Optimal for ReLU: Kaiming/He normal (preserves variance for deep nets)
#             nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
#             if module.bias is not None:
#                 nn.init.constant_(module.bias, 0)  # Zeros for biases
#         # elif isinstance(module, nn.Embedding):
#         #     # Common for embeddings: Normal distribution
#         #     nn.init.normal_(module.weight, mean=0.0, std=0.02)
#         # elif isinstance(module, nn.LayerNorm):
#         #     # Standard for LayerNorm: Ones for weight, zeros for bias
#         #     nn.init.ones_(module.weight)
#         #     nn.init.zeros_(module.bias)
    
#     # NOTE: Defer apply_lora() Outside of __init__ to avoid conflicts and ensure flexibility when 
#     # loading saved models (via from_pretrained), which is a common workflow in Hugging Face ecosystems.
#     def apply_lora(self, peft_config):
#         """Applies LoRA to the base model using get_peft_model."""
#         if self.peft_model is None:
#             self.peft_model = get_peft_model(self.base_model, peft_config)
#             # # NOTE Attach the pathogenic_classifier as 'pathogenic_classifier' and pathogenic_classifier as 'pathogenic_classifier' to the PEFT model (this enables modules_to_save)
#             # self.peft_model.snp_classifier = self.snp_classifier
#             # if 'pathogenic_classifier' in self.num_labels.keys():
#             #     self.peft_model.pathogenic_classifier = self.pathogenic_classifier

#         return self.peft_model
    
#     def forward(
#         self,
#         input_ids: Optional[torch.LongTensor] = None, 
#         input_embeds: Optional[torch.FloatTensor] = None,
#         labels: Optional[torch.LongTensor] = None, 
#         mode='supervised',  
#         position_ids: Optional[torch.LongTensor] = None, 
#         attention_mask: Optional[torch.Tensor] = None,
#         inference_params=None,
#         # **mixer_kwargs
#     ):
#         """
#         "position_ids" is just to be compatible with Transformers generation. We don't use it.
#         num_last_tokens: if > 0, only return the logits for the last n tokens
#         """

#         if self.peft_model is None:
#             raise ValueError("LoRA not applied. Call apply_lora() first.")

#         model_output = self.peft_model(
#             input_ids=input_ids, 
#             input_embeds=input_embeds, 
#             output_hidden_states=False,
#             output_router_logits=False,
#             inference_params=inference_params,
#             attention_mask=attention_mask,
#             return_dict=True,
#             # **mixer_kwargs
#         )
#         last_hidden_state = model_output.last_hidden_state  # [batch_size, seq_len, d_model]

#         if mode == 'hybrid':
#             # Compute both paths (static graph)
#             proj = self.projection(self.pooler(last_hidden_state).squeeze(1))  # Contrastive: [batch, hidden]

#             # must have snp classification
#             logits = (self.snp_classifier(last_hidden_state),)  # Supervised: [batch, seq_len, num_labels=2]
#             if 'pathogenic_classifier' in self.num_labels.keys():
#                 logits += (self.pathogenic_classifier(last_hidden_state),)  # Supervised: [batch, seq_len, num_labels=2]
        
#             # Loss computation can be moved to compute_loss; 
#             return GenoMixHybridTokenClassificationOutput(
#                 logits=logits,
#                 contrastive_hidden_embeddings=proj,
#                 last_hidden_state=last_hidden_state,
#             )
    
#         elif mode == 'contrastive': # optional, not used any more
#             proj = self.projection(self.pooler(last_hidden_state).squeeze(1))
#             return GenoMixContrastiveOutput(contrastive_hidden_embeddings=proj)
    
#         else:  # supervised
#             logits = (self.snp_classifier(last_hidden_state),)  # Supervised: [batch, seq_len, num_labels=2]
#             if 'pathogenic_classifier' in self.num_labels.keys():
#                 logits += (self.pathogenic_classifier(last_hidden_state),)  # Supervised: [batch, seq_len, num_labels=2]
        
#             return GenoMixTokenClassificationOutput(
#                 loss=None,
#                 logits=logits,
#                 last_hidden_state=last_hidden_state,
#             )
    
#     def save_pretrained(
#         self, 
#         save_directory, 
#         is_main_process = True, 
#         state_dict = None, 
#         save_function = torch.save, 
#         push_to_hub = False, 
#         max_shard_size = "5GB", 
#         safe_serialization = True, 
#         variant = None, 
#         token = None, 
#         save_peft_format = True, 
#         **kwargs
#     ):
#         # save base model
#         super().save_pretrained(
#             save_directory, 
#             is_main_process=is_main_process, 
#             state_dict=state_dict, 
#             save_function=save_function, 
#             push_to_hub=push_to_hub, 
#             max_shard_size=max_shard_size, 
#             safe_serialization=safe_serialization, 
#             variant=variant, 
#             token=token, 
#             save_peft_format=save_peft_format, 
#             **kwargs
#         )
#         # Save the PEFT model, including LoRA adapters and modules_to_save (e.g., snp_classifier and pathogenic_classifier).
#         if self.peft_model:
#             self.peft_model.save_pretrained(
#                 save_directory, 
#                 is_main_process=is_main_process,
#                 safe_serialization=safe_serialization
#             )
        
#         # torch.save(self.snp_classifier.state_dict(), f"{save_directory}/snp_classifier_head.pt")
#         # torch.save(self.pathogenic_classifier.state_dict(), f"{save_directory}/pathogenic_classifier_head.pt")
        
    
#     @classmethod
#     def from_pretrained(
#         cls, 
#         pretrained_model_name_or_path, 
#         *model_args,
#         config = None, 
#         cache_dir = None, 
#         ignore_mismatched_sizes = False, 
#         force_download = False, 
#         local_files_only = False, 
#         token = None, 
#         revision = "main", 
#         use_safetensors = None, 
#         weights_only = True, 
#         **kwargs
#     ):
#         """Custom from_pretrained to load base model, apply LoRA, and load classifiers."""
#         # First, load the base model config
#         base_model_config = GenoMixConfig.from_pretrained(
#             pretrained_model_name_or_path,
#             cache_dir = cache_dir,
#             force_download=force_download,
#             local_files_only=local_files_only,
#             token=token,
#             revision=revision,
#         )  # read config.json

#         # Check if this is a PEFT checkpoint and load its config if so
#         # Load the saved PeftConfig (e.g., from adapter_config.json)
#         lora_config = PeftConfig.from_pretrained(pretrained_model_name_or_path) # read adapter_config.json
        
#         # Create the instance, passing the loaded lora_config if available (overrides defaults/kwargs)
#         # If no saved config, falls back to kwargs or defaults
#         instance = cls(base_model_config, lora_config, **kwargs)
#         # Now apply LoRA (using the config we just set)
#         # instance.apply_lora(lora_config)

#         # If PEFT adapters exist, load them onto the peft_model
#         if lora_config is not None:  # We already know it's a PEFT path
#             instance.peft_model = PeftModel.from_pretrained(instance.base_model, pretrained_model_name_or_path)

#         # Load classifiers head if exists
#         # snp_classifier_path = f"{pretrained_model_name_or_path}/snp_classifier_head.pt"
#         # pathogenic_classifier_path = f"{pretrained_model_name_or_path}/pathogenic_classifier_head.pt"
#         # if os.path.exists(snp_classifier_path): # Better check: use os.path.exists instead of torch.load
#         #     instance.snp_classifier.load_state_dict(torch.load(snp_classifier_path, map_location="cpu"))
#         # if os.path.exists(pathogenic_classifier_path): # Better check: use os.path.exists instead of torch.load
#         #     instance.pathogenic_classifier.load_state_dict(torch.load(pathogenic_classifier_path, map_location="cpu"))

#         return instance
        

# # Inference function
# def predict_snp_pathogenic(model, tokenizer, sequence, device, threshold=0.5):
#     model.eval()  # Set to evaluation mode
#     with torch.no_grad():
#         # Tokenize the sequence (adjust based on your tokenizer)
#         inputs = tokenizer(sequence, return_tensors="pt", padding=True, truncation=True, max_length=512)
#         input_ids = inputs['input_ids'].to(device)
#         attention_mask = inputs.get('attention_mask').to(device)  # Optional, if your model uses it
        
#         # Forward pass (supervised mode)
#         logits = model(input_ids, attention_mask=attention_mask, mode='supervised')  # [1, seq_len, 2]
        
#         # Apply sigmoid to get probabilities
#         probs = torch.sigmoid(logits).squeeze(0)  # [seq_len, 2]
        
#         # Threshold to get binary predictions
#         predictions = (probs > threshold).int()  # [seq_len, 2] (0 or 1 for each label)
        
#         # Optional post-processing: If not SNP, force pathogenic to 0 
#         predictions[:, 1] = predictions[:, 1] * predictions[:, 0]  # Pathogenic only if SNP=1
        
#     return predictions, probs
        
# OLD version
# class GenoMixMLMPreTrainedModelForTokenClassification(PreTrainedModel):  
#     """Masked Model with a token classification head on top (a linear layer on top of the hidden-states output).

#     subclass of PreTrainedModel (GenoMixPreTrainedModel is not working)
    
#     NOTE: 
#     - This is primarily used for variant and its pathogenicity prediction (fine-tuning)

#     """

#     config_class = GenoMixPeftTokenClassificationConfig  

#     def __init__(
#         self,
#         config: GenoMixPeftTokenClassificationConfig,
#         device=None,
#         dtype=None,
#     ) -> None:
        
#         super().__init__(config)

#         factory_kwargs = {"device": device, "dtype": dtype}

#         # Load the base model
#         if isinstance(config.base_model_name_or_config, str):
#             base_config = GenoMixConfig.from_pretrained(
#                 config.base_model_name_or_config,
#                 # local_files_only=True,
#             )
#             base_config.name_or_path = config.base_model_name_or_config
#             base_model = GenoMixForMaskedLM.from_pretrained(
#                 config.base_model_name_or_config, # must be the pretrained checkpoint path
#                 config=base_config,
#                 # local_files_only=True,
#             ).backbone

#         elif isinstance(config.base_model_name_or_config, dict):
#             base_config = GenoMixConfig.from_dict(
#                 config.base_model_name_or_config,  # 
#                 # local_files_only=True,
#             )
#             base_model = GenoMixForMaskedLM.from_pretrained(
#                 base_config.name_or_path, # must be the pretrained checkpoint path
#                 config=base_config,
#                 # local_files_only=True,
#             ).backbone
#         else:
#             raise ValueError("base_model_name_or_config must be a pretrained name or dict")

#         # Convert dict back to PeftConfig if needed
#         peft_config = LoraConfig(
#             # inference_mode=False,
#             **config.peft_config
#         )
        
#         # Wrap the base model with PEFT using get_peft_model
#         # PeftModel instance
#         self.peft_model = get_peft_model(base_model, peft_config)
        
#         # Token classification-specific setup
#         self.num_labels = config.num_labels
#         self.d_model = base_config.d_model # or self.base_model.config.d_model

#         # For contrastive embeddings (unused in inference)
#         self.projection = nn.Linear(self.d_model, self.d_model, **factory_kwargs)  
#         self.pooler = HiddenStatesPooling(
#             pool_strategy = 'mean',   
#             pool_output_seq_len = 1,
#             d_model=self.d_model,
#         )

#         # Multi-label head
#         self.classifier = GenoMixMLPHead(
#             self.d_model,
#             hidden_features=self.d_model,
#             out_features=self.num_labels,
#             bias=True,
#             dropout=0.1,
#             **factory_kwargs,
#         ) # Multi-label head (SNP + pathogenic)

#         classifier_loss_kw = config.classifier_loss_kw 
#         classifier_loss_type = classifier_loss_kw.get('loss_type', 'focal_loss')

#         if classifier_loss_type == 'focal_loss':
#             fl_alpha = classifier_loss_kw.get('fl_alpha', 0.25)
#             if isinstance(fl_alpha, list | tuple):
#                 fl_alpha = torch.tensor(fl_alpha)
#             self.loss_fn = BinaryFocalLoss(
#                 alpha=fl_alpha, 
#                 gamma=classifier_loss_kw.get('fl_gamma', 2.0), 
#                 reduction=classifier_loss_kw.get('fl_reduction', 'mean')
#             )
#         else: # classifier_loss_type == 'bce_loss' 
#             bce_pos_weight = classifier_loss_kw.get('bce_pos_weight', 10.0)
#             self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0, bce_pos_weight]))

#         if hasattr(self.peft_model, "modules_to_save"):
#             if self.peft_model.modules_to_save is None:
#                 self.peft_model.modules_to_save=["classifier"]
#             else:
#                 # self.peft_model.modules_to_save is set object
#                 self.peft_model.modules_to_save.add("classifier")
        
#         self.post_init()
    
#     @classmethod
#     def from_config(cls, config: GenoMixPeftTokenClassificationConfig):
#         """
#         Class method to instantiate from config (optional convenience).
#         """
#         return cls(config)
    
#     def forward(
#         self,
#         input_ids: Optional[torch.LongTensor] = None, 
#         input_embeds: Optional[torch.FloatTensor] = None,
#         labels: Optional[torch.LongTensor] = None, 
#         mode='supervised',  # supervised or contrastive
#         position_ids: Optional[torch.LongTensor] = None, 
#         attention_mask: Optional[torch.Tensor] = None,
#         inference_params=None,
#         # **mixer_kwargs
#     ):
#         """
#         "position_ids" is just to be compatible with Transformers generation. We don't use it.
#         num_last_tokens: if > 0, only return the logits for the last n tokens
#         """

#         model_output = self.peft_model(
#             input_ids=input_ids, 
#             input_embeds=input_embeds, 
#             output_hidden_states=False,
#             output_router_logits=False,
#             inference_params=inference_params,
#             attention_mask=attention_mask,
#             return_dict=True,
#             # **mixer_kwargs
#         )
#         last_hidden_state = model_output.last_hidden_state  # [batch_size, seq_len, d_model]

#         if mode == 'hybrid':
#             # Compute both paths (static graph)
#             proj = self.projection(self.pooler(last_hidden_state).squeeze(1))  # Contrastive: [batch, hidden]
#             logits = self.classifier(last_hidden_state)  # Supervised: [batch, seq_len, num_labels=2]
        
#             # Loss computation can be moved to compute_loss; 
#             return GenoMixHybridTokenClassificationOutput(
#                 logits=logits,
#                 contrastive_hidden_embeddings=proj,
#                 last_hidden_state=last_hidden_state,
#             )
    
#         elif mode == 'contrastive': # optional, not used any more
#             proj = self.projection(self.pooler(last_hidden_state).squeeze(1))
#             return GenoMixContrastiveOutput(contrastive_hidden_embeddings=proj)
    
#         else:  # supervised
#             logits = self.classifier(last_hidden_state)
        
#             loss = None
#             if labels is not None:
#                 loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1, self.num_labels))
        
#             return GenoMixTokenClassificationOutput(
#                 loss=loss,
#                 logits=logits,
#                 last_hidden_state=last_hidden_state,
#             )


class GenoMixForSequenceClassification(GenoMixPreTrainedModel):
    """Model transformer with a sequence classification/regression head on top (a linear layer on top of the pooled
    output) e.g. for GLUE tasks.
    """
    def __init__(
        self,
        config: GenoMixConfig,
        device=None,
        dtype=None,
    ) -> None:
        d_model = config.d_model
        vocab_size = config.vocab_size
        pad_vocab_size_multiple = config.pad_vocab_size_multiple
        factory_kwargs = {"device": device, "dtype": dtype}

        if vocab_size % pad_vocab_size_multiple != 0:
            vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)
            logger.warning(
                f"Vocab size is not a multiple of {pad_vocab_size_multiple}. "
                f"Changing vocab size to {vocab_size}."
            )
            config.vocab_size = vocab_size
        
        config.tie_word_embeddings = False
        super().__init__(config)

        self.config_return_dict = config.return_dict

        self.config_output_hidden_states = config.output_hidden_states
        self.config_output_router_logits = config.output_router_logits

        self.num_experts = config.moe_cfg.get('moe_num_experts')
        self.num_experts_per_tok = config.moe_cfg.get('moe_num_experts_per_tok')
        self.router_aux_loss_coef = config.router_aux_loss_coef

        downstreaming_task_cfg = config.downstreaming_task_cfg if config.downstreaming_task_cfg is not None else {}
        
        self.num_labels = downstreaming_task_cfg.get("num_labels", 2)
        self.sequence_problem_type = downstreaming_task_cfg.get("sequence_problem_type", "single_label_classification")

        hidden_dropout_prob = downstreaming_task_cfg.get("hidden_dropout_prob", 0.1)

        #  'last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted'
        pool_strategy = downstreaming_task_cfg.get("pool_strategy", "mean")
        pool_output_seq_len = downstreaming_task_cfg.get("pool_output_seq_len", 1)

        self.backbone = GenoMixModel(config, **factory_kwargs)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.pooler = HiddenStatesPooling(
            pool_strategy =  pool_strategy,   
            pool_output_seq_len = pool_output_seq_len,
            d_model=d_model,
        )
        self.classifier = GatedMLP(
            d_model,
            hidden_features=d_model,
            out_features=self.num_labels,
            bias=True,
            **factory_kwargs,
        )

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None, 
        input_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None, 
        output_hidden_states: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        position_ids: Optional[torch.LongTensor] = None, 
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        inference_params=None, 
        # **mixer_kwargs
    ):
        """
        "position_ids" is just to be compatible with Transformers generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """
        return_dict = return_dict if return_dict is not None else self.config_return_dict
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config_output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config_output_router_logits
        )

        model_output = self.backbone(
            input_ids=input_ids, 
            input_embeds=input_embeds, 
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            inference_params=inference_params, 
            # **mixer_kwargs
            )
        
        block_hidden_states = model_output.block_hidden_states
        pooler_output = self.pooler(block_hidden_states)
        logits = self.classifier(self.dropout(pooler_output))

        loss = None
        if labels is not None:
            # move labels to correct device to enable model parallelism
            # labels = labels.to(logits.device)
            if self.sequence_problem_type is None:
                if self.num_labels == 1:
                    self.sequence_problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.sequence_problem_type = "single_label_classification"
                else:
                    self.sequence_problem_type = "multi_label_classification"

            if self.sequence_problem_type == "regression":
                loss_fct = nn.MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.sequence_problem_type == "single_label_classification":
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.sequence_problem_type == "multi_label_classification":
                loss_fct = nn.BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                model_output.all_router_logits if return_dict else model_output[-1],
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask, # attention_mask is None, as we DID NOT pad in the training data.
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)  # make sure to reside in the same device

        if not return_dict:
            output = (logits, model_output.last_hidden_state, model_output.all_hidden_states, model_output.all_router_logits)
            if output_router_logits:
                output = (aux_loss,) + output
            return ((loss,) + output) if loss is not None else output

        return GenoMixSequenceClassificationOutput(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            last_hidden_state=model_output.last_hidden_state,
            pool_hidden_states=pooler_output,
            hidden_states=model_output.all_hidden_states,
            router_logits=model_output.all_router_logits,
        )


class GenoMixForMultipleChoice(GenoMixPreTrainedModel):
    """Model with a multiple choice classification head on top (a linear layer on top of the pooled output and a
    softmax) e.g. for RocStories/SWAG tasks.
    """
    def __init__(
        self,
        config: GenoMixConfig,
        device=None,
        dtype=None,
    ) -> None:
        d_model = config.d_model
        vocab_size = config.vocab_size
        pad_vocab_size_multiple = config.pad_vocab_size_multiple
        factory_kwargs = {"device": device, "dtype": dtype}

        if vocab_size % pad_vocab_size_multiple != 0:
            vocab_size += pad_vocab_size_multiple - (vocab_size % pad_vocab_size_multiple)
            logger.warning(
                f"Vocab size is not a multiple of {pad_vocab_size_multiple}. "
                f"Changing vocab size to {vocab_size}."
            )
            config.vocab_size = vocab_size
        
        config.tie_word_embeddings = False
        super().__init__(config)

        self.config_return_dict = config.return_dict

        self.config_output_hidden_states = config.output_hidden_states
        self.config_output_router_logits = config.output_router_logits

        self.num_experts = config.moe_cfg.get('moe_num_experts')
        self.num_experts_per_tok = config.moe_cfg.get('moe_num_experts_per_tok')
        self.router_aux_loss_coef = config.router_aux_loss_coef

        downstreaming_task_cfg = config.downstreaming_task_cfg if config.downstreaming_task_cfg is not None else {}

        hidden_dropout_prob = downstreaming_task_cfg.get("hidden_dropout_prob", 0.1)

        #  'last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted'
        pool_strategy = downstreaming_task_cfg.get("pool_strategy", "mean")
        pool_output_seq_len = downstreaming_task_cfg.get("pool_output_seq_len", 1)

        self.backbone = GenoMixModel(config, **factory_kwargs)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        self.pooler = HiddenStatesPooling(
            pool_strategy =  pool_strategy,   
            pool_output_seq_len = pool_output_seq_len,
            d_model=d_model,
        )
        self.classifier = GatedMLP(
            d_model,
            hidden_features=d_model,
            out_features=1,
            bias=True,
            **factory_kwargs,
        )

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None, 
        input_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None, 
        output_hidden_states: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        position_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None, 
        inference_params=None, 
        # **mixer_kwargs
    ):
        """
        "position_ids" is just to be compatible with Transformers generation. We don't use it.
        num_last_tokens: if > 0, only return the logits for the last n tokens
        """
        return_dict = return_dict if return_dict is not None else self.config_return_dict
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config_output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config_output_router_logits
        )

        num_choices = input_ids.shape[1] if input_ids is not None else input_embeds.shape[1]
        input_ids = input_ids.view(-1, input_ids.size(-1)) if input_ids is not None else None
        input_embeds = (
            input_embeds.view(-1, input_embeds.size(-2), input_embeds.size(-1))
            if input_embeds is not None
            else None
        )

        model_output = self.backbone(
            input_ids=input_ids, 
            input_embeds=input_embeds, 
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            inference_params=inference_params, 
            # **mixer_kwargs
            )
        
        block_hidden_states = model_output.block_hidden_states
        pooler_output = self.pooler(block_hidden_states)
        logits = self.classifier(self.dropout(pooler_output))

        reshaped_logits = logits.view(-1, num_choices)

        loss = None
        if labels is not None:
            # move labels to correct device to enable model parallelism
            # labels = labels.to(logits.device)
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(reshaped_logits, labels)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                model_output.all_router_logits if return_dict else model_output[-1],
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask, # attention_mask is None, as we DID NOT pad in the training data.
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)  # make sure to reside in the same device

        if not return_dict:
            output = (logits, model_output.last_hidden_state, model_output.all_hidden_states, model_output.all_router_logits)
            if output_router_logits:
                output = (aux_loss,) + output
            return ((loss,) + output) if loss is not None else output
        
        return GenoMixMultipleChoiceOutput(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            last_hidden_state=model_output.last_hidden_state,
            pool_hidden_states=pooler_output,
            hidden_states=model_output.all_hidden_states,
            router_logits=model_output.all_router_logits,
        )
    
    