#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		genomix_moe.py
@Time    :   	2024/11/27 13:20:38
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

@Desc    :   	 MoE model for GenoMix

"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .genomix_pooling import GatedMLP

# from transformers import JambaModel


# Adapted from transformers.models.mixtral.modeling_mixtral.MixtralSparseMoeBlock with Mistral->GenoMix
# L850 in modeling_jamba.py
class GenoMixSparseMoeBlock(nn.Module):
    """
    This implementation is
    strictly equivalent to standard MoE with full capacity (no
    dropped tokens). It's faster since it formulates MoE operations
    in terms of block-sparse operations to accommodate imbalanced
    assignments of tokens to experts, whereas standard MoE either
    (1) drop tokens at the cost of reduced performance or (2) set
    capacity factor to number of experts and thus waste computation
    and memory on padding.
    """

    def __init__(
            self, 
            d_model, 
            moe_d_intermediate = 256 * 2, 
            moe_num_experts = 4, 
            moe_num_experts_per_tok = 2, 
            device=None, 
            dtype=None
        ):

        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.hidden_dim = d_model
        self.ffn_dim = moe_d_intermediate
        self.num_experts = moe_num_experts 
        self.top_k = moe_num_experts_per_tok

        self.router = nn.Linear(self.hidden_dim, self.num_experts, bias=False, **factory_kwargs)
        # we now use the GatedMLP instead of the GenoMixMoEMLP
        # self.experts = nn.ModuleList([GenoMixMoEMLP(config) for _ in range(self.num_experts)])
        self.experts = nn.ModuleList(
            [GatedMLP(
                in_features=self.hidden_dim,
                hidden_features=self.ffn_dim,
                out_features=self.hidden_dim, 
                **factory_kwargs, 
            ) for _ in range(self.num_experts)]
        )

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size, sequence_length, hidden_dim = hidden_states.shape

        hidden_states = hidden_states.view(-1, hidden_dim)
        # router_logits: (batch * sequence_length, n_experts)
        router_logits = self.router(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )

        # One hot encode the selected experts to create an expert mask
        # this will be used to easily index which expert is going to be sollicitated
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        # Loop over all available experts in the model and perform the computation on each expert
        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])

            if top_x.shape[0] == 0:
                continue

            # Index the correct hidden states and compute the expert hidden state for
            # the current expert. We need to make sure to multiply the output hidden
            # states by `routing_weights` on the corresponding tokens (top-1 and top-2)
            current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]

            # However `index_add_` only support torch tensors for indexing so we'll use
            # the `top_x` tensor here.
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits

