#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		genomix_pooling.py
@Time    :   	2024/12/31 11:22:34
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

@Desc    :   	 pooling layers for GenoMix, including pooling, attention pooling, etc.

"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# copied from mamba_ssm.modules.mlp import GatedMLP
class GatedMLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        activation=F.silu,
        bias=False,
        multiple_of=128,
        # dropout=0.1,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        out_features = out_features if out_features is not None else in_features
        hidden_features = (
            hidden_features if hidden_features is not None else int(8 * in_features / 3)
        )
        hidden_features = (hidden_features + multiple_of - 1) // multiple_of * multiple_of

        # self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(in_features, 2 * hidden_features, bias=bias, **factory_kwargs)
        self.activation = activation
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias, **factory_kwargs)

    def forward(self, x):

        # x = self.dropout(x)
        y = self.fc1(x)
        y, gate = y.chunk(2, dim=-1)
        y = y * self.activation(gate)
        y = self.fc2(y)
        
        return y

# Adpated from transformers.models.mistral.modeling_mistral.MistralMLP with Mistral-> GenoMixMoE
# reference: JamabMLP,JambaModel in modeling_jamba.py
class GenoMixMLP(nn.Module):
    def __init__(
        self, 
        in_features: int,
        hidden_features=None,
        out_features = None ,
        bias: bool = False, 
        act = F.silu,
        multiple_of=128,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        out_features = out_features if out_features is not None else in_features

        hidden_features = (
            hidden_features if hidden_features is not None else int(8 * in_features / 3)
        )
        hidden_features = (hidden_features + multiple_of - 1) // multiple_of * multiple_of

        self.gate_proj = nn.Linear(in_features, hidden_features, bias=bias, **factory_kwargs)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=bias, **factory_kwargs)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=bias, **factory_kwargs)
        self.act_fn = act

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))
    

# Adpated from transformers.models.mistral.modeling_mistral.MistralMLP with Mistral-> GenoMixMoE
# reference: JamabMLP,JambaModel in modeling_jamba.py
class GenoMixMLPHead(nn.Module):
    def __init__(
        self, 
        in_features: int,
        hidden_features=None,
        out_features = None ,
        bias: bool = False, 
        act = F.silu,
        multiple_of=128,
        dropout=0.1,
        device=None,
        dtype=None,
    ):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        out_features = out_features if out_features is not None else in_features

        hidden_features = (
            hidden_features if hidden_features is not None else int(8 * in_features / 3)
        )
        hidden_features = (hidden_features + multiple_of - 1) // multiple_of * multiple_of

        self.gate_proj = nn.Linear(in_features, hidden_features, bias=bias, **factory_kwargs)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=bias, **factory_kwargs)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=bias, **factory_kwargs)
        self.act_fn = act

        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_state):
        x = self.act_fn(self.gate_proj(hidden_state))
        y = self.up_proj(hidden_state)
        return self.down_proj(self.dropout(F.relu(x * y)))


class WeightedAvgPooling(nn.Module):
    def __init__(
        self, 
        d_model,
        device=None,
        dtype=None
    ) -> None:

        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        self.weights = nn.Parameter(torch.randn(d_model, **factory_kwargs))

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        attn_scores = torch.einsum('bij,j->bi', x, self.weights)    # attn_scores: (batch_size, seq_len)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        weighted_sum = torch.einsum("bij,bi->bj", x, attn_weights)  # weighted_sum: (batch_size, d_model)
        return weighted_sum


class HiddenStatesPooling(nn.Module):
    def __init__(
        self, 
        pool_strategy: str='adaptive',              #  'last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted'
        pool_output_seq_len: Optional[int]=1,
        d_model: Optional[int]=None,
        device=None,
        dtype=None,
    ):
        """ Obtain the `pooling_seq_len` embedding vectors from the input embedding
        metrix using the given `mode`.

        input embedding metrix: x, with shape (batch_size, seq_len, d_model)
            e.g, embedding metrix for single cell: (batch_size, num_cells, d_model) 

        Parameters
        ----------
        d_model : int
            dimension of embedding
        pooling_seq_len : int, optional
            the length of output sequence, by default 1
        pooling_mode : str, optional
            the strategy to grab `pooling_seq_len` embedding vectors, by default 'avg'.
                `first`: grab the first `pooling_seq_len` embedding vectors,
                `last`:  grab the last `pooling_seq_len` embedding vectors,
                `weighted`: grab the weighted sum of the entire embedding metrix,
                    NOTE: `weighted` or `avg` only return one weighted sum embedding vector. (ie., `pooling_seq_len=1`)
                `mean`: grab the cummulative mean of embedding metrix,
                `adaptive`: grab the `pooling_seq_len` embedding vectors using adaptive average pooling.

        device : _type_, optional
            _description_, by default None
        dtype : _type_, optional
            _description_, by default None
        """
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        self.pooling_seq_len = pool_output_seq_len
        self.pooling_mode = pool_strategy

        self.ada_pool = nn.AdaptiveAvgPool1d(pool_output_seq_len)

        if self.pooling_mode == 'weighted' and d_model is not None:
            assert pool_output_seq_len == 1, "weighted mode only return one weighted sum embedding vector"
            self.weight_pool = WeightedAvgPooling(d_model=d_model, **factory_kwargs)

    def forward(self, x):

        squenze = False
        if len(x.size()) != 3 :
            x = x.unsqueeze(0)  # x: (batch_size, seq_len, d_model)
            squenze=True
        
        # adapted from HyenaDNA SequenceDecoder
        if self.pooling_mode == "first":
            retrive = lambda x: x[..., :self.pooling_seq_len, :]
        elif self.pooling_mode == "last":
            retrive = lambda x: x[..., -self.pooling_seq_len:, :]
        elif self.pooling_mode == 'mean':
            retrive = lambda x: (
                torch.cumsum(x, dim=-2)
                / torch.arange(
                    1, 1 + x.size(-2), device=x.device, dtype=x.dtype
                ).unsqueeze(-1)
            )[..., -self.pooling_seq_len:, :]
        elif self.pooling_mode == 'adaptive':
            retrive = lambda x: rearrange(
            self.ada_pool(rearrange(x, 'b l d -> b d l').contiguous()),  # https://github.com/pytorch/pytorch/issues/70701#issuecomment-1167789138
            'b d l-> b l d'
        )
        elif self.pooling_mode == 'weighted':
            retrive = lambda x: self.weight_pool(x).unsqueeze(-2)
        elif self.pooling_mode == 'max':
            retrive = lambda x: torch.max(x, dim=-2, keepdim=True).values
        elif self.pooling_mode == 'sum':
            retrive = lambda x: torch.sum(x, dim=-2, keepdim=True)
        else:
            raise NotImplementedError("mode must be ['last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted']")
        
        x = retrive(x)

        if squenze:
            x = x.squeeze(0)
        return x
