#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		genomix_config.py
@Time    :   	2024/11/29 17:23:27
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

Adapted from 
https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py


Mamba2 slower than mamba1:
https://github.com/state-spaces/mamba/issues/355


Mamba2 has only been tested with dim_model multiples of 512.
https://github.com/state-spaces/mamba/issues/347

"""

from dataclasses import dataclass, field
import os
import logging
from typing import Any, Optional, Tuple, Union
from transformers import PretrainedConfig
from peft import LoraConfig

logger = logging.getLogger(__name__)

@dataclass
class _GenoMixBaseConfig:

    def to_dict(self):
        return self.__dict__

@dataclass
class GenoMixMamba2SSMConfig(_GenoMixBaseConfig):
    d_state: int = 64          # SSM state expansion factor, (`N` in [1] Algorithm 2), typically 64 or 128 
    headdim: int = 32          # must d_model/headdim%8==0, default 64 in mamba2，should be small

    d_conv: int = 4            # default 4 in mamba2, kernel size of conv1d in SSM, no need to change

    # init for conv layer, no need to change
    # nn.init.uniform_(self.conv1d.weight, -self.conv_init, self.conv_init)
    conv_init: Optional[float] = field(default=None)          
    expand: int = 2            # default 2 in mamba2, no need to change
    
    # https://github.com/state-spaces/mamba/issues/360
    # self.d_ssm % self.headdim == 0
    # if d_ssm is None, d_ssm = d_model * expand
    d_ssm: Optional[int] = field(default=None)  # the dimension of D matrix, if None, we only apply SSM on this dimensions, the rest uses gated          

    ngroups: int = 1           # default 1 in mamba2, no need to change
    A_init_range: Optional[Tuple] = field(default=(1, 16))     # default (1, 16) in mamba2, no need to change
    D_has_hdim: bool = False   # default False in mamba2, no need to change
    rmsnorm: bool = True       # default True in mamba2, no need to change
    norm_before_gate: bool = False  # default False in mamba2, no need to change
    dt_min: float = 0.001      # dt: delta time, (ie., time step), default 0.001 in mamba2, no need to change
    dt_max: float = 0.1        # default 0.1 in mamba2, no need to change
    dt_init_floor: float = 1e-4  # default 1e-4 in mamba2, no need to change
    dt_limit: Optional[Tuple] = field(default=(0.0, float("inf")))    # default (0.0, float("inf")) in mamba2, no need to change
    bias: bool = False         # default False in mamba2, no need to change
    conv_bias: bool = True     # default True in mamba2, no need to change
    
    # Fused kernel and sharding options
    # explained: https://github.com/state-spaces/mamba/issues/449
    chunk_size: int = 256          # default 256 in mamba2, no need to change
    use_mem_eff_path: bool = True  # default True in mamba2, no need to change
    # default None in mamba2, no need to change
    process_group: Optional[Any] = field(default=None)    # used for distributed training, like world_size and rank       
    sequence_parallel: bool = True # default True in mamba2, no need to change

@dataclass
class GenoMixAttnConfig(_GenoMixBaseConfig):
    num_heads: int = 8
    # see https://github.com/lucidrains/RETRO-pytorch/blob/main/retro_pytorch/retro_pytorch.py
    rotary_emb_dim: int = 32    # rotary_emb_dim = min(dim_head, MIN_DIM_HEAD), where MIN_DIM_HEAD = 32 

    # If None, use embed_dim // num_heads, no need to change, where embed_dim = d_model, eg., 256
    head_dim: Optional[int] = field(default=None)            
    
    d_conv: int = 4             # if > 0, use nn.Conv1d in MHA, no need to change
    out_proj_bias: bool = False
    qkv_proj_bias: bool = False


@dataclass
class GenoMixMoEConfig(_GenoMixBaseConfig):
    moe_num_experts: int = 8
    moe_num_experts_per_tok: int = 4
    moe_d_intermediate: int = 256*2


@dataclass
class GenoMixLongTermConfig(_GenoMixBaseConfig):
    lt_conv_sampling_rate: int = 64                     # sampling rate in conv1d, also is kernel_size and stride
    lt_conv_groups: int = 1                             # groups of the conv1d, 1 or d_model
    lt_conv_bias: bool = True                           # default True, no need to change
    lt_conv_dilation: int = 1                           # default 1, no need to change
    lt_init_encoder_d_intermediate: int = 0             # default 0,
    lt_conv_ds_kernel_size: int = 0

@dataclass
class GenoMixMamba2BiDirectionalConfig(_GenoMixBaseConfig):
    bidirectional: bool = False
    bidirectional_strategy: str = "add" # "concat", "add" or "ewmul"
    bidirectional_weight_tie: bool = True


@dataclass
class GenoMixInputEmbeddingConfig(_GenoMixBaseConfig):
    use_tabular_embedding: bool = False
    fusion_type: str = "add"


@dataclass
class GenoMixMamba2InitializerConfig(_GenoMixBaseConfig):
    initializer_range: float = 0.1
    rescale_prenorm_residual: bool = True


@dataclass
class GenoMixDwonstreamingTaskConfig(_GenoMixBaseConfig):
    hidden_dropout_prob: float = 0.1
    num_labels: dict = field(default_factory=dict)
    # 'last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted'
    pool_strategy: str = "mean"                                 # for sequence classification pooling strategy
    pool_output_seq_len: int = 1                                # for sequence classification pooling output sequence length
    sequence_problem_type: str = "token_classification"  # single_label_classification | multi_label_classification  | regression | token_classification


class GenoMixConfig(PretrainedConfig):
    model_type = "genomix-mamba2"

    def __init__(
        self,
        vocab_size: int = 16,
        d_model: int = 256,
        d_intermediate: int=256*3,                  # MLP hidden size
        # mlp_attn_only: bool = True,               # If d_intermediate > 0 and mlp_attn_only == True, use GatedMLP(feedforward) layer only when there is a attention layer
        n_layers: int=16,                           # core layers

        enable_long_term: bool = True,
        lt_pre_n_layers: int = 1,                   # the number of layers before long term layer
        lt_post_n_layers: int = 1,                  # the number of layers after long term layer

        pad_token_id=2,                             # pad_token_id=eos_token_id
        bos_token_id=0,                             # NOTE: we don't use bos_token_id in our token encoder, this implementation is the same as GPT2
        eos_token_id=2,

        attn_layer_idx=[],
        ffn_enable_layer_idx=[],
        moe_layer_idx=[],

        router_aux_loss_coef = 0.001,               # the coefficient for router aux loss, by default 0.001

        output_hidden_states: bool = False,         # whether to output all layers' hidden states, by default False 
        output_router_logits: bool = False,         # whether to output all MoE layers' router logits, by default False

        pad_vocab_size_multiple: int = 8,           # for falsh attention, no need to change

        is_causal: bool = True,                        # causal model or masked model

        # for float value embedding
        input_embedding_cfg={
            "use_tabular_embedding": False, 
            "fusion_type": "add",
        },

        bidirectional_cfg={
            "bidirectional": False,
            "bidirectional_strategy": "add", # "concat", "add" or "ewmul"
            "bidirectional_weight_tie": True,
        },

        long_term_cfg={
            "lt_conv_sampling_rate": 64,                        # sampling rate in conv1d, also is kernel_size and stride
            "lt_conv_groups": 1,                                # groups of the conv1d, 1 or d_model
            "lt_init_encoder_d_intermediate": 0,                # default 0,
            "lt_conv_bias": True,                               # default True, no need to change
            "lt_conv_dilation": 1,                              # default 1, no need to change
            "lt_conv_ds_kernel_size": 0,
        },

        # Mamba2 block config
        ssm_cfg={ 
            "d_state": 64,          # SSM state expansion factor, (`N` in [1] Algorithm 2), typically 64 or 128 
            # https://github.com/state-spaces/mamba/issues/439
            "headdim": 32,          # must d_model/headdim%8==0, default 64 in mamba2，should be small

            "d_conv": 4,            # default 4 in mamba2, no need to change
            "conv_init": None,      # init for conv layer, no need to change
            "expand": 2,            # default 2 in mamba2, no need to change
            # https://github.com/state-spaces/mamba/issues/360
            # self.d_ssm % self.headdim == 0
            # if d_ssm is None, d_ssm = d_model * expand
            "d_ssm": None,          # the dimension of D matrix, if None, we only apply SSM on this dimensions, the rest uses gated
            "ngroups": 1,           # Number of groups for group normalization, default 1 in mamba2, no need to change
            "A_init_range": (1, 16),# default (1, 16) in mamba2, no need to change
            "D_has_hdim": False,    # default False in mamba2, no need to change
            "rmsnorm": True,        # default True in mamba2, no need to change
            "norm_before_gate": False,  # default False in mamba2, no need to change
            "dt_min": 0.001,        # dt: delta time, (ie., time step), default 0.001 in mamba2, no need to change
            "dt_max": 0.1,          # default 0.1 in mamba2, no need to change
            "dt_init_floor": 1e-4,  # default 1e-4 in mamba2, no need to change
            "dt_limit": (0.0, float("inf")),    # default (0.0, float("inf")) in mamba2, no need to change
            "bias": False,          # default False in mamba2, no need to change  
            "conv_bias": True,      # default True in mamba2, no need to change
            
            # Fused kernel and sharding options
            # https://github.com/state-spaces/mamba/issues/449
            "chunk_size": 256,          # default 256 in mamba2, no need to change
            "use_mem_eff_path": True,   # default True in mamba2, no need to change
            "process_group": None,      # default None in mamba2, no need to change
            "sequence_parallel": True,  # default True in mamba2, no need to change
        },

        # Attention config
        # see: https://huggingface.co/state-spaces/mamba2attn-2.7b/blob/main/config.json
        attn_cfg={
            "num_heads": 8,
            "rotary_emb_dim": 32,           # rotary_emb_dim = min(dim_head, MIN_DIM_HEAD)  
            # "causal": True, 
            "head_dim": None,               # If None, use embed_dim // num_heads, no need to change
            
            "d_conv": 4,                    # if > 0, use nn.Conv1d in MHA, no need to change
            "out_proj_bias": False,         # no need to change
            "qkv_proj_bias": False,         # no neeed to change
               
        },

        moe_cfg={
            "moe_num_experts": 8,
            "moe_num_experts_per_tok": 4,
            "moe_d_intermediate": 256*2,
        },

        initializer_cfg={
            "initializer_range": 0.1,           # default 0.2 in mamba2, no need to change
            "rescale_prenorm_residual": True,  # default False in mamba2, no need to change
        },

        downstreaming_task_cfg={
            "hidden_dropout_prob": 0.1,
            "num_labels": {'snp_classifier': 2, 'pathogenic_classifier': 3},
            # 'last' | 'first' | 'mean' | 'max' | 'sum' | 'adaptive' | 'weighted'
            "pool_strategy": "mean",                                 # for sequence classification pooling strategy
            "pool_output_seq_len": 1,                                # for sequence classification pooling output sequence length
            "sequence_problem_type": "single_label_classification",  # single_label_classification | multi_label_classification  | regression
        },

        return_dict: bool = True,           
        
        # for computation improvement
        residual_in_fp32: bool = True,      # default True in mamba2, no need to change
        fused_add_norm: bool = True,        # default True in mamba2, no need to change
        # activation: str = "silu",         # default "silu" in mamba2, no need to change

        # only for mixer
        rms_norm: bool = True,              # default True in mamba2, no need to change
        norm_epsilon: float = 1e-5,         # default 1e-5 in mamba2, no need to change

        tie_word_embeddings: bool = True,   # default True in mamba2, no need to change
        **kwargs
    ):
        """_summary_

        Parameters
        ----------
        vocab_size : int, optional
            the size of vocabulary, by default 16

        d_model : int, optional
            the dimension of input embedding, by default 256

        d_intermediate : int, optional
            the hidden size of MLP (GatedMLP) or MoE, by default 0
            - If 0, no MLP is used

        n_layers : int, optional
            the number of Mamba2 blocks in core layers, by default 32

        enable_long_term : bool, optional
            whether to enable long term layer, by default True

        lt_pre_n_layers : int, optional
            the number of layers before long term layer, by default 1

        lt_post_n_layers : int, optional
            the number of layers after long term layer, by default 1

        pad_token_id : int, optional
            the token id for padding, by default 2
            equal to eos_token_id
        
        bos_token_id : int, optional
            the token id for begin of sentence, by default 0

        eos_token_id : int, optional
            the token id for end of sentence, by default 2
        
        attn_layer_idx : list, optional
            the index of layers in the Mamba2 block (ie., backbone) that use MHA, by default []
            - If [], all layers use Mamba2 layer 
        
        ffn_enable_layer_idx : list, optional
            the index of layers in Mamba2 blocks that use GatedMLP, by default []
            - If [], No layers use GatedMLP as feedforward layer.

        moe_layer_idx : list, optional
            the index of layers in Mamba2 blocks that use MoE, by default []
        
        router_aux_loss_coef : float, optional
            the coefficient for router aux loss, by default 0.001
        
        output_hidden_states : bool, optional
            whether to output all layers' hidden states, by default False
        
        output_router_logits : bool, optional
            whether to output all MoE layers' router logits, by default False

        pad_vocab_size_multiple : int, optional
            the multiple of pad_vocab_size, by default 8, or 16
            see https://huggingface.co/state-spaces/mamba2-130m/blob/main/config.json
        
        is_causal : bool, optional
            causal model or masked model, by default True
            
        input_embedding_cfg : dict, optional
            by default 
            {
                "use_tabular_embedding": False, 
                "fusion_type": "add",
            }
        bidirectional_cfg : dict, optional
            by default
            {
                "bidirectional": False,
                "bidirectional_strategy": "add", # "concat", "add" or "ewmul"
            }
        
        long_term_cfg : dict, optional
            by default
            {
                "enable_long_term": False,              # default False
                "lt_conv_sampling_rate": 64,            # sampling rate in conv1d, also is kernel_size and stride
                "lt_conv_groups": 1,                    # groups of the conv1d, 1 or d_model
                "lt_init_encoder_d_intermediate": 0,
                "lt_conv_bias": True,                   # default True, no need to change
                "lt_conv_dilation": 1,                  # default 1, no need to change
            }

        ssm_cfg : dict, optional
            the parameters for Mamba2 layer, by default
            {
                 "d_state": 64,          # SSM state expansion factor, (`N` in [1] Algorithm 2), typically 64 or 128 
                # https://github.com/state-spaces/mamba/issues/439
                "headdim": 64,          # must d_model/headdim%8==0, default 64 in mamba2, should be small

                "d_conv": 4,            # default 4 in mamba2, no need to change
                "conv_init": None,      # init for conv layer, no need to change
                "expand": 2,            # default 2 in mamba2, no need to change
                # https://github.com/state-spaces/mamba/issues/360
                # self.d_ssm % self.headdim == 0
                "d_ssm": None,          # the dimension of D matrix, if None, we only apply SSM on this dimensions, the rest uses gated
                "ngroups": 1,           # default 1 in mamba2, no need to change
                "A_init_range": (1, 16),# default (1, 16) in mamba2, no need to change
                "D_has_hdim": False,    # default False in mamba2, no need to change
                "rmsnorm": True,        # default True in mamba2, no need to change
                "norm_before_gate": False,  # default False in mamba2, no need to change
                "dt_min": 0.001,        # dt: delta time, (ie., time step), default 0.001 in mamba2, no need to change
                "dt_max": 0.1,          # default 0.1 in mamba2, no need to change
                "dt_init_floor": 1e-4,  # default 1e-4 in mamba2, no need to change
                "dt_limit": (0.0, float("inf")),    # default (0.0, float("inf")) in mamba2, no need to change
                "bias": False,          # default False in mamba2, no need to change  
                "conv_bias": True,      # default True in mamba2, no need to change
                # Fused kernel and sharding options
                # https://github.com/state-spaces/mamba/issues/449
                "chunk_size": 256,          # default 256 in mamba2, no need to change
                "use_mem_eff_path": True,   # default True in mamba2, no need to change
                "process_group": None,      # default None in mamba2, no need to change
                "sequence_parallel": True,  # default True in mamba2, no need to change
            }
            
        attn_cfg : dict, optional
            the parameters for attention layer, by default 
            { 
                "num_heads": 8, 
                "rotary_emb_dim": 32,           # rotary_emb_dim = min(dim_head, MIN_DIM_HEAD) 
                "head_dim": None,               # If None, use embed_dim // num_heads, no need to change  
                "d_conv": 4,                    # if > 0, use nn.Conv1d in MHA, no need to change 
                "out_proj_bias": False,         # no need to change 
                "qkv_proj_bias": False,         # no neeed to change  
            }
            
        moe_cfg : dict, optional
            the parameters for MoE layer, by default
            {
                "moe_num_experts": 8,
                "moe_num_experts_per_tok": 4,
                "moe_d_intermediate": 256*2,
            }

        initializer_cfg : dict, optional
            the parameters for model initialization, by default 
            { 
                "initializer_range": 0.1,           # default 0.2 in mamba2, no need to change 
                "rescale_prenorm_residual": False,  # default False in mamba2, no need to change 
            }

        downstreaming_task_cfg : dict, optional
            the parameters for downstreaming task, by default 
            {
                "hidden_dropout_prob": 0.1,
                "num_labels": {'snp_classifier': 2, 'pathogenic_classifier': 3},
                "pool_strategy": "mean",                                 # for sequence classification pooling strategy
                "pool_output_seq_len": 1,                                # for sequence classification pooling output sequence length
                "sequence_problem_type": "token_classification",
            }

        residual_in_fp32 : bool, optional
            the type of residual in float point 32, by default True

        fused_add_norm : bool, optional
            add + norm then mixer, only for performance improvemant, by default True

        rms_norm : bool, optional
            If using the RMSNorm, by default True

        norm_epsilon : float, optional
            norm epsilon, by default 1e-5

        tie_word_embeddings : bool, optional
            If tie word embeddings, by default True

        """
        super().__init__(**kwargs)

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_intermediate = d_intermediate
        # self.mlp_attn_only = mlp_attn_only
        self.n_layers = n_layers

        self.enable_long_term = enable_long_term
        self.lt_pre_n_layers = lt_pre_n_layers
        self.lt_post_n_layers = lt_post_n_layers

        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        self.attn_layer_idx = attn_layer_idx
        self.ffn_enable_layer_idx = ffn_enable_layer_idx
        self.moe_layer_idx = moe_layer_idx

        self.router_aux_loss_coef = router_aux_loss_coef

        self.output_hidden_states = output_hidden_states
        self.output_router_logits = output_router_logits

        self.pad_vocab_size_multiple = pad_vocab_size_multiple

        self.is_causal = is_causal

        self.input_embedding_cfg = input_embedding_cfg
        self.bidirectional_cfg = bidirectional_cfg
        self.long_term_cfg = long_term_cfg
    
        self.ssm_cfg = ssm_cfg
        self.attn_cfg = attn_cfg
        self.moe_cfg = moe_cfg
        self.initializer_cfg = initializer_cfg
        self.downstreaming_task_cfg = downstreaming_task_cfg

        self.return_dict = return_dict

        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm

        self.rms_norm = rms_norm
        self.norm_epsilon = norm_epsilon

        self.tie_word_embeddings = tie_word_embeddings

    # def save_pretrained(self, save_directory: Union[str, os.PathLike], push_to_hub: bool = False, **kwargs):
    #     os.makedirs(save_directory, exist_ok=True)
    #     if push_to_hub:
    #         commit_message = kwargs.pop("commit_message", None)
    #         repo_id = kwargs.pop("repo_id", save_directory.split(os.path.sep)[-1])
    #         repo_id = self._create_repo(repo_id, **kwargs)
    #         files_timestamps = self._get_files_timestamps(save_directory)

    #     # If we save using the predefined names, we can load using `from_pretrained`
    #     output_config_file = os.path.join(save_directory, "config.json")

    #     self.to_json_file(output_config_file, use_diff=True)
    #     logger.info(f"Configuration saved in {output_config_file}")

    #     if push_to_hub:
    #         self._upload_modified_files(
    #             save_directory,
    #             repo_id,
    #             files_timestamps,
    #             commit_message=commit_message,
    #             token=kwargs.get("token"),
    #         )


# class GenoMixPeftTokenClassificationConfig(PretrainedConfig):
#     """
#     Genomix PEFT config for the model, including base config and PEFT params.


#     """
#     model_type = "genomix_peft_token_cls"  

#     def __init__(
#         self, 
#         peft_config={
#             'r': 8, 
#             'lora_alpha': 32,
#             'lora_dropout':0.1,
#             'target_modules': ["in_proj", "out_proj"],
#             'modules_to_save':['snp_classifier','pathogenic_classifier']
#         }, 
#         num_labels={
#             'snp_classifier': 2,
#             'pathogenic_classifier': 3
#         }, 
#         # class_weights = {
#         #     'loss_type': 'focal_loss', # or 'bce_loss'
#         #     'fl_alpha': {
#         #         'snp': [0.01, 0.99],
#         #         'pathogenic': [0.19, 0.32, 0.48]
#         #     }, # can be a list [fl_alpha_neg, fl_alpha_pos]
#         #     'fl_gamma':2.0,
#         #     "fl_reduction": 'mean', 
#         #     'bce_pos_weight':{
#         #         'snp': [0.01, 0.99],
#         #         'pathogenic': [0.19, 0.32, 0.48]
#         #     },
#         # },
#         **kwargs
#     ):
#         super().__init__(**kwargs)
#         # Base model config: should be a string pretrained name 
#         self.base_model_name_or_config = base_model_name_or_config
#         # PEFT config (stored as a dict for serialization)
#         self.peft_config = peft_config 

#         self.num_labels = num_labels
#         # self.classifier_loss_kw=classifier_loss_kw

