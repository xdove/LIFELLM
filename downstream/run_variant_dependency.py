
import logging
import warnings
import math
from pathlib import Path
import pandas as pd
import sys
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union
#from transformers import Trainer
import math
import torch.nn as nn
from transformers.optimization import get_scheduler
#from datasets import load_metric
import torch.nn.functional as F
import copy
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import copy
import torch
import datasets
import evaluate
import transformers
import csv
from datasets import load_dataset, IterableDatasetDict, load_from_disk, concatenate_datasets, Dataset
from transformers import (
    HfArgumentParser,
    EvalPrediction,
    EarlyStoppingCallback,
    set_seed,
    MambaConfig
)
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix, accuracy_score
from transformers import DataCollatorForLanguageModeling
from transformers.utils import check_min_version
from transformers.trainer_utils import get_last_checkpoint
from typing import Optional
import torch
import torch.nn as nn
#from transformers import MambaForCausalLM, PreTrainedModel, MambaConfig
#from peft import get_peft_model, LoraConfig
#from sklearn.metrics import roc_auc_score, f1_score
from torch.utils.data import DataLoader
from scipy import spatial
sys.path.append(
    str(Path(__file__).resolve().parents[1]) #
) 

sys.path.append('..')

from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from genomix.models.genomix_modeling import (GenoMixForCausalLM, GenoMixForMaskedLM)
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
from downstream.finetune_tools.Model_from_Genomix import GenomixPeftCLNSIG,GenomixClassifictHeadCLNSIG,GenomixPeftAF,GenomixClassifictHeadAF,GenomixPeftCLNSIGTwo,GenomixPeftAFClass
from peft import get_peft_model, LoraConfig, PeftModel
check_min_version("4.39.3")
logger = logging.getLogger(__name__)
print(torch.version.cuda)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(torch.cuda.is_available())

debug = False

parser = HfArgumentParser((
    GenoMixTrainingConfig,
))
chroms = ['chr1','chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10','chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20','chr21','chr22','chrX','chrY','chrM']
import pysam
from Bio import SeqIO
import copy
def filter_func(char: str) -> str:
    """
    Transforms any letter different from a base nucleotide into an 'N'.

    Parameters
    ----------
    char : str
        input char in upper.

    Returns
    -------
    str
        output char after being transformed.
    """

    if char in {'A', 'T', 'C', 'G'}:
        return char
    else:
        return 'N'


def clean_sequence(seq: str) -> str:
    seq = seq.upper()
    seq = map(filter_func, seq)
    seq = ''.join(list(seq))
    return seq

def complement_token(seq):
    """返回序列的互补序列"""
    complement_dict = {0: 3, 3: 0, 1: 2, 2: 1, 4: 4, 8: 8}
    complement = [complement_dict[base] for base in seq]
    return list(reversed(complement))

training_args, = parser.parse_args_into_dataclasses()

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

if training_args.should_log:
    # The default of training_args.log_level is passive, 
    # so we set log level at info here to have that default.
    transformers.utils.logging.set_verbosity_info()
log_level = training_args.get_process_log_level() # log_level = 20
logger.setLevel(log_level)
datasets.utils.logging.set_verbosity(log_level)
transformers.utils.logging.set_verbosity(log_level)
transformers.utils.logging.enable_default_handler()
transformers.utils.logging.enable_explicit_format()

# Log on each process the small summary:
logger.warning(
    f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
    + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
)
#CLNSIG ={'Benign':0,'Likely_benign':0,'Benign/Likely_benign':0,'Pathogenic':1,'Likely_pathogenic':1,'Pathogenic/Likely_pathogenic/Pathogenic':1,'Affects':1,'drug_response':1,'Pathogenic/Likely_pathogenic':1,'confers_sensitivity':1,'association':-1,'Conflicting':-1,'Uncertain_significance':-1,'Conflicting_interpretations':-1,'not_provided':-1,'Conflicting_classifications_of_pathogenicity':-1,'no_classifications_from_unflagged_records':-1,'Uncertain_significance|drug_response':1,'protective':1,'risk_factor':1,'':-1,'other':-1,'no_classification_for_the_single_variant':-1}
CLNSIG = {'Uncertain_significance':2, 'Likely_benign':0, 'Benign':0, 'Conflicting_classifications_of_pathogenicity':2, 'Benign/Likely_benign':0, 'Pathogenic':1, 'Likely_pathogenic':1, 'Pathogenic/Likely_pathogenic':1, 'not_provided':2, 'risk_factor':1, 'Affects':2, 'no_classification_for_the_single_variant':2, 'association':2, 'Benign|other':0, 'Pathogenic|risk_factor':1, 'Benign/Likely_benign|other':0, 'drug_response':2, 'Conflicting_classifications_of_pathogenicity|association':2, 'Benign|association':0, 'Uncertain_risk_allele':2, 'Conflicting_classifications_of_pathogenicity|other':2, 'other':2, 'Uncertain_significance|risk_factor':1, 'Likely_pathogenic|risk_factor':1, 'Likely_benign|association':2, 'no_classifications_from_unflagged_records':2, 'Likely_risk_allele':1, 'Pathogenic/Likely_pathogenic/Pathogenic':1, 'Pathogenic/Likely_pathogenic|other':1, 'Benign|drug_response':0, 'protective':2, 'Pathogenic/Likely_pathogenic|risk_factor':1, 'Conflicting_classifications_of_pathogenicity|risk_factor':1, 'Uncertain_significance/Uncertain_risk_allele':2, 'Pathogenic|association|protective':1, 'protective|risk_factor':1, 'Benign|protective':2, 'Benign|risk_factor':2, 'Benign/Likely_benign|other|risk_factor':2, 'Benign/Likely_benign|association':0, 'Benign|Affects|association|other':2, 'Pathogenic|protective':1, 'Conflicting_classifications_of_pathogenicity|drug_response|other':2, 'Conflicting_classifications_of_pathogenicity|drug_response':2, 'Pathogenic|other':1, 'Likely_pathogenic|other':1, 'Conflicting_classifications_of_pathogenicity|protective':2, 'Likely_pathogenic/Likely_risk_allele':1, 'association_not_found':2, 'Likely_benign|Affects|association':2, 'Uncertain_significance|association':2, 'Pathogenic/Likely_pathogenic/Likely_risk_allele':1, 'Uncertain_significance|other':2, 'Likely_benign|other':0, 'Conflicting_classifications_of_pathogenicity|association|risk_factor':1, 'Pathogenic|association':1, 'Benign/Likely_benign|risk_factor':2, 'Likely_benign|drug_response':2, 'Pathogenic/Pathogenic':1, 'Pathogenic/Likely_risk_allele|risk_factor':1, 'drug_response|risk_factor':1, 'Uncertain_significance|drug_response':2, 'other|risk_factor':1, 'Likely_pathogenic|drug_response':1, 'Pathogenic|drug_response':1, 'Likely_pathogenic|Affects':1, 'Uncertain_significance|Affects':2, 'association|drug_response|risk_factor':1, 'Pathogenic|Affects':1, 'Affects|risk_factor':1, 'confers_sensitivity':1, 'Likely_pathogenic|association':1, 'Benign|Affects':2, 'Likely_benign|protective':2, 'Uncertain_risk_allele|risk_factor':1, 'Pathogenic/Likely_risk_allele':1, 'Likely_benign|drug_response|other':0, 'Benign/Likely_benign|drug_response':0, 'Benign/Likely_benign|drug_response|other':0, 'drug_response|other':2, 'Pathogenic|confers_sensitivity':1, 'Conflicting_classifications_of_pathogenicity|Affects':0, 'Likely_benign|risk_factor':2, 'association|risk_factor':1, 'Pathogenic/Likely_pathogenic|association':1, 'Benign|confers_sensitivity':2, 'Conflicting_classifications_of_pathogenicity|other|risk_factor':1, 'confers_sensitivity|other':1,'':2,'Likely_pathogenic|protective':1}
# Set seed before initializing model.
set_seed(training_args.seed)
with training_args.main_process_first(desc="dataset map tokenization"):
        tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = 80,#training_args.model_input_max_len,
        add_bos_token = False,
        add_eos_token = False,
    ))
        

        tokenizer = tokenization.tokenizer
        
        logger.info(f"vocab size load by tokenizer: {tokenizer.vocab_size}")
############################################################################
# config model start
############################################################################
d_model = training_args.model_embedding_dim
d_intermediate = d_model * 2
# NOTE: this is the number of layers in the backbone
lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers 
#n_layers = training_args.model_n_layers                  # recommended a number that is divisible by 4                       
ssm_headdim = d_model // 8 
assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"

attn_num_heads = 8
attn_head_dim = d_model // attn_num_heads
attn_rotary_emb_dim = min(attn_head_dim, 64)    # 64 is the max rotary emb dim

# if bidirectional is True, then using MLM
bidirectional = True

# MOE layer config
moe_num_experts = training_args.model_moe_num_experts
moe_num_experts_per_tok = training_args.model_moe_num_experts_per_tok
router_aux_loss_coef=training_args.model_router_aux_loss_coef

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
    lt_conv_sampling_rate=training_args.model_lt_sampling_rate,   # conv1d kernel size 
    lt_init_encoder_d_intermediate=d_intermediate,
    lt_conv_groups= d_model,
    lt_conv_ds_kernel_size = training_args.model_lt_conv_ds_kernel_size,
    lt_conv_bias = False,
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


attn_layer_idx = []
ffn_layer_idx = []
moe_layer_idx = []

# add attn layers 
attn_layer_idx_interval = 4             # default 4
ffn_idx_in_block_divisible_by = 1       # default 2, None means only attn layer has ffn layer
moe_idx_in_block_divisible_by = 4       # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

assert attn_layer_idx_interval >= moe_idx_in_block_divisible_by, 'MoE layer index must be less than Attn layer index'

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
end_1, end_2 = backbone_blocks_idx[-1]
if end_1 > end_2:
    backbone_blocks_idx = backbone_blocks_idx[:-1]

for layer_idx_start, layer_idx_end in backbone_blocks_idx:
    i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
    if layer_idx_start < n_layers:
        if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
            i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
            moe_layer_idx.extend(i_moe_idx.tolist())
        if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
            i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
            ffn_layer_idx.extend(i_ffn_idx.tolist())
ffn_layer_idx = (np.array(ffn_layer_idx)[~np.in1d(np.array(ffn_layer_idx), np.array(moe_layer_idx))]).tolist()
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

genomix_config = GenoMixConfig(
    vocab_size=tokenization.tokenizer.vocab_size,
    d_model =d_model,
    d_intermediate=d_intermediate,
    n_layers = n_layers,

    enable_long_term= training_args.model_enable_lt_sampling,
    lt_pre_n_layers=lt_pre_n_layers,
    lt_post_n_layers=lt_post_n_layers,

    pad_token_id=tokenization.tokenizer.pad_token_id,
    bos_token_id=tokenization.tokenizer.bos_token_id,
    eos_token_id=tokenization.tokenizer.eos_token_id,

    attn_layer_idx = attn_layer_idx,
    ffn_enable_layer_idx = ffn_layer_idx,
    moe_layer_idx=moe_layer_idx,

    router_aux_loss_coef = router_aux_loss_coef,

    output_hidden_states = False,
    output_router_logits=True if len(moe_layer_idx)>0 else False,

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

class GPNCollatorCausalLM(DataCollatorForLanguageModeling):       
    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:  
        refs = [example["ref"] for example in examples]
        alts = [example["alt"] for example in examples]
        alt_input_ids = [example["input_ids"] for example in examples]
        reversed_ids = [complement_token(example["input_ids"]) for example in examples]
        #print(alt_input_ids[0][:20])
        #print(reversed_ids[0][1013:])
        #print(alt_input_ids[0][512] == complement_dict[reversed_ids[0][1023-512]])
        alt_input_ids = torch.tensor(alt_input_ids, dtype=torch.long)
        mask_input_ids = alt_input_ids.clone()
        mask_input_ids = torch.tensor(mask_input_ids, dtype=torch.long)
        reversed_ids = torch.tensor(reversed_ids, dtype=torch.long)
        for x,exa in enumerate(examples):
            mask_input_ids[x,exa['location']] = tokenizer.mask_token_id
            reversed_ids[x,1023-exa['location']] = tokenizer.mask_token_id
        
        chromosome = [example["chrom"] for example in examples]
        location = [example["location"] for example in examples]
        location = torch.tensor(location, dtype=torch.long)
        pos = [example["pos"] for example in examples]
        CLNSIG_id = [example["CLNSIG_id"] for example in examples]
        batch = {
            "mask_input_ids": mask_input_ids,
            "rev_input_ids": reversed_ids,
            "ref": refs,
            "alt":alts,
            "chromosome": chromosome,
            "pos": pos,
            "location":location,
            "CLNSIG_id":CLNSIG_id
        }
        return batch 

def main():
   
    #tokenized_dataset_dir = "/home/share/huadjyin/home/zhangwenxi/pythonproject/MambaLLM/dataset_finetune/variant_disease/snp_left_512_42k_token_seq_dataset"
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SVN_1024_nobest_423"
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_disease_dataset_611"
    variant_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    print(variant_tokenized_ds)
    test_dataset = variant_tokenized_ds['train']
    #test_dataset = test_dataset.filter(lambda example: example["CLNSIG_id"] != 2 and example["CLNSIG_id"] != '2', num_proc=40)
    #test_dataset = variant_tokenized_ds.filter(lambda example: example["variant_type"] == "SNV", num_proc=40)
    #logger.info(f"test_dataset is \n {test_dataset}")
    #test_dataset.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_SVN_402')
    print(f"lenth of first input_ids element is : {test_dataset[0]['input_ids']}")
    print(f"lenth of first ref element is : {test_dataset[0]['CLNSIG_id']}")
    #print(ssm_k)
    # Load tokenizser
    

    class finetuneBioSeqDataCollatorCausalLM(DataCollatorForLanguageModeling):
        return_tensors: str = 'pt'
        
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
           
            
            #attention_mask = [example["input_ner"] for example in examples]
            

            #for ids,suqs in zip(attention_mask,alt_input_ids):
            #    mask_list =[]
            #    for id,suq in zip(ids,suqs):
            #        if id == 0:
            #            mask_list.append(suq)
            #        else:
            #            mask_list.append(tokenizer.mask_token_id)
                
            #    mask_input_ids.append(mask_list)
            
            refs = [example["ref"] for example in examples]
            alts = [example["alt"] for example in examples]
            #pos =[]
            #label = []
            #print(labels)
            #for value,alt,ref in zip(enumerate(labels),alts,refs):
            '''
            for value,alt,mask_ids in zip(labels,alts,mask_input_ids):
                for s_index, s_value in enumerate(value):
                    if s_value != 0:
                        index_var = s_index                        
                        break
                pos.append([index_var+v for v in range(len(alt))])
                if len(alt) < training_args.model_input_max_len - index_var:   
                    mask_ids[index_var:(index_var+len(alt))] = [tokenizer.mask_token_id]*len(alt)
                    mask_ids= mask_ids[0:training_args.model_input_max_len]
                else:
                    pos.append([index_var+v for v in range(training_args.model_input_max_len - index_var)])
                    mask_ids[index_var:(training_args.model_input_max_len - index_var)] = [tokenizer.mask_token_id]*(training_args.model_input_max_len - index_var)
                    mask_ids= mask_ids[0:training_args.model_input_max_len]
                if len(mask_ids) != training_args.model_input_max_len:
                    print(f"processed after mask_input_ids lenth is {len(mask_ids)}")

                #break
            #alt_input_ids = [example["alt_input_ids"] for example in examples]
            #print(alt_input_ids[0][index_var-3:index_var+3])
            #print(mask_input_ids[0][index_var-3:index_var+3])
            for example in examples:
                if example['CLNSIG'] is not None:
                    label.append(CLNSIG[example['CLNSIG']])
                else:
                    label.append(-1)
            #label = [CLNSIG[example['CLNSIG']] for example in examples]
            alt_pos = pos
             '''
            alt_input_ids = [example["input_ids"] for example in examples]
            alt_input_ids = torch.tensor(alt_input_ids, dtype=torch.long)
            mask_input_ids = alt_input_ids.clone()
            for x,exa in enumerate(examples):
                mask_input_ids[x,exa['location']] =  tokenizer.mask_token_id

            mask_input_ids = torch.tensor(mask_input_ids, dtype=torch.long)
            
           
            chromosome = [example["chrom"] for example in examples]
            location = [example["location"] for example in examples]
            pos = [example["pos"] for example in examples]
            CLNSIG_id = [example["CLNSIG_id"] for example in examples]
            batch = {
                "mask_input_ids": mask_input_ids,
                #"alt_input_ids": alt_input_ids,
                "ref": refs,
                "alt":alts,
                "chromosome": chromosome,
                "pos": pos,
                "location":location,
                "CLNSIG_id":CLNSIG_id

            }
            return batch


     

    data_collator = finetuneBioSeqDataCollatorCausalLM(tokenizer,mlm=False,)
    from torch.utils.data.distributed import DistributedSampler
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1000, shuffle=False, collate_fn=data_collator,num_workers=4,sampler=sampler)
    
   
    ############################################################################
    # config model end
    ############################################################################

    # initialize mode
    #model_pretraied_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_clnsig_inter/inter/genomix-masked_lm-1024/merge" #"/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-500" "/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000"
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
        model_pretraied_local_path,
        config=genomix_config,
        local_files_only=True,
    )
   
    #
    # when calling torch.compile(), there raise an error:
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/site-packages/torch/_inductor/runtime/hints.py", line 36, in <module>
    # [rank8]:     attr_desc_fields = {f.name for f in fields(AttrsDescriptor)}
    # [rank8]:   File "/home/share/huadjyin/home/baiyong01/.conda/envs/py10/lib/python3.10/dataclasses.py", line 1198, in fields
    # [rank8]:     raise TypeError('must be called with a dataclass type or instance') from None
    # [rank8]: TypeError: must be called with a dataclass type or instance
    #
    # opt_genomix_causallm_model = torch.compile(genomix_causallm_model, mode='max-autotune')

    #logger.info(f"model: \n{genomix_masked_model}")
    # logger.info(f"device: {genomix_causallm_model.device}")
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")

    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")


    #genomix_masked_model.config.use_cache = False
    genomix_masked_model.to(training_args.device)
    logger.info(f"training_args.device is: {training_args.device}")
    #logger.info(f"model size: {model_size(genomix_masked_model)/1000**2:.1f}M parameters")

    pred_results = {'ref': [], 'alt': [], 'ref_p': [], 'alt_p': [], 'score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}
    genomix_masked_model.eval()
    result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_mlm_inter_disease.csv" 

    for batch in dataloader:
        #print(batch)
        ref = batch['ref']   
        alt = batch['alt']
        pos = batch['pos']
        alt_pos_s = batch['location']
        CLNSIG_id = batch['CLNSIG_id']
        chromosome = batch['chromosome']
        mask_input_ids = batch['mask_input_ids'].to(training_args.device)
        logger.info(f"mask_input_ids shap is :{mask_input_ids.shape}")

        with torch.no_grad():
            alt_out = genomix_masked_model(input_ids=mask_input_ids,  return_dict=True)
            #alt_out = genomix_masked_model(input_ids=input_ids,  return_dict=True)

        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]

        alt_logits = alt_out.logits
        #print(f"before process logits shape is : {alt_logits.shape}") 
        alt_logits = alt_logits[..., :4]
        #print(f"after process logits shape is : {alt_logits.shape}") 
        last_hs = alt_out.last_hidden_state

        alt_log_probs = torch.log_softmax(alt_logits, dim=-1)

        ref_p = []
        alt_p = []
        '''
        for in_dex,value in enumerate(alt):
            #selected_probs = alt_logits[in_dex,alt_pos[in_dex],:]  # 选择特定的几个类别
            #print(f"selected_probs is:{selected_probs.shape}")
            #sum_prob = torch.sum(selected_probs, dim=1)
            #print(f"sum_prob is: {sum_prob.shape}")
            #alt_probs = torch.log_softmax(sum_prob, dim=-1)
            #print(alt_log_probs)
            #print(f"alt_log_probs:{alt_probs}")
            
            comb_alt_prob = 1
            comb_ref_prob = 1
            if len(value) < training_args.model_input_max_len//2 and len(ref[in_dex])< training_args.model_input_max_len//2:
                for j, alt_var in enumerate(value):
                    alt_pos = alt_pos_s[in_dex]+j
                    if alt_var == 'A':
                        comb_alt_prob = comb_alt_prob * alt_log_probs[in_dex, alt_pos, 0].item()
                    elif alt_var== 'C':
                        comb_alt_prob = comb_alt_prob * alt_log_probs[in_dex, alt_pos, 1].item()
                    elif alt_var == 'G':
                        comb_alt_prob = comb_alt_prob * alt_log_probs[in_dex, alt_pos, 2].item()
                    elif alt_var == 'T':
                        comb_alt_prob = comb_alt_prob * alt_log_probs[in_dex, alt_pos, 3].item()
                if comb_alt_prob >0:
                    alt_p.append(comb_alt_prob)
                else:
                    break
                for i, ref_var in enumerate(ref[in_dex]):
                    ref_pos = alt_pos_s[in_dex]+i
                    if  ref_var == 'A':
                        comb_ref_prob = comb_ref_prob * alt_log_probs[in_dex, ref_pos, 0].item()
                    elif ref_var== 'C':
                        comb_ref_prob = comb_ref_prob * alt_log_probs[in_dex, ref_pos, 1].item()
                    elif ref_var == 'G':
                        comb_ref_prob = comb_ref_prob * alt_log_probs[in_dex, ref_pos, 2].item()
                    elif ref_var == 'T':
                        comb_ref_prob = comb_ref_prob * alt_log_probs[in_dex, ref_pos, 3].item()
                if comb_ref_prob >0:
                    ref_p.append(comb_ref_prob)
                try:
                    score = [math.log(a/(r+0.0001)) for r, a in zip(ref_p, alt_p)]
                except:
                    
                    score.append(1)
                    logger.info(f"出现一个scor计算错误！！")
            else:
                alt_p.append(0) 
                ref_p.append(0)
                score.append(1)
                logger.info(f"alt长度大于{training_args.model_input_max_len//2}")
        '''
        for i, ref_var in enumerate(ref):
            ref_pos = alt_pos_s[i]
            if ref_var == 'A' or ref_var == 'a':
                ref_p.append(alt_log_probs[i, ref_pos, 0].item())
            elif ref_var == 'C'or ref_var == 'c':
                ref_p.append(alt_log_probs[i, ref_pos, 1].item())
            elif ref_var == 'G'or ref_var == 'g':
                ref_p.append(alt_log_probs[i, ref_pos, 2].item())
            elif ref_var == 'T'or ref_var == 't':
                ref_p.append(alt_log_probs[i, ref_pos, 3].item())
            else:
                ref_p.append(0)
        #print(f"REF IS :{ref_p}")
        
        for j, r in enumerate(alt): 
            alt_pos = alt_pos_s[j]
            if r == 'A'or r == 'a':
                alt_p.append(alt_log_probs[j, alt_pos, 0].item())
            elif r == 'C'or r == 'c':
                alt_p.append(alt_log_probs[j, alt_pos, 1].item())
            elif r == 'G'or r == 'g':
                alt_p.append(alt_log_probs[j, alt_pos, 2].item())
            elif r == 'T'or r == 't':
                alt_p.append(alt_log_probs[j, alt_pos, 3].item())
            else:
                alt_p.append(0)
        #print(f"ALT IS :{alt_p}")
        score = [a-r for r, a in zip(ref_p, alt_p)]
        #print(score)
        '''
        
        pred_results['ref'].extend(ref)
        pred_results['alt'].extend(alt)
        pred_results['alt_pos'].extend(alt_pos_s)
        pred_results['label'].extend(label)
        pred_results['chromosome'].extend(chromosome)
        pred_results['ref_p'].extend(ref_p)
        pred_results['alt_p'].extend(alt_p)
        pred_results['score'].extend(score)
        #print(pred_results)
        '''

            #selected_probs = alt_logits[in_dex,alt_pos[in_dex],:]  # 选择特定的几个类别
            #print(f"selected_probs is:{selected_probs.shape}")
            #sum_prob = torch.sum(selected_probs, dim=1)
            #print(f"sum_prob is: {sum_prob.shape}")
            #alt_probs = torch.log_softmax(sum_prob, dim=-1)
            #print(alt_log_probs)
            #print(f"alt_log_probs:{alt_probs}")
        
        pred_results['ref'].extend(ref)
        pred_results['alt'].extend(alt)
        pred_results['alt_pos'].extend(alt_pos_s)
        pred_results['label'].extend(CLNSIG_id)
        pred_results['chromosome'].extend(chromosome)
        pred_results['ref_p'].extend(ref_p)
        pred_results['alt_p'].extend(alt_p)
        pred_results['score'].extend(score)
        pred_results['pos'].extend(pos)
        try:
            pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)
        except:
            logger.info(f" pred_results['ref'] lenth is: {len(pred_results['ref'])}")
            logger.info(f" pred_results['alt'] lenth is: {len(pred_results['alt'])}")
            logger.info(f" pred_results['alt_pos'] lenth is: {len(pred_results['alt_pos'])}")
            logger.info(f" pred_results['label'] lenth is: {len(pred_results['label'])}")
            logger.info(f" pred_results['chromosome'] lenth is: {len(pred_results['chromosome'])}")
            logger.info(f" pred_results['alt_p'] lenth is: {len(pred_results['alt_p'])}")
            logger.info(f" pred_results['score'] lenth is: {len(pred_results['score'])}")
        pred_results = {'ref': [], 'alt': [], 'ref_p': [], 'alt_p': [], 'score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}

    try:
        df = pd.read_csv(result_save_path, encoding='cp1252')
    except:
        try:
            df = pd.read_csv(result_save_path, encoding='ISO-8859-1')
        except:
            try:
                df = pd.read_csv(result_save_path, encoding='gbk')
            except:
                df = pd.read_csv(result_save_path, encoding='big5')
    labels_ngp = df.iloc[:, 5].values
    score_ngp_fwd = df.iloc[:, 2].values
    score_ngp_rev = df.iloc[:, 3].values
    score_ngp_total = df.iloc[:, 4].values
    new_labels = [1-x for x in labels_ngp]
    auc_ngp_fwd = roc_auc_score(labels_ngp, -score_ngp_fwd)
    auc_ngp_rev = roc_auc_score(labels_ngp, -score_ngp_rev)
    auc_ngp_total = roc_auc_score(labels_ngp, -score_ngp_total)

    #logger.info(f"ngp_influence_auc_fwd is :{auc_ngp_fwd}")
    #logger.info(f"ngp_influence_auc_rev  is :{auc_ngp_rev}")
    logger.info(f"ngp_influence_auc_total is :{auc_ngp_total}")
    #result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/gpn_1000g_snv_20250402.csv"
    #pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, index=False)


def gpn_score_influence():

    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_disease_dataset_611"
    variant_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    print(variant_tokenized_ds)
    test_dataset = variant_tokenized_ds['train']
    print(f"lenth of first input_ids element is : {test_dataset[0]['input_ids']}")
    print(f"lenth of first ref element is : {test_dataset[0]['CLNSIG_id']}")
    class GPNCollatorCausalLM(DataCollatorForLanguageModeling):       
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:  
            refs = [example["ref"] for example in examples]
            alts = [example["alt"] for example in examples]
            alt_input_ids = [example["input_ids"] for example in examples]
            alt_input_ids = torch.tensor(alt_input_ids, dtype=torch.long)
            ref_input_ids = alt_input_ids.clone()
            reversed_ids = [complement_token(example["input_ids"]) for example in examples]
            alt_reversed_ids = torch.tensor(reversed_ids, dtype=torch.long)
            ref_reversed_ids = alt_reversed_ids.clone()
            for x,exa in enumerate(examples):
                ref_input_ids[x,exa['location']] =  tokenizer(refs[exa['location']])['input_ids'][0]
                ref_reversed_ids[x,exa['location']] =  tokenizer(refs[exa['location']])['input_ids'][0]
            ref_input_ids = torch.tensor(ref_input_ids, dtype=torch.long)
            ref_reversed_ids = torch.tensor(ref_reversed_ids, dtype=torch.long)
            chromosome = [example["chrom"] for example in examples]
            location = [example["location"] for example in examples]
            location = torch.tensor(location, dtype=torch.long)
            pos = [example["pos"] for example in examples]
            CLNSIG_id = [example["CLNSIG_id"] for example in examples]
            batch = {
                "ref_input_ids": ref_input_ids,
                "alt_input_ids": alt_input_ids,
                "alt_reversed_ids": alt_reversed_ids,
                "ref_reversed_ids": ref_reversed_ids,
                "ref": refs,
                "alt":alts,
                "chromosome": chromosome,
                "pos": pos,
                "location":location,
                "CLNSIG_id":CLNSIG_id

            }
            return batch 

    data_collator = GPNCollatorCausalLM(tokenizer,mlm=False)
    from torch.utils.data.distributed import DistributedSampler
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1200, shuffle=False, collate_fn=data_collator,num_workers=4,sampler=sampler)
    
   
    ############################################################################
    # config model end
    ############################################################################
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/multi_species/genomix-masked_lm-1024-sr2-ks2/checkpoint-61500" #"/home/share/huadjyin/home/baiyong01/repo/genomix/model/clm/integrated/1X1024/genomix-inter-causal_lm-8192-sr2-ks2/checkpoint-10500"
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
        model_pretraied_local_path,
        config=genomix_config,
        local_files_only=True,
    )
   
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")
    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    genomix_masked_model.to(training_args.device)
    logger.info(f"training_args.device is: {training_args.device}")

    pred_results = {'ref': [], 'alt': [], 'ngp_influen_fwd': [], 'ngp_influen_rev': [], 'ngp_influen_score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}
    genomix_masked_model.eval()
    result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/new/gpninfluen_ms_mlm_61500_disease.csv" 

    for batch in dataloader:
        ref = batch['ref']   
        alt = batch['alt']
        pos = batch['pos']
        location = batch['location']
        CLNSIG_id = batch['CLNSIG_id']
        chromosome = batch['chromosome']
        alt_input_ids = batch['alt_input_ids'].to(training_args.device)
        ref_input_ids = batch['ref_input_ids'].to(training_args.device)
        alt_reversed_ids = batch['alt_reversed_ids'].to(training_args.device)
        ref_reversed_ids = batch['ref_reversed_ids'].to(training_args.device)
        #logger.info(f"alt_input_ids shap is :{alt_input_ids.shape}")
        #logger.info(f"ref_input_ids shap is :{ref_input_ids.shape}")
        with torch.no_grad():
            alt_out = genomix_masked_model(input_ids=alt_input_ids,  return_dict=True)
            ref_out = genomix_masked_model(input_ids=ref_input_ids,  return_dict=True)

            rev_alt_out = genomix_masked_model(input_ids=alt_reversed_ids,  return_dict=True)
            rev_ref_out = genomix_masked_model(input_ids=ref_reversed_ids,  return_dict=True)

        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        if isinstance(ref_out, tuple):
            print(f"alt_out is tuple")
            ref_out = ref_out[0]

        alt_logits = alt_out.logits
        ref_logits = ref_out.logits
        rev_alt_logits = rev_alt_out.logits
        rev_ref_logits = rev_ref_out.logits

        #other_pos = torch.ones(mask_input_ids.shape[1], dtype=torch.bool)
        #other_pos[pos] = False
        #pos_index = torch.ones(len(pos), 1024)
        #pos_index[torch.arange(len(pos)), pos] = 0
        #logger.info(f"alt_logits shap is :{alt_logits.shape}")
        #logger.info(f"ref_logits shap is :{ref_logits.shape}")
        mask = torch.arange(alt_logits .size(1)) != location.unsqueeze(1)  # True表示保留
        rev_mask = torch.arange(alt_logits .size(1)) != (1023-location).unsqueeze(1)  # True表示保留
        #print(mask.shape)
        alt_logits = alt_logits[mask.unsqueeze(-1).expand_as(alt_logits)].view(alt_logits.size(0), alt_logits.size(1) - 1, alt_logits.size(2))
        ref_logits = ref_logits[mask.unsqueeze(-1).expand_as(ref_logits)].view(ref_logits.size(0), ref_logits.size(1) - 1, ref_logits.size(2))
        rev_alt_logits = rev_alt_logits[rev_mask.unsqueeze(-1).expand_as(rev_alt_logits)].view(rev_alt_logits.size(0), rev_alt_logits.size(1) - 1, rev_alt_logits.size(2))
        rev_ref_logits = rev_ref_logits[rev_mask.unsqueeze(-1).expand_as(rev_ref_logits)].view(rev_ref_logits.size(0), rev_ref_logits.size(1) - 1, rev_ref_logits.size(2))

        #logger.info(f"alt_logits shap after downsamples is :{alt_logits.shape}")
        #logger.info(f"ref_logits shap after downsamples is :{ref_logits.shape}")
        #alt_logits =alt_logits[:, other_pos]
        alt_logits = alt_logits[..., :4]
        ref_logits = ref_logits[..., :4]
        rev_alt_logits = rev_alt_logits[..., :4]
        rev_ref_logits = rev_ref_logits[..., :4]

        alt_probs = F.softmax(alt_logits, dim=2)
        ref_probs = F.softmax(ref_logits, dim=2)
        rev_alt_probs = F.softmax(rev_alt_logits, dim=2)
        rev_ref_probs = F.softmax(rev_ref_logits, dim=2)

        alt_probs = torch.log(alt_probs / (1 - alt_probs))
        ref_probs = torch.log(ref_probs / (1 - ref_probs))
        rev_alt_probs = torch.log(rev_alt_probs / (1 - rev_alt_probs))
        rev_ref_probs = torch.log(rev_ref_probs / (1 - rev_ref_probs))

        res = torch.abs(ref_probs-alt_probs)
        res, _ = torch.max(res, dim=2)
        res = torch.mean(res, dim=1)
        rev_res = torch.abs(rev_ref_probs-rev_alt_probs)
        rev_res, _ = torch.max(rev_res, dim=2)
        rev_res = torch.mean(rev_res, dim=1)

        score = (res + rev_res) / 2
        
        pred_results['ref'].extend(ref)
        pred_results['alt'].extend(alt)
        pred_results['alt_pos'].extend(location)
        pred_results['label'].extend(CLNSIG_id)
        pred_results['chromosome'].extend(chromosome)
        pred_results['ngp_influen_score'].extend(score.tolist())
        pred_results['ngp_influen_fwd'].extend(res.tolist())
        pred_results['ngp_influen_rev'].extend(rev_res.tolist())
        pred_results['pos'].extend(pos)
        try:
            pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)
        except:
            logger.info(f" pred_results['ref'] lenth is: {len(pred_results['ref'])}")
            logger.info(f" pred_results['alt'] lenth is: {len(pred_results['alt'])}")
            logger.info(f" pred_results['alt_pos'] lenth is: {len(pred_results['alt_pos'])}")
            logger.info(f" pred_results['label'] lenth is: {len(pred_results['label'])}")
            logger.info(f" pred_results['chromosome'] lenth is: {len(pred_results['chromosome'])}")
            logger.info(f" pred_results['score'] lenth is: {len(pred_results['score'])}")
        pred_results = {'ref': [], 'alt': [], 'ngp_influen_fwd': [], 'ngp_influen_rev': [], 'ngp_influen_score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}

    try:
        df = pd.read_csv(result_save_path, encoding='cp1252')
    except:
        try:
            df = pd.read_csv(result_save_path, encoding='ISO-8859-1')
        except:
            try:
                df = pd.read_csv(result_save_path, encoding='gbk')
            except:
                df = pd.read_csv(result_save_path, encoding='big5')
    labels_ngp = df.iloc[:, 5].values
    score_ngp_fwd = df.iloc[:, 2].values
    score_ngp_rev = df.iloc[:, 3].values
    score_ngp_total = df.iloc[:, 4].values

    auc_ngp_fwd = roc_auc_score(labels_ngp, score_ngp_fwd)
    auc_ngp_rev = roc_auc_score(labels_ngp, score_ngp_rev)
    auc_ngp_total = roc_auc_score(labels_ngp, score_ngp_total)

    logger.info(f"ngp_influence_auc_fwd is :{auc_ngp_fwd}")
    logger.info(f"ngp_influence_auc_rev  is :{auc_ngp_rev}")
    logger.info(f"ngp_influence_auc_total is :{auc_ngp_total}")

def gpn_score_v2():

    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_express_dataset_611"
    variant_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    print(variant_tokenized_ds)
    test_dataset = variant_tokenized_ds['train']
    complement_dict = {0: 3, 3: 0, 1: 2, 2: 1, 4: 4}
    #print(f"lenth of first input_ids element is : {test_dataset[0]['input_ids']}")
    #print(f"lenth of first ref element is : {test_dataset[0]['CLNSIG_id']}")
    class GPNCollatorCausalLM(DataCollatorForLanguageModeling):       
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:  
            refs = [example["ref"] for example in examples]
            alts = [example["alt"] for example in examples]
            alt_input_ids = [example["input_ids"] for example in examples]
            reversed_ids = [complement_token(example["input_ids"]) for example in examples]
            #print(alt_input_ids[0][:20])
            #print(reversed_ids[0][1013:])
            #print(alt_input_ids[0][512] == complement_dict[reversed_ids[0][1023-512]])
            alt_input_ids = torch.tensor(alt_input_ids, dtype=torch.long)
            mask_input_ids = alt_input_ids.clone()
            mask_input_ids = torch.tensor(mask_input_ids, dtype=torch.long)
            reversed_ids = torch.tensor(reversed_ids, dtype=torch.long)
            for x,exa in enumerate(examples):
                mask_input_ids[x,exa['location']] = tokenizer.mask_token_id
                reversed_ids[x,1023-exa['location']] = tokenizer.mask_token_id
            
            chromosome = [example["chrom"] for example in examples]
            location = [example["location"] for example in examples]
            location = torch.tensor(location, dtype=torch.long)
            pos = [example["pos"] for example in examples]
            CLNSIG_id = [example["CLNSIG_id"] for example in examples]
            batch = {
                "mask_input_ids": mask_input_ids,
                "rev_input_ids": reversed_ids,
                "ref": refs,
                "alt":alts,
                "chromosome": chromosome,
                "pos": pos,
                "location":location,
                "CLNSIG_id":CLNSIG_id
            }
            return batch 

    data_collator = GPNCollatorCausalLM(tokenizer,mlm=False)
    from torch.utils.data.distributed import DistributedSampler
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1200, shuffle=False, collate_fn=data_collator,num_workers=4,sampler=sampler)
    
   
    ############################################################################
    # config model end
    ############################################################################

    model_pretraied_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_clnsig_inter/inter/genomix-masked_lm-1024/merge" #"/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/baiyong01/repo/genomix/model/clm/integrated/1X1024/genomix-inter-causal_lm-8192-sr2-ks2/checkpoint-10500"
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 

    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
        model_pretraied_local_path,
        config=genomix_config,
        local_files_only=True,
    )
   
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")
    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    genomix_masked_model.to(training_args.device)  
    genomix_masked_model.eval()
    pred_results = {'ref': [], 'alt': [], 'll_fwd': [], 'll_rev': [], 'score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}
    result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/new/clnsigmodel_clm_inter_1x1024_express_807.csv" 
    
    for batch in dataloader:
        ref = batch['ref']   
        alt = batch['alt']
        pos = batch['pos']
        location = batch['location']
        CLNSIG_id = batch['CLNSIG_id']
        chromosome = batch['chromosome']
        mask_input_ids = batch['mask_input_ids'].to(training_args.device)
        rev_input_ids = batch['rev_input_ids'].to(training_args.device)
        #logger.info(f"mask_input_ids shap is :{mask_input_ids.shape}")
        #logger.info(f"rev_input_ids shap is :{rev_input_ids.shape}")
        with torch.no_grad():
            alt_out = genomix_masked_model(input_ids=mask_input_ids,  return_dict=True)
            rev_out = genomix_masked_model(input_ids=rev_input_ids,  return_dict=True)

        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        if isinstance(rev_out, tuple):
            print(f"alt_out is tuple")
            rev_out = rev_out[0]

        alt_logits = alt_out.logits
        rev_logits = rev_out.logits
        #logger.info(f"alt_logits shap is :{alt_logits.shape}")
        #logger.info(f"rev_logits shap is :{rev_logits.shape}")

        batch_idx = torch.arange(alt_logits.size(0))
        alt_logits = alt_logits[batch_idx, location, :4] #mlm: location
        rev_logits = rev_logits[batch_idx, 1023 - location, :4] # mlm:1023 - location
        #logger.info(f"alt_logits after retrieve shap is :{alt_logits.shape}")
        #logger.info(f"rev_logits after processed shap is :{rev_logits.shape}")

        #alt_logits = alt_logits[:, :4]
        #rev_logits = rev_logits[:, :4]

        alt_probs = F.softmax(alt_logits, dim=-1) 
        rev_probs = F.softmax(rev_logits, dim=-1)

        alt_ids = torch.tensor([tokenizer.get_vocab()[nc] for nc in alt], dtype=torch.long)
        ref_ids = torch.tensor([tokenizer.get_vocab()[ac] for ac in ref], dtype=torch.long)
        #logger.info(f"the forst 10 alt  is :{alt[:10]}")
        #logger.info(f"the forst 10 alt_ids  is :{alt_ids[:10]}")
        alt_probs_fwd = alt_probs[batch_idx, alt_ids]
        ref_probs_fwd = alt_probs[batch_idx, ref_ids]


        alt_probs_rev = rev_probs[batch_idx, alt_ids]
        ref_probs_rev = rev_probs[batch_idx, ref_ids]

        #logger.info(f"alt_logits after pridiction shap is :{alt_probs_fwd.shape}")
        #logger.info(f"rev_logits after softmax shap is :{alt_probs_rev.shape}")

        log_likelihood_fwd = torch.log(alt_probs_fwd) - torch.log(ref_probs_fwd)
        log_likelihood_rev = torch.log(alt_probs_rev) - torch.log(ref_probs_rev)

        #logger.info(f"log_likelihood_fed is :{log_likelihood_fwd}")
        #logger.info(f"log_likelihood_rev is :{log_likelihood_rev}")
        ngp_score = (log_likelihood_fwd + log_likelihood_rev) / 2   
        score = ngp_score.tolist()

        
        pred_results['ref'].extend(ref)
        pred_results['alt'].extend(alt)
        pred_results['ll_fwd'].extend(log_likelihood_fwd.tolist())
        pred_results['ll_rev'].extend(log_likelihood_rev.tolist())
        pred_results['alt_pos'].extend(location)
        pred_results['label'].extend(CLNSIG_id)
        pred_results['chromosome'].extend(chromosome)
        pred_results['score'].extend(score)
        pred_results['pos'].extend(pos)
        try:
            pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)
        except:
            logger.info(f" pred_results['ref'] lenth is: {len(pred_results['ref'])}")
            logger.info(f" pred_results['alt'] lenth is: {len(pred_results['alt'])}")
            logger.info(f" pred_results['alt_pos'] lenth is: {len(pred_results['alt_pos'])}")
            logger.info(f" pred_results['label'] lenth is: {len(pred_results['label'])}")
            logger.info(f" pred_results['chromosome'] lenth is: {len(pred_results['chromosome'])}")
            logger.info(f" pred_results['score'] lenth is: {len(pred_results['score'])}")
        pred_results = {'ref': [], 'alt': [],'ll_fwd': [], 'll_rev': [], 'score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}
    
    try:
        df = pd.read_csv(result_save_path, encoding='cp1252')
    except:
        try:
            df = pd.read_csv(result_save_path, encoding='ISO-8859-1')
        except:
            try:
                df = pd.read_csv(result_save_path, encoding='gbk')
            except:
                df = pd.read_csv(result_save_path, encoding='big5')
    labels_ngp = df.iloc[:, 5].values
    score_ngp_fwd = df.iloc[:, 2].values
    score_ngp_rev = df.iloc[:, 3].values
    score_ngp_total = df.iloc[:, 4].values

    auc_ngp_fwd = roc_auc_score(labels_ngp, -score_ngp_fwd)
    auc_ngp_rev = roc_auc_score(labels_ngp, -score_ngp_rev)
    auc_ngp_total = roc_auc_score(labels_ngp, -score_ngp_total)

    logger.info(f"auc_ngp_fwd is :{auc_ngp_fwd}")
    logger.info(f"auc_ngp_rev is :{auc_ngp_rev}")
    logger.info(f"auc_ngp_total is :{auc_ngp_total}")
    

def vf_cosdis():
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_express_dataset_611"
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_disease_dataset_611"
    variant_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    print(variant_tokenized_ds)
    test_dataset = variant_tokenized_ds['train']
    print(f"lenth of first input_ids element is : {test_dataset[0]['input_ids']}")
    print(f"lenth of first alt element is : {test_dataset[0]['CLNSIG_id']}")
    print(f"lenth of first location element is : {test_dataset[0]['location']}")
    

    class finetuneBioSeqDataCollatorCausalLM(DataCollatorForLanguageModeling):
        return_tensors: str = 'pt'
        
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
           
            
            refs = [example["ref"] for example in examples]
            alts = [example["alt"] for example in examples]
            alt_input_ids = [example["input_ids"] for example in examples]
            alt_input_ids = torch.tensor(alt_input_ids, dtype=torch.long)
            #mask_input_ids = alt_input_ids.clone()
            #for x,exa in enumerate(examples):
            #    mask_input_ids[x,exa['location']] =  tokenizer.mask_token_id
            #mask_input_ids = torch.tensor(mask_input_ids, dtype=torch.long)

            ref_input_ids = [example["input_refseq"] for example in examples]
            ref_input_ids = torch.tensor(ref_input_ids, dtype=torch.long)
            #mask_input_ids = alt_input_ids.clone()
            #for x,exa in enumerate(examples):
            #    mask_input_ids[x,exa['location']] =  tokenizer.mask_token_id 
            chromosome = [example["chrom"] for example in examples]
            location = [example["location"] for example in examples]
            pos = [example["pos"] for example in examples]
            CLNSIG_id = [example["CLNSIG_id"] for example in examples]
            batch = {
                "alt_input_ids": alt_input_ids ,
                "ref_input_ids": ref_input_ids ,
                "ref": refs,
                "alt":alts,
                "chromosome": chromosome,
                "pos": pos,
                "location":location,
                "CLNSIG_id":CLNSIG_id
            }
            return batch

    data_collator = finetuneBioSeqDataCollatorCausalLM(tokenizer,mlm=False)
    from torch.utils.data.distributed import DistributedSampler
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1300, shuffle=False, collate_fn=data_collator,num_workers=4,sampler=sampler)
    
   
    ############################################################################
    # config model end
    ############################################################################

    # initialize mode
    #model_pretraied_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    #model_pretraied_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/multi_species/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-61500"
    model_pretraied_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/integration_2/genomix-1000g-masked_lm-1024-sr2-ks2/checkpoint-500"
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
        model_pretraied_local_path,
        config=genomix_config,
        local_files_only=True,
    )
    '''
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_CLNSIGv3/human/genomix-masked_lm-1024/checkpoint-6500"
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1)
    model = GenomixPeftCLNSIGTwo(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
    ) 
    logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 
    model = model.merge_and_unload()
    #model = PeftModel.from_pretrained(model, model_finetune_merge_path, device_map="auto") 
    #logger.info(f"finetune model after merge is:{model.state_dict()}")
    genomix_masked_model = model
    '''
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")

    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    genomix_masked_model.to(training_args.device)
    logger.info(f"training_args.device is: {training_args.device}")

    pred_results = {'ref': [], 'alt': [], 'score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}
    genomix_masked_model.eval()
    result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/gpn/cos_integration_express_1000.csv" 

    for batch in dataloader:
        #print(batch)
        ref = batch['ref']   
        alt = batch['alt']
        pos = batch['pos']
        alt_pos_s = batch['location']
        CLNSIG_id = batch['CLNSIG_id']
        chromosome = batch['chromosome']
        alt_input_ids = batch['alt_input_ids'].to(training_args.device)
        ref_input_ids = batch['ref_input_ids'].to(training_args.device)
        #logger.info(f"alt_input_ids shap is :{alt_input_ids.shape}")
        #logger.info(f"ref_input_ids shap is :{ref_input_ids.shape}")

        with torch.no_grad():
            alt_out = genomix_masked_model(input_ids=alt_input_ids,  return_dict=True)
            ref_out = genomix_masked_model(input_ids=ref_input_ids,  return_dict=True)
   
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
            ref_out = ref_out[0]
        #print(alt_pos_s)
        logger.info(f"alt_out.last_hidden_state shap is :{alt_out.last_hidden_state.shape}")
        alt_hs = alt_out.last_hidden_state[:,512,:]
        ref_hs = ref_out.last_hidden_state[:,512,:]
        #print(f"alt_hs shape: {alt_hs.shape}")
        #print(f"ref_hs shape: {ref_hs.shape}")
        alt_hs =torch.squeeze(alt_hs).cpu()
        ref_hs =torch.squeeze(ref_hs).cpu()
        #print(f"after squeeze alt_hs shape: {alt_hs.shape}")
        #print(f"after squeeze ref_hs shape: {ref_hs.shape}")
        #d = spatial.distance.cosine(alt_hs,ref_hs)
        n_rows = alt_hs.shape[0]
        distances = np.zeros(n_rows)
        for i in range(n_rows):
            distances[i] = spatial.distance.cosine(alt_hs[i], ref_hs[i])
        
        pred_results['ref'].extend(ref)
        pred_results['alt'].extend(alt)
        pred_results['alt_pos'].extend(alt_pos_s)
        pred_results['label'].extend(CLNSIG_id)
        pred_results['chromosome'].extend(chromosome)
        pred_results['score'].extend(distances)
        pred_results['pos'].extend(pos)
        try:
            pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)
        except:
            logger.info(f" pred_results['ref'] lenth is: {len(pred_results['ref'])}")
            logger.info(f" pred_results['alt'] lenth is: {len(pred_results['alt'])}")
            logger.info(f" pred_results['alt_pos'] lenth is: {len(pred_results['alt_pos'])}")
            logger.info(f" pred_results['label'] lenth is: {len(pred_results['label'])}")
            logger.info(f" pred_results['chromosome'] lenth is: {len(pred_results['chromosome'])}")
            logger.info(f" pred_results['alt_p'] lenth is: {len(pred_results['alt_p'])}")
            logger.info(f" pred_results['score'] lenth is: {len(pred_results['score'])}")
        pred_results = {'ref': [], 'alt': [], 'score': [],'label':[],'alt_pos':[],'chromosome':[],'pos':[]}
nuc_table = {"A" : 0, "C":1, "G":2, "T":3}
def mutate_sequence(seq):
    seq = seq.upper()
    mutated_sequences = {'input_ids':[], 'seq':[], 'mutation_pos':[], 'nuc':[], 'var_nt_idx':[]}
    mutated_sequences['seq'].append(seq)
    print(f"length of sequence is :{len(seq)}")
    mutated_sequences['input_ids'].append(tokenization.tokenizer(seq)['input_ids'])
    print(f"length of sequence ids is :{len(mutated_sequences['input_ids'])}")
    mutated_sequences['mutation_pos'].append(-1)
    mutated_sequences['nuc'].append('real sequence')
    mutated_sequences['var_nt_idx'].append(-1)


    mutate_until_position = len(seq)

    for i in range(mutate_until_position):
        for nuc in ['A', 'C', 'G', 'T']:
            if nuc != seq[i]:
                mutated_sequences['seq'].append(seq[:i] + nuc + seq[i+1:])
                mutated_sequences['input_ids'].append(tokenization.tokenizer(seq[:i] + nuc + seq[i+1:])['input_ids'])
                mutated_sequences['mutation_pos'].append(i)
                mutated_sequences['nuc'].append(nuc)
                mutated_sequences['var_nt_idx'].append(nuc_table[nuc])

    mutations_df = pd.DataFrame(mutated_sequences)

    return mutations_df

import seaborn as sns
import matplotlib.pyplot as plt

def plot_map_with_seq(matrix, dna_sequence,  plot_size=10, vmax=5, tick_label_fontsize=6):

    fig, ax = plt.subplots(figsize=(plot_size, plot_size))
    
   
    sns.heatmap(matrix, cmap='coolwarm', vmax=vmax, ax=ax, 
                xticklabels=False, yticklabels=False)  
    ax.set_aspect('equal')

    tick_positions = np.arange(len(dna_sequence)) + 0.5 # Center the ticks

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(list(dna_sequence), fontsize=tick_label_fontsize, rotation=0)
    ax.set_yticklabels(list(dna_sequence), fontsize=tick_label_fontsize)
    plt.savefig(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/ve_summary/dependency_1:159141648_1117_80.jpg')
    plt.show()

def get_dependency_bychrpos(key):
    scope_variant = 40
    length_fragment=1*1024
    chr_i = key.split(':')[0]
    pos_i = int(key.split(':')[1])
    reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz.tbi') 
    input_ids = []
    input_ref = [] 
    input_variant = []
    input_alt = []
    input_pos = []
    input_location = []
    input_CLNSIG_id = []
    input_chromosome = []
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
    str_chrom = 'chr'+ chr_i
    ref_seq = fasta_sequences[str_chrom].seq  
    train_list = [512]
    for sub_location in train_list:
        get_seq = f"{ref_seq[pos_i-1-sub_location : pos_i-1+length_fragment-sub_location]}"
        get_seq = clean_sequence(get_seq)
        #seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

    seq_target = get_seq   #[512-scope_variant:512+scope_variant]

    dataset = mutate_sequence(seq_target)
    ds = Dataset.from_pandas(dataset[['input_ids']])

    print(ds)


    class finetuneBioSeqDataCollatorCausalLM(DataCollatorForLanguageModeling):
        return_tensors: str = 'pt'
        
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:            
           
            input_ids = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            batch = {
                "input_ids": input_ids
            }
            return batch
    data_collator = finetuneBioSeqDataCollatorCausalLM(tokenizer,mlm=False)
    from torch.utils.data.distributed import DistributedSampler
    sampler = DistributedSampler(
        ds,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(ds, batch_size=1300, shuffle=False, collate_fn=data_collator,num_workers=4,sampler=sampler)

    
                    
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" 
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
        model_pretraied_local_path,
        config=genomix_config,
        local_files_only=True,
    )
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")
    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    genomix_masked_model.to(training_args.device)  
    genomix_masked_model.eval()
    pred_results = {'A': [], 'C': [], 'G': [], 'T': [] ,'variant': [],  'chr':[], 'pos':[], 'location':[], 'alt':[], 'clnsig': [], 'A_P': [], 'C_P': [], 'G_P': [], 'T_P': []}
    result_save_path = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/heatmap/912/vfscore_rs397508179_{key}_925.csv" 
    
    output_arrays = []
    for batch in dataloader:
        input_ids = batch['input_ids'].to(training_args.device)  
        with torch.no_grad():
            alt_out = genomix_masked_model(input_ids=input_ids,  return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]

        alt_logits = alt_out.logits
        print(alt_logits.shape)
        batch_idx = torch.arange(alt_logits.size(0))
        #location = torch.arange(512-scope_variant,512+scope_variant)
        #location = torch.arange(70)
         
        alt_logits = alt_logits[batch_idx, :, :4] #mlm: location
        alt_logits = F.softmax(alt_logits, dim=-1)
        output_arrays.append(alt_logits)

    snp_reconstruct = torch.concat(output_arrays, axis=0)
    print(snp_reconstruct.shape)
    #snp_reconstruct = snp_reconstruct[:, 512-scope_variant:512+scope_variant, :]
    snp_reconstruct = snp_reconstruct.to(torch.float32).cpu().numpy()


     # for the logit add a small value epsilon and renormalize such that every prob in one position sums to 1
    #snp_reconstruct = snp_reconstruct + 1e-10
    #snp_reconstruct = snp_reconstruct/snp_reconstruct.sum(axis=-1)[:,:, np.newaxis]
    print(snp_reconstruct.shape)
    seq_len = snp_reconstruct.shape[1]
    snp_effect = np.zeros((seq_len, seq_len,4, 4))
    reference_probs = snp_reconstruct[dataset[dataset['nuc'] == 'real sequence'].index[0]]

    
    snp_effect[dataset.iloc[1:]['mutation_pos'].values, : ,  dataset.iloc[1:]['var_nt_idx'].values,:] = np.log2(snp_reconstruct[1:]) - np.log2(1 - snp_reconstruct[1:]) - np.log2(reference_probs) + np.log2(1-reference_probs)
    print(snp_effect.shape)
    dep_map = np.max(np.abs(snp_effect), axis=(2,3))
    print(dep_map.shape)
    #zero main diagonal values
    dep_map[np.arange(dep_map.shape[0]), np.arange(dep_map.shape[0])] = 0

    print(dep_map.shape)
    print(dep_map)
    dep_map = dep_map[512-scope_variant:512+scope_variant,512-scope_variant:512+scope_variant]
    seq_target = seq_target[512-scope_variant:512+scope_variant]
    plot_map_with_seq(dep_map,  seq_target, vmax=4, tick_label_fontsize=8.5)
    '''
    logger.info(f"shape of alt_logits is : {alt_logits.shape}")
    alt_probs = F.softmax(alt_logits, dim=-1) 
    ref_ids = torch.tensor([tokenizer.get_vocab()[ac] for ac in input_ref], dtype=torch.long)
    ref_probs_fwd = alt_probs[batch_idx, ref_ids]

    
    log_likelihood_a = torch.log(alt_probs[batch_idx, 0]) - torch.log(ref_probs_fwd)
    log_likelihood_c = torch.log(alt_probs[batch_idx, 1]) - torch.log(ref_probs_fwd)
    log_likelihood_g = torch.log(alt_probs[batch_idx, 2]) - torch.log(ref_probs_fwd)
    log_likelihood_t = torch.log(alt_probs[batch_idx, 3]) - torch.log(ref_probs_fwd)

    fwd_a=log_likelihood_a.tolist()
    fwd_c=log_likelihood_c.tolist()
    fwd_g=log_likelihood_g.tolist()
    fwd_t=log_likelihood_t.tolist()

    a_p = alt_probs[batch_idx, 0].tolist()
    c_p = alt_probs[batch_idx, 1].tolist()
    g_p = alt_probs[batch_idx, 2].tolist()
    t_p = alt_probs[batch_idx, 3].tolist()
 
    pred_results['A'].extend(fwd_a)
    pred_results['C'].extend(fwd_c)
    pred_results['G'].extend(fwd_g)
    pred_results['T'].extend(fwd_t)
    pred_results['variant'].extend(input_variant)
    pred_results['alt'].extend(input_alt)
    pred_results['chr'].extend(input_chromosome)
    pred_results['pos'].extend(input_pos)
    pred_results['location'].extend(input_location)
    pred_results['clnsig'].extend(input_CLNSIG_id)
    pred_results['A_P'].extend(a_p)
    pred_results['C_P'].extend(c_p)
    pred_results['G_P'].extend(g_p)
    pred_results['T_P'].extend(t_p)


    pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)
    '''



    



if __name__ == "__main__":
    #main()
    #vf_cosdis()
    #gpn_score_genomix()
    #gpn_score_v2()
    #gpn_score_influence()
    get_dependency_bychrpos("1:159141648")

