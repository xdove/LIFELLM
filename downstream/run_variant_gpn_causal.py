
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
from datasets import load_dataset, IterableDatasetDict,load_from_disk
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

def complement_token(seq):
    """返回序列的互补序列"""
    complement_dict = {0: 3, 3: 0, 1: 2, 2: 1, 4: 4}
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
CLNSIG ={'Uncertain_significance':-1, 'Likely_benign':0, 'Benign':0, 'Conflicting_classifications_of_pathogenicity':-1, 'Benign/Likely_benign':0, 'Pathogenic':1, 'Likely_pathogenic':1, 'Pathogenic/Likely_pathogenic':1, 'not_provided':-1, 'risk_factor':1, 'Affects':-1, 'no_classification_for_the_single_variant':-1, 'association':-1, 'Benign|other':0, 'Pathogenic|risk_factor':1, 'Benign/Likely_benign|other':0, 'drug_response':-1, 'Conflicting_classifications_of_pathogenicity|association':-1, 'Benign|association':0, 'Uncertain_risk_allele':-1, 'Conflicting_classifications_of_pathogenicity|other':-1, 'other':-1, 'Uncertain_significance|risk_factor':1, 'Likely_pathogenic|risk_factor':1, 'Likely_benign|association':-1, 'no_classifications_from_unflagged_records':-1, 'Likely_risk_allele':1, 'Pathogenic/Likely_pathogenic/Pathogenic':1, 'Pathogenic/Likely_pathogenic|other':1, 'Benign|drug_response':0, 'protective':-1, 'Pathogenic/Likely_pathogenic|risk_factor':1, 'Conflicting_classifications_of_pathogenicity|risk_factor':1, 'Uncertain_significance/Uncertain_risk_allele':-1, 'Pathogenic|association|protective':1, 'protective|risk_factor':1, 'Benign|protective':-1, 'Benign|risk_factor':-1, 'Benign/Likely_benign|other|risk_factor':-1, 'Benign/Likely_benign|association':0, 'Benign|Affects|association|other':-1, 'Pathogenic|protective':1, 'Conflicting_classifications_of_pathogenicity|drug_response|other':-1, 'Conflicting_classifications_of_pathogenicity|drug_response':-1, 'Pathogenic|other':1, 'Likely_pathogenic|other':1, 'Conflicting_classifications_of_pathogenicity|protective':-1, 'Likely_pathogenic/Likely_risk_allele':1, 'association_not_found':-1, 'Likely_benign|Affects|association':-1, 'Uncertain_significance|association':-1, 'Pathogenic/Likely_pathogenic/Likely_risk_allele':1, 'Uncertain_significance|other':-1, 'Likely_benign|other':0, 'Conflicting_classifications_of_pathogenicity|association|risk_factor':1, 'Pathogenic|association':1, 'Benign/Likely_benign|risk_factor':-1, 'Likely_benign|drug_response':-1, 'Pathogenic/Pathogenic':1, 'Pathogenic/Likely_risk_allele|risk_factor':1, 'drug_response|risk_factor':1, 'Uncertain_significance|drug_response':-1, 'other|risk_factor':1, 'Likely_pathogenic|drug_response':1, 'Pathogenic|drug_response':1, 'Likely_pathogenic|Affects':1, 'Uncertain_significance|Affects':-1, 'association|drug_response|risk_factor':1, 'Pathogenic|Affects':1, 'Affects|risk_factor':1, 'confers_sensitivity':1, 'Likely_pathogenic|association':1, 'Benign|Affects':-1, 'Likely_benign|protective':-1, 'Uncertain_risk_allele|risk_factor':1, 'Pathogenic/Likely_risk_allele':1, 'Likely_benign|drug_response|other':0, 'Benign/Likely_benign|drug_response':0, 'Benign/Likely_benign|drug_response|other':0, 'drug_response|other':-1, 'Pathogenic|confers_sensitivity':1, 'Conflicting_classifications_of_pathogenicity|Affects':0, 'Likely_benign|risk_factor':-1, 'association|risk_factor':1, 'Pathogenic/Likely_pathogenic|association':1, 'Benign|confers_sensitivity':-1, 'Conflicting_classifications_of_pathogenicity|other|risk_factor':1, 'confers_sensitivity|other':1,'':-1}
# Set seed before initializing model.
set_seed(training_args.seed)
with training_args.main_process_first(desc="dataset map tokenization"):
        tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = training_args.model_input_max_len,
        add_bos_token = False,
        add_eos_token = False,
    ))
        

        tokenizer = tokenization.tokenizer
        
        logger.info(f"vocab size load by tokenizer: {tokenizer.vocab_size}")
############################################################################
# config model start
############################################################################
d_model = training_args.model_embedding_dim # 128, 256
d_intermediate = d_model * 2

# NOTE: this is the number of layers in the backbone
lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers         
logger.info(f">>>number of lt_pre_layers: {lt_pre_n_layers}, mid_layers: {n_layers}, lt_post_layers: {lt_post_n_layers}.")
            
ssm_headdim = d_model // 8 # or 16, 32
assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"

attn_num_heads = 8
attn_head_dim = d_model // attn_num_heads
attn_rotary_emb_dim = min(attn_head_dim, 64)    # 32 is the max rotary emb dim

# if bidirectional is True, then causal is False
bidirectional = False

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

# backbone_block_idx_start = backbone_block_idx_start if backbone_block_idx_start[-1] < n_layers else backbone_block_idx_start[:-1]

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



def gpn_score_v2():

    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_express_dataset_611"
    variant_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    print(variant_tokenized_ds)
    test_dataset = variant_tokenized_ds['train']
    #print(f"lenth of first input_ids element is : {test_dataset[0]['input_ids']}")
    #print(f"lenth of first ref element is : {test_dataset[0]['CLNSIG_id']}")
    class GPNCollatorCausalLM(DataCollatorForLanguageModeling):       
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:  
            refs = [example["ref"] for example in examples]
            alts = [example["alt"] for example in examples]
            alt_input_ids = [example["input_ids"] for example in examples]
            reversed_ids = [complement_token(example["input_ids"]) for example in examples]
            alt_input_ids = torch.tensor(alt_input_ids, dtype=torch.long)
            mask_input_ids = alt_input_ids.clone()
            mask_input_ids = torch.tensor(mask_input_ids, dtype=torch.long)
            reversed_ids = torch.tensor(reversed_ids, dtype=torch.long)
            #for x,exa in enumerate(examples):
            #    mask_input_ids[x,exa['location']] = tokenizer.mask_token_id
            #    reversed_ids[x,1023-exa['location']] = tokenizer.mask_token_id
            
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

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/clm/integrated/512X1024/checkpoint-6000" #"/home/share/huadjyin/home/baiyong01/repo/genomix/model/clm/integrated/1X1024/genomix-inter-causal_lm-8192-sr2-ks2/checkpoint-10500"
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 

    genomix_masked_model = GenoMixForCausalLM.from_pretrained(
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
    result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/new/gpn_clm_inter_512x1024_express_801.csv" 
    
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

    auc_ngp_fwd = roc_auc_score(labels_ngp, score_ngp_fwd)
    auc_ngp_rev = roc_auc_score(labels_ngp, score_ngp_rev)
    auc_ngp_total = roc_auc_score(labels_ngp, score_ngp_total)

    logger.info(f"auc_ngp_fwd is :{auc_ngp_fwd}")
    logger.info(f"auc_ngp_rev is :{auc_ngp_rev}")
    logger.info(f"auc_ngp_total is :{auc_ngp_total}")
    



if __name__ == "__main__":
    #main()
    #vf_cosdis()
    #gpn_score_genomix()
    gpn_score_v2()

