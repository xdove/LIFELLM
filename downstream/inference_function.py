#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		run_finetune_genomix.py
@Time    :   	2025/02/19 16:22:00

@License :   	(C)Copyright 2023-2024, Yong Bai

                Licensed under the Apache License, Version 2.0 (the "License");
                you may not use this file except in compliance with the License.
                You may obtain a copy of the License at

                    http://www.apache.org/licenses/LICENSE-2.0

                Unless required by applicable law or agreed to in writing, software
                distributed under the License is distributed on an "AS IS" BASIS,
                WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
                See the License for the specific language governing permissions and
                limitations under the License.

@Desc    :   	

Adapted from:
https://github.com/huggingface/transformers/blob/main/examples/pytorch/language-modeling/run_clm.py

"""

import logging
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import math
from pathlib import Path
import sys
import os
import csv
import pandas as pd
from dataclasses import dataclass
from typing import Any, Dict, List
from transformers import Trainer
from torch.nn.utils.rnn import pad_sequence
from transformers.optimization import get_scheduler
import torch.nn.functional as F
import numpy as np
import copy
import torch
import datasets
import evaluate
import transformers
from datasets import load_dataset, IterableDatasetDict, load_from_disk, concatenate_datasets
from torch.utils.data import DataLoader
from transformers import (
    HfArgumentParser,
    EvalPrediction,
    set_seed,
)
import gc
from transformers.trainer_utils import get_last_checkpoint
from typing import Optional
import torch
import torch.nn as nn
from transformers import PreTrainedModel
from peft import get_peft_model, LoraConfig,PeftModel
from sklearn.metrics import roc_auc_score, f1_score,matthews_corrcoef,recall_score,confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,r2_score,mean_squared_error,brier_score_loss,precision_recall_curve, average_precision_score
from typing import Any, List, Mapping, NewType
from scipy.stats import pearsonr,spearmanr
sys.path.append('..')

from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from downstream.finetune_config.data_config import GenoMixDataConfig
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
from downstream.finetune_tools.Model_from_Genomix import GenomixPeftCLNSIG,GenomixClassifictHeadCLNSIG,GenomixPeftAF,GenomixClassifictHeadAF,GenomixPeftCLNSIGTwo,GenomixPeftAFClass,GenomixWithNerConft,GenomixPeftES,GenomixPeftGTEx,GenomixMLMCombine3,GenomixMLMCRF
from downstream.finetune_tools.datacollactor_for_Genomix import DataCollatorForMaskedLMNer,DataCollatorForMaskedLMCLNSIG,DataCollatorForMaskedLMAF,DataCollatorForMaskedAFClass, DataCollatorMaskedLMES,DataCollatorMaskedGTEx,DataCollatorForCRF
from downstream.finetune_tools.trainer_for_Genomix import GenomixMaskLMNerTrainer,GenomixMaskLMCLNSIGTrainer
from torch.utils.data.distributed import DistributedSampler
from peft import get_peft_model, LoraConfig, PeftModel
import matplotlib.pyplot as plt
from itertools import cycle
import seaborn as sns
import pysam
from downstream.finetune_tools.Data_preprocess_AF import FrequencyTransformer
TRITON_CACHE_DIR = "/tmp/dove/.triton/cache"
logger = logging.getLogger(__name__)

parser = HfArgumentParser((
        GenoMixTrainingConfig,
    ))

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


set_seed(training_args.seed)
# Log on each process the small summary:

logger.warning(
    f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
    + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
)
logger.info(f"loading last pretrain model from:{training_args.pretrain_model_path}")

vcf_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz.tbi')
        

model_max_length = training_args.model_input_max_len
tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        model_max_length = model_max_length,
        add_bos_token = False,
        add_eos_token = False,
    ))
        
logger.info(f"vocab size load by tokenizer: {tokenization.tokenizer.vocab_size}")

def find_one_positions(tensor):
    """找到每个样本中值为1的位置"""
    positions = []
    for i in range(tensor.shape[0]):
        # 找到当前样本中值为1的索引
        pos = torch.where(tensor[i] == 1)[0]
        
        if pos != None and pos.numel() > 0:
            pos = pos[0]
            positions.append(pos.item())
        else:
            positions.append(None)  # 如果没有1，返回None
    return positions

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
############################################################################
# config model end
############################################################################

genomix_masked_model = GenoMixForMaskedLM(
    genomix_config
)



def inference_CLNSIG():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    num_process = 4
    
    train_dataset = clm_tokenized_ds["train"] 

    eval_dataset = clm_tokenized_ds["val"]

    test_dataset = clm_tokenized_ds["test"]
    
    train_dataset = train_dataset.select_columns(['input_ids', 'CLNSIG_id', 'location'])
    eval_dataset = eval_dataset.select_columns(['input_ids', 'CLNSIG_id', 'location'])
    test_dataset = test_dataset.select_columns(['input_ids', 'CLNSIG_id', 'location'])
    

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v4_clnsig_unmask_minus_815/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_CLNSIGv1/human/genomix-masked_lm-1024/checkpoint-14500"  #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"

    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",

    #model_file_name = "pytorch_model.bin"
    #model_pretraied_local_path = os.path.join(model_pretraied_local_path, model_file_name)
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )
    model = GenomixPeftCLNSIG(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            #model_name_or_path = model_finetune_merge_path,
    ) 
    #model = PeftModel.from_pretrained(model, model_finetune_merge_path, device_map="auto") 
    #logger.info(model)

    logger.info(f"length of state_dict of GenomixWithClassfictionCLNSIG: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 

    model.config.use_cache = False
    model.to(training_args.device)
    
    
 
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
    
    #test_dataset = test_dataset.select(range(5000))
    #print(test_dataset)
        
    data_collator = DataCollatorForMaskedLMCLNSIG(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1000, shuffle=False, collate_fn=data_collator,num_workers=num_process,sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels = batch['labels']
        mask_input_ids = batch['input_ids'].to(training_args.device)
        #mask_input_ids = batch['input_ids'].to(device1)
        with torch.no_grad():
            alt_out = model(input_ids=mask_input_ids,  return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        #logits = logits[:,:1024,:]
        logits = logits.cpu()
        preds = F.softmax(logits, dim=-1)
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 

        labels_mask = labels != -100
        labels = labels[labels_mask]
        preds =  preds[labels_mask]
        preds_acc = preds_acc[labels_mask]

        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")
        
        accuracy = metric.compute(predictions=preds_acc, references=labels)
        auc_score = roc_auc_score(labels, preds, multi_class='ovr')
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc, average='weighted')
        #print(f'auc = {auc} \n f1 = {f1}')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")
        
    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]

    
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_acc = np.concatenate(combined_accs)

        total_acc = metric.compute(predictions=final_acc, references=final_true)['accuracy']
        total_auc = roc_auc_score(final_true, final_pred, multi_class='ovr', average='macro')
        total_f1 = f1_score(final_true, final_acc, average='weighted')
        total_mcc = matthews_corrcoef(final_true, final_acc)
        total_recall = recall_score(final_true, final_acc, average='weighted')
        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体准确率:{total_acc}")
        logger.info(f"整体AUC: {total_auc}")
        logger.info(f"整体f1: {total_f1}")
        logger.info(f"整体recall: {total_recall}")
        logger.info(f"整体mcc: {total_mcc }")

        with open('image/clnsig_humanv1/output_merge.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction'])
            for i in range(len(total_trues)):
                for j in range(len(total_trues[i])):
                    writer.writerow([total_trues[i][j], total_preds[i][j], total_accs[i][j]])


        cm = confusion_matrix(final_true, final_acc)
        print("Confusion Matrix:\n", cm)
        
        # 绘制混淆矩阵
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['benign', 'pathogenic', 'uncertain'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix  For Identifying CLNSIG ')
        #plt.show()
        plt.savefig(f'image/clnsig_humanv1/{training_args.finetune_name}_confusion_matrix_merge.jpg')

        final_true_onehot = np.eye(3)[final_truep.reshape(-1)]
        n_classes = final_pred.shape[1]
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(final_true_onehot[:, i], final_pred[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

        mean_tpr /= n_classes
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

        plt.figure()
        plt.figure()
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color,
                    label='ROC curve of class {0} (area = {1:0.2f})'
                    ''.format(i, roc_auc[i]))
        
        plt.plot(fpr["macro"], tpr["macro"],
            label='macro-average ROC curve (area = {0:0.2f})'
                ''.format(roc_auc["macro"]),
            color='navy', linestyle=':', linewidth=4)
        
        #plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'image/clnsig_humanv1/{training_args.finetune_name}_auc_merge.jpg')


def inference_CLNSIGTwo():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_VUS_between217_706_tokened_805"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    num_process = 4
    
    #train_dataset = clm_tokenized_ds["train"] 
    #eval_dataset = clm_tokenized_ds["vali"]
    test_dataset = clm_tokenized_ds["vali"]
    test_dataset = test_dataset.filter(lambda example: example["CLNSIG_id"] != 2 and example["CLNSIG_id"] != '2', num_proc=40)
    '''
    combined_dataset = concatenate_datasets([
    clm_tokenized_ds['train'],
    clm_tokenized_ds['Vali'],
    clm_tokenized_ds['test']
    ])
    
    combined_dataset = combined_dataset.filter(lambda example: example["CLNSIG_id"] == 2 , num_proc=30)
    '''
    #train_dataset = train_dataset.select_columns(['input_ids', 'CLNSIG_id', 'location'])
    #eval_dataset = eval_dataset.select_columns(['input_ids', 'CLNSIG_id', 'location'])
    #test_dataset = test_dataset.select_columns(['input_ids', 'CLNSIG_id', 'location'])
    #test_dataset  = combined_dataset
    #logger.info(combined_dataset)
    #logger.info(combined_dataset[0]['input_ids'])

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v4_clnsig_unmask_minus_815/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_clnsig_inter/inter/genomix-masked_lm-1024/checkpoint-50000"  
    model_finetune_peft_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_CLNSIGv3/human/genomix-masked_lm-1024/checkpoint-6500/peft"
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",

    #model_file_name = "pytorch_model.bin"
    #model_pretraied_local_path = os.path.join(model_pretraied_local_path, model_file_name)
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )
    model = GenomixPeftCLNSIGTwo(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            #model_name_or_path = model_finetune_merge_path,
    ) 
    #model = PeftModel.from_pretrained(model, model_finetune_merge_path, device_map="auto") 
    #logger.info(model)

    logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")

    model.config.use_cache = False
    model.to(training_args.device)
    
    
 
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
    
    #test_dataset = test_dataset.select(range(5000))
    #print(test_dataset)
        
    data_collator = DataCollatorForMaskedLMCLNSIG(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=600, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    all_chr = []
    all_pos = []
    all_ref = []
    all_alt = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels = batch['labels']
        mask_input_ids = batch['input_ids'].to(training_args.device)
        refseq_ids = batch['refseq_id'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=mask_input_ids, refseq_ids=refseq_ids,  return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        #logits = logits[:,:1024,:]
        logits = logits.cpu()
        preds = F.softmax(logits, dim=-1)
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 

        labels_mask = labels != -100
        labels = labels[labels_mask]
        preds =  preds[labels_mask]
        preds_acc = preds_acc[labels_mask]

        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())
        all_MC.append(batch['MC'])
        all_chr.append(batch['chr'])
        all_pos.append(batch['pos'])
        all_ref.append(batch['ref'])
        all_alt.append(batch['alt'])

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")
        
        accuracy = metric.compute(predictions=preds_acc, references=labels)
        auc_score = roc_auc_score(labels, preds[:,1], multi_class='ovr')
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc, average='weighted')
        #print(f'auc = {auc} \n f1 = {f1}')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")
        
    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    total_chr = [None for _ in range(num_process)]
    total_pos = [None for _ in range(num_process)]
    total_ref = [None for _ in range(num_process)]
    total_alt = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_chr,
        total_chr if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_pos,
        total_pos if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_ref,
        total_ref if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_alt,
        total_alt if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_MC  = []
        combined_chr = []
        combined_pos = []
        combined_ref = []
        combined_alt = []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_MC = [pred for sublist in total_MC for pred in sublist]
        combined_chr = [pred for sublist in total_chr for pred in sublist]
        combined_pos = [pred for sublist in total_pos for pred in sublist]
        combined_ref = [pred for sublist in total_ref for pred in sublist]
        combined_alt = [pred for sublist in total_alt for pred in sublist]

    
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_acc = np.concatenate(combined_accs)
        final_MC = np.concatenate(combined_MC)
        final_chr = np.concatenate(combined_chr)
        final_pos = np.concatenate(combined_pos)
        final_ref = np.concatenate(combined_ref)
        final_alt = np.concatenate(combined_alt)
        
        total_acc = metric.compute(predictions=final_acc, references=final_true)['accuracy']
        total_auc = roc_auc_score(final_true, final_pred[:,1])
        total_f1 = f1_score(final_true, final_acc, average='weighted')
        total_mcc = matthews_corrcoef(final_true, final_acc)
        total_recall = recall_score(final_true, final_acc, average='weighted')
        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体准确率:{total_acc}")
        logger.info(f"整体AUC: {total_auc}")
        logger.info(f"整体f1: {total_f1}")
        logger.info(f"整体recall: {total_recall}")
        logger.info(f"整体mcc: {total_mcc }")
        
        with open('finetune_output/v4_clnsig_unmask_minus_815/output_prediction_vali_825.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['chr', 'pos', 'ref', 'alt', 'prediction', 'probability', 'MC'])
            for i in range(len(final_true)):
                '''
                num_chrom = final_chrom[i][3:]
                if num_chrom == 'M':
                    num_chrom = 'MT'
                
                try:
                    MC = ''
                    for record in vcf_reader.fetch(num_chrom , final_pos[i]-1, final_pos[i]):  # pysam的pos是0-based
                        #if record.pos == final_pos[i]:
                        #    if 'MC' in record.info.keys():
                        #        MC = record.info['MC'][0].split('|')[1]
                        #    else:
                        #        MC = ''
                        if record.info['CLNVC'] == 'single_nucleotide_variant' and 'MC' in record.info.keys():
                            MC = record.info['MC'][0].split('|')[1]
                    if MC =='':
                        logger.info(f"{num_chrom}号染色体的{final_pos[i]-1} MC 没有查到")
                except ValueError:
                    print(f"Warning: 染色体 {num_chrom} 不存在于VCF文件中")
                except KeyError:
                    print(f"Warning: 位置 {num_chrom}:{final_pos[i]} 未找到匹配变异")
                '''  
                writer.writerow([final_chr[i], final_pos[i], final_ref[i], final_alt[i], 'Benign' if final_acc[i] == 0 else 'Pathogenic', final_pred[i], final_MC[i]])

        
        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        
        # 绘制混淆矩阵
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['benign', 'pathogenic'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        #disp.plot(cmap=plt.cm.Blues)
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix  For Identifying CLNSIG ')
        #plt.show()
        plt.savefig(f'finetune_output/v4_clnsig_unmask_minus_815/confusion_matrix_merge_vali_825.jpg')

        n_classes = final_pred.shape[1]
        fpr, tpr, _ = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'finetune_output/v4_clnsig_unmask_minus_815/auc_merge_vali_825.jpg')
        
def inference_AF():

    ####################################################################
    # Load dataset
    ####################################################################
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    num_process = 4
    train_dataset = clm_tokenized_ds["train"]
    test_dataset = clm_tokenized_ds["test"] #.select(range(200000))
    train_dataset = train_dataset.filter(lambda example: example["AF"] != [] and example["AF"] != None, num_proc=40)
    test_dataset = test_dataset.filter(lambda example: example["AF"] != None, num_proc=40)
    ft = FrequencyTransformer(train_dataset, freq_column ='AF')
    test_dataset = ft.quantile_normalize_large_dataset(dataset=test_dataset, freq_column='AF')
    logger.info(f"train_dataset AF detail  info is {test_dataset['AF'][0:30]}")
    logger.info(f"train_dataset normalized_AF detail  info is {test_dataset['normalized_AF'][0:30]}")
    logger.info(f"train_dataset weight detail  info is {test_dataset['weight'][0:30]}")
    logger.info(f"train_dataset inverse_transform(normalized_AF) detail  info is {ft.inverse_transform(np.array(test_dataset['normalized_AF'][0:30]))}")
    #test_dataset = test_dataset.select_columns(['input_ids', 'AF', 'location'])
    

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" # "/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/multi_species/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-61500"#
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v4_af_weighthuberloss_822/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/AF_regression1/human/genomix-masked_lm-1024/checkpoint-50000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_AF/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-18500"#""
    #model_finetune_merge_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_AFv1/human/genomix-masked_lm-1024/checkpoint-500/merge"
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
                model_pretraied_local_path,
                config=genomix_config,
                local_files_only=True,
            )

    model = GenomixPeftAF(       
        model= genomix_masked_model,
        config=genomix_config,
        lora_config = lora_config,
    )
    print(f"State_dict Length of GenomixInfeModelAF is:{len(model.state_dict())}")
    model.load_pretrained(model_finetune_local_path)
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")


    model.config.use_cache = False
    model.to(training_args.device)
    
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
    
        
    data_collator = DataCollatorForMaskedLMAF(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=600, shuffle=False, collate_fn=data_collator,num_workers=num_process,sampler=sampler)
    all_preds = []
    all_trues = []
    all_MC = []
    model.eval()
    for batch in dataloader: 
        labels = batch['labels']
        input_ids = batch['input_ids'].to(training_args.device)
        refseq_ids = batch['refseq_ids'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, refseq_ids =refseq_ids, return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        preds = logits.cpu()
        labels = labels.reshape(-1)
        preds = preds.reshape(-1)
        labels_mask = labels != -100
        #y_true_valid = labels[labels_mask]
        y_pred_valid = ft.inverse_transform(preds[labels_mask].numpy())

        y_true_valid = batch["AF"].reshape(-1)
        if len(y_true_valid) > 0:
            mse1 = mean_squared_error(y_true_valid,y_pred_valid)      
            r2_s = r2_score(y_true_valid,y_pred_valid)
            #brier_score = brier_score_loss(y_true_valid,y_pred_valid)      
            corr1 = pearsonr(y_pred_valid, y_true_valid)[0]
            spearman_r, p_value = spearmanr(y_pred_valid, y_true_valid)
            all_preds.append(y_pred_valid)
            all_trues.append(y_true_valid.numpy())
            all_MC.append(batch['MC'])
            logger.info(f"mse: {mse1}, r2_score: {r2_s}, pearsonr: {corr1}, spearmanr:{spearman_r}")
        
    total_preds = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_preds = []
        combined_MC = []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_MC = [pred for sublist in total_MC for pred in sublist]
   
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_MC = np.concatenate(combined_MC)

        final_mse = mean_squared_error(final_true, final_pred)
        final_pearsonr = pearsonr(final_true, final_pred)[0]
        final_spearmanr, p_value = spearmanr(final_true, final_pred)

        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体mse: {final_mse}")
        logger.info(f"整体pearsonr: {final_pearsonr}")
        logger.info(f"整体r2_score: {r2_score(final_true, final_pred)}")
        logger.info(f"整体spearmanr: {final_spearmanr}")
        
        with open('finetune_output/v4_af_weighthuberloss_822/output_test_826.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'prediction', 'MC'])
            for i in range(len(final_true)):
                #for j in range(len(final_true[i])):
                writer.writerow([final_true[i], final_pred[i], final_MC[i]])

        
        plt.figure(figsize=(8,6))
        sns.scatterplot(x=final_true, y=final_pred, alpha=0.6)
        plt.plot([min(final_true), max(final_true)], [min(final_true), max(final_true)], 
                'r--', label='Perfect Fit')  # 对角线

        # 标注指标
        text = f'Spearman r = {final_spearmanr:.3f}\nMSE = {final_mse:.3f}'
        plt.gca().text(0.05, 0.95, text, transform=plt.gca().transAxes,
                    ha='left', va='top', bbox=dict(facecolor='white', alpha=0.8))

        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title('AF Regression Performance')
        plt.legend()
        plt.savefig(f'finetune_output/v4_af_weighthuberloss_822/af_scatter_test_826.jpg')

        residuals = final_true - final_pred
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        sns.histplot(residuals, kde=True)
        plt.title(f'Residual Distribution\nMSE = {final_mse:.5f}')

        plt.subplot(1,2,2)
        sns.scatterplot(x=final_pred, y=residuals)
        plt.axhline(0, color='r', linestyle='--')
        plt.title(f'Residuals vs Predicted\nPearson r = {final_pearsonr:.5f}')
        plt.tight_layout()
        #plt.show()
        plt.savefig(f'finetune_output/v4_af_weighthuberloss_822/af_residure_test_826.jpg')


def inference_AFClass():

    ####################################################################
    # Load dataset
    ####################################################################
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    num_process = 4
    test_dataset = clm_tokenized_ds["test"]
    test_dataset = test_dataset.filter(lambda example: example["AF_id"] != [] and example["AF_id"] != None, num_proc=40)
    '''
    def reset_labels(example):
        if float(example["AF"][0]) <=0.01:
            example["AF_class"] = 0  
        else:
            example["AF_class"] = 1
        return example
    test_dataset = test_dataset.map(reset_labels)
    '''
    logger.info(f"after filter dataset is {clm_tokenized_ds}")
    #test_dataset = test_dataset.select_columns(['input_ids', 'AF_class', 'location'])
    #test_dataset  = test_dataset .select(range(4000))

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-500" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v3_af_inter_6class/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_af_class_focal/human/genomix-masked_lm-1024"  #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"
    model_finetune_peft_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_AF_Class/human/genomix-masked_lm-1024/checkpoint-20000/peft"
    
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    '''
    if os.path.isdir(model_finetune_local_path):
        last_checkpoint_ft = get_last_checkpoint(model_finetune_local_path)
        if last_checkpoint_ft is None and len(os.listdir(model_finetune_local_path)) > 0:
            raise ValueError(
                f"Output directory ({model_finetune_local_path}) already exists and is not empty. "
            )
    logger.info(f"inference model from : {last_checkpoint_ft}")
    #model_file_name = "pytorch_model.bin"
    #model_pretraied_local_path = os.path.join(model_pretraied_local_path, model_file_name)
    '''
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )
    model = GenomixPeftAFClass(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            #model_name_or_path = model_finetune_merge_path,
    ) 
    #model = PeftModel.from_pretrained(model, model_finetune_merge_path, device_map="auto") 
    #logger.info(model)

    logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")
    model.config.use_cache = False
    model.to(training_args.device)
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
        
    data_collator = DataCollatorForMaskedAFClass(tokenization.tokenizer, mlm_probability=0.01)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1200, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    #all_pos = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels = batch['labels']
        mask_input_ids = batch['input_ids'].to(training_args.device)
        #mask_input_ids = batch['input_ids'].to(device1)
        with torch.no_grad():
            alt_out = model(input_ids=mask_input_ids,  return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        #logits = logits[:,:1024,:]
        logits = logits.cpu()
        preds = F.softmax(logits, dim=-1)
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 

        labels_mask = labels != -100
        labels = labels[labels_mask]
        preds =  preds[labels_mask]
        preds_acc = preds_acc[labels_mask]

        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())
        all_MC.append(batch['MC'])
        #all_pos.append(batch['pos'])
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        accuracy = metric.compute(predictions=preds_acc, references=labels)
        auc_score = roc_auc_score(labels, preds[:,1], multi_class='ovr')
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc, average='weighted')
        #print(f'auc = {auc} \n f1 = {f1}')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")

    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    #total_pos = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    #torch.distributed.gather_object(
    #    all_pos,
    #    total_pos if training_args.local_rank == 0 else None,
    #    dst=0
    #) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_MC= []
        #combined_pos= []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_MC = [pred for sublist in total_MC for pred in sublist]
        #combined_pos = [pred for sublist in total_pos for pred in sublist]
        '''
        for i in range(len(test_dataset)):
            combined_trues.append(total_trues[i % training_args.gpus][i // training_args.gpus]) 
        for i in range(len(test_dataset)):
            combined_accs.append(total_accs[i % training_args.gpus][i // training_args.gpus]) 
        for i in range(len(test_dataset)):
            combined_preds.append(total_preds[i % training_args.gpus][i // training_args.gpus])
        ''' 
   
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_acc = np.concatenate(combined_accs)
        final_MC = np.concatenate(combined_MC)
        #final_pos = np.concatenate(combined_pos)

        total_acc = metric.compute(predictions=final_acc, references=final_true)['accuracy']
        total_auc = roc_auc_score(final_true, final_pred[:,1])
        total_f1 = f1_score(final_true, final_acc, average='weighted')
        total_mcc = matthews_corrcoef(final_true, final_acc)
        total_recall = recall_score(final_true, final_acc, average='weighted')
        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体准确率:{total_acc}")
        logger.info(f"整体AUC: {total_auc}")
        logger.info(f"整体f1: {total_f1}")
        logger.info(f"整体recall: {total_recall}")
        logger.info(f"整体mcc: {total_mcc }")

        with open(f'image/final/AF_inter_V41/{training_args.local_rank}_output_merge_best.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction','MC'])
            for i in range(len(final_true)):
                #for j in range(len(total_trues[i])):
                '''
                num_chrom = final_chrom[i][3:]
                if num_chrom == 'M':
                    num_chrom = 'MT'
                try:
                    MC = ''
                    for record in vcf_reader.fetch(num_chrom , final_pos[i]-1, final_pos[i]):  # pysam的pos是0-based
                        if record.info['CLNVC'] == 'single_nucleotide_variant' and 'MC' in record.info.keys():
                            MC = record.info['MC'][0].split('|')[1]                                      

                    if MC =='':
                        logger.info(f"{num_chrom}号染色体的{final_pos[i]-1}MC 没有查到")
                except ValueError:
                    print(f"Warning: 染色体 {num_chrom} 不存在于VCF文件中")
                except KeyError:
                    print(f"Warning: 位置 {num_chrom}:{final_pos[i]} 未找到匹配变异") 
                '''           
                writer.writerow([final_true[i], final_pred[i], final_acc[i],final_MC[i]])


        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        
        # 绘制混淆矩阵
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['low-frequency', 'high-frequency'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        #disp.plot(cmap=plt.cm.Blues)
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix For Mutation frequency')
        #plt.show()
        plt.savefig(f'image/final/AF_inter_V41/{training_args.local_rank}confusion_matrix_merge_best.jpg')

        n_classes = final_pred.shape[1]
        fpr, tpr, _ = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'image/final/AF_inter_V41/{training_args.local_rank}_auc_merge_best.jpg')


def inference_AF_Mutil_Class():

    ####################################################################
    # Load dataset
    ####################################################################
    #tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    num_process = 4
    test_dataset = clm_tokenized_ds["test"]
    test_dataset = test_dataset.filter(lambda example: example["AF_id"] != [] and example["AF_id"] != None, num_proc=40)

    logger.info(f"after filter dataset is {clm_tokenized_ds}")
    #test_dataset = test_dataset.select_columns(['input_ids', 'AF_class', 'location'])
    #test_dataset  = test_dataset .select(range(4000))

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-500" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v4_af_inter_810/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_af_class_focal/human/genomix-masked_lm-1024"  #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"

    
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )
    model = GenomixPeftAFClass(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            #model_name_or_path = model_finetune_merge_path,
    ) 

    logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")
    model.config.use_cache = False
    model.to(training_args.device)
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
        
    data_collator = DataCollatorForMaskedAFClass(tokenization.tokenizer, mlm_probability=0.01)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1200, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    #all_pos = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels = batch['labels']
        mask_input_ids = batch['input_ids'].to(training_args.device)
        #mask_input_ids = batch['input_ids'].to(device1)
        with torch.no_grad():
            alt_out = model(input_ids=mask_input_ids,  return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        #logits = logits[:,:1024,:]
        logits = logits.cpu()
        preds = F.softmax(logits, dim=-1)
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 

        labels_mask = labels != -100
        labels = labels[labels_mask]
        preds =  preds[labels_mask]
        preds_acc = preds_acc[labels_mask]

        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())
        all_MC.append(batch['MC'])
        #all_pos.append(batch['pos'])
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        accuracy = metric.compute(predictions=preds_acc, references=labels)
        if len(np.unique(labels)) == preds.shape[-1]: 
            auc_score = roc_auc_score(labels, preds, multi_class='ovr')
        else:
            auc_score = None
        #auc_score = roc_auc_score(labels, preds[:,1], multi_class='ovr')
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc, average='weighted')
        #print(f'auc = {auc} \n f1 = {f1}')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")

    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    #total_pos = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    #torch.distributed.gather_object(
    #    all_pos,
    #    total_pos if training_args.local_rank == 0 else None,
    #    dst=0
    #) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_MC= []
        #combined_pos= []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_MC = [pred for sublist in total_MC for pred in sublist]
        #combined_pos = [pred for sublist in total_pos for pred in sublist]
        '''
        for i in range(len(test_dataset)):
            combined_trues.append(total_trues[i % training_args.gpus][i // training_args.gpus]) 
        for i in range(len(test_dataset)):
            combined_accs.append(total_accs[i % training_args.gpus][i // training_args.gpus]) 
        for i in range(len(test_dataset)):
            combined_preds.append(total_preds[i % training_args.gpus][i // training_args.gpus])
        ''' 
   
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_acc = np.concatenate(combined_accs)
        final_MC = np.concatenate(combined_MC)
        #final_pos = np.concatenate(combined_pos)

        total_acc = metric.compute(predictions=final_acc, references=final_true)['accuracy']
        #total_auc = roc_auc_score(final_true, final_pred[:,1])
        total_auc = roc_auc_score(final_true, final_pred, multi_class='ovr')
        total_f1 = f1_score(final_true, final_acc, average='weighted')
        total_mcc = matthews_corrcoef(final_true, final_acc)
        total_recall = recall_score(final_true, final_acc, average='weighted')
        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体准确率:{total_acc}")
        logger.info(f"整体AUC: {total_auc}")
        logger.info(f"整体f1: {total_f1}")
        logger.info(f"整体recall: {total_recall}")
        logger.info(f"整体mcc: {total_mcc }")

        with open(f'image/AF/6class_output_merge_v41_masked.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction','MC'])
            for i in range(len(final_true)):          
                writer.writerow([final_true[i], final_pred[i], final_acc[i],final_MC[i]])

        
        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)      
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['10%-1', '1%-10%', '0.1%-1%', '0.01%-0.1%', '0.001%-0.01%', '0.0001%-0.001%'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        #disp.plot(cmap=plt.cm.Blues)
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix For Mutation frequency')
        #plt.show()
        plt.savefig(f'image/AF/6class_merge_cm_v41_masked.jpg')
        '''
        n_classes = final_pred.shape[1]
        fpr, tpr, _ = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'image/final/AF_inter_V41/{training_args.local_rank}_auc_merge_best.jpg')
        '''
        final_true_onehot = np.eye(6)[final_true.reshape(-1)]
        n_classes = final_pred.shape[1]
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(final_true_onehot[:, i], final_pred[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

        mean_tpr /= n_classes
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

        plt.figure()
        plt.figure()
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'yellow', 'gray', 'brown'])
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color,
                    label='ROC curve of class {0} (area = {1:0.2f})'
                    ''.format(i, roc_auc[i]))
        
        plt.plot(fpr["macro"], tpr["macro"],
            label='macro-average ROC curve (area = {0:0.2f})'
                ''.format(roc_auc["macro"]),
            color='navy', linestyle=':', linewidth=4)
        
        #plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'image/AF/6class_AUC_v41_masked.jpg')


def inference_ner():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    num_process = 4

    test_dataset = clm_tokenized_ds["test"]


    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v4_ner_unmask_811/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_ner_conft_1/human/genomix-masked_lm-1024/cp-20500-backup" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"
    
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )

    model = GenomixWithNerConft(       
        model= genomix_masked_model,
        config=genomix_config,
        lora_config = lora_config,
    )
    print(len(model.state_dict()))
    model.load_pretrained(model_finetune_local_path)
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")
    



    model.config.use_cache = False
    model.to(training_args.device)
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")  
        
    data_collator = DataCollatorForMaskedLMNer(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1000, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    #all_pos = []
    all_location = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels = batch['labels']
        input_ids = batch['input_ids'].to(training_args.device)
        refseq_id = batch['refseq_id'].to(training_args.device)
        #mask_input_ids = batch['input_ids'].to(device1)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        logits = logits.cpu()
        preds = F.softmax(logits, dim=1)
        preds = F.softmax(preds, dim=-1)        
        preds_acc = preds.argmax(dim=-1)
        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())
        all_MC.append(batch['MC'])
        #all_pos.append(batch['pos'])
        all_location.append(batch['location'])
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")
        
        accuracy = metric.compute(predictions=preds_acc, references=labels)
        auc_score = roc_auc_score(labels, preds[:,1], multi_class='ovr')
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc)
        #print(f'auc = {auc} \n f1 = {f1}')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")

    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    #total_pos = [None for _ in range(num_process)]
    total_location = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    #torch.distributed.gather_object(
    #    all_pos,
    #    total_pos if training_args.local_rank == 0 else None,
    #    dst=0
    #) 
    torch.distributed.gather_object(
        all_location,
        total_location if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_MC = []
        #combined_pos = []

        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        #combined_MC = [pred for sublist in total_MC for pred in sublist]
        #combined_pos = [pred for sublist in total_pos for pred in sublist]

        final_true = np.concatenate([sub for sub_com in combined_trues for sub in sub_com])
        final_pred = np.concatenate([sub for sub_com in combined_preds for sub in sub_com])
        final_acc = np.concatenate([sub for sub_com in combined_accs for sub in sub_com]) 
        #final_MC = np.concatenate([sub for sub_com in combined_MC for sub in sub_com]) 
        #final_chrom = np.concatenate(combined_chrom)
        #final_pos = np.concatenate(combined_pos)
        #gc.collect()
        logger.info(f"vali datasets totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_acc, references=final_true)['accuracy']}")
        logger.info(f"整体AUC: {roc_auc_score(final_true, final_pred[:,1])}")
        logger.info(f"整体f1: {f1_score(final_true, final_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_true, final_acc)}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_true, final_acc)}")
        

        with open('finetune_output/v4_ner_unmask_811/ner_inter_V41_test_827.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction','MC'])
            #print(np.array(total_trues).shape)
            #print(np.array(total_preds).shape)
            #print(np.array(total_accs).shape)
            #print(np.array(total_location).shape)
            #print(np.array(total_MC).shape)
            for i in range(len(total_trues)):
                for j in range(len(total_trues[i])):
                    for k in range(len(total_trues[i][j])):
                        location = total_location[i][j][k]
                        '''
                        num_chrom = total_chrom[i][j][k][3:]
                        if num_chrom == 'M':
                            num_chrom = 'MT'
                        try:
                            MC = ''

                            for record in vcf_reader.fetch(num_chrom , total_pos[i][j][k]-1, total_pos[i][j][k]):  # pysam的pos是0-based
                                if record.info['CLNVC'] == 'single_nucleotide_variant' and 'MC' in record.info.keys():
                                    MC = record.info['MC'][0].split('|')[1]

                            if MC =='':
                                logger.info(f"{num_chrom}号染色体的{total_pos[i][j][k]-1} MC 没有查到")
                        except ValueError:
                            print(f"Warning: 染色体 {num_chrom} 不存在于VCF文件中")
                        except KeyError:
                            print(f"Warning: 位置 {num_chrom}:{total_pos[i][j][k]} 未找到匹配变异")
                        '''
                        writer.writerow([total_trues[i][j][k][location], total_preds[i][j][k][location], total_accs[i][j][k][location], total_MC[i][j][k]])
        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        
        # 绘制混淆矩阵
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['non-mutated', 'mutated']) #, normalize=True, values_format='.2f'
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        #disp.plot(cmap=plt.cm.Blues)
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Mutation NER Confusion Matrix')
        #plt.show()
        plt.savefig(f'finetune_output/v4_ner_unmask_811/ner_inter_V41_confusion_matrix_test_827.jpg')

        #final_true_onehot = np.eye(3)[final_true.reshape(-1)]
        n_classes = final_pred.shape[1]
        fpr, tpr, thresholds = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)

        # 绘制AUC曲线
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  # 随机猜测线
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        #plt.xlabel('False Positive Rate', fontsize=12)
        #plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Mutation Named Entity Recognition (ROC)', fontsize=14)
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.savefig(f'finetune_output/v4_ner_unmask_811/ner_inter_V41_auc_test_827.jpg')
        


def plaint_plt():
    file_path = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/image/clnsig_human_2class/output_merge.csv'
    df = pd.read_csv(file_path, header=None, skiprows=1)
    true_labels = df.iloc[:, 0].values.astype(float)
    prob_strings = df.iloc[:, 1].str.strip('[]')  # 去除方括号
    prob_pairs = prob_strings.str.split(expand=True)  # 按空格分割
    if prob_pairs.shape[1] < 2:
        raise ValueError("预测概率列格式不正确，应为'[prob0 prob1]'")
    pred_probs = prob_pairs[1].astype(float).values
    print(np.unique(true_labels))
    print(pred_probs.shape)
    fpr, tpr, thresholds = roc_curve(true_labels, pred_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(f'image/clnsig_human_2class/auc_picture.jpg')

def genemodel_peft_to_genomix():
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_clnsig_inter/inter/genomix-masked_lm-1024/checkpoint-50000"
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )
    model = GenomixPeftCLNSIGTwo(   #GenomixPeftAFClass
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
            #model_name_or_path = model_finetune_merge_path,
    ) 
    merged_model = model.merge_and_unload()
    print(type(merged_model))
    output_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_clnsig_inter/inter/genomix-masked_lm-1024/merge"
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    print(f"Saving merged model to {output_path}")
    merged_model.save_pretrained(output_path, safe_serialization=False)
    #tokenizer.save_pretrained(output_path)
    print("Merge completed successfully!")

    #model = PeftModel.from_pretrained(model, model_finetune_merge_path, device_map="auto") 
    #logger.info(model)

    logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 



def inference_effect_size():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Effect_size/GTEx_Cells_Cultured"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    num_process = 4
    train_dataset = clm_tokenized_ds["train"]
    test_dataset = clm_tokenized_ds["vali"] 
    logger.info(f"train_dataset info is {test_dataset}")

    

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" # "/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/multi_species/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-61500"#
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_EffectSize_Cells_Cultured/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/AF_regression1/human/genomix-masked_lm-1024/checkpoint-50000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_AF/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-18500"#""
    #model_finetune_merge_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Variant_AFv1/human/genomix-masked_lm-1024/checkpoint-500/merge"
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    
    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
                model_pretraied_local_path,
                config=genomix_config,
                local_files_only=True,
            )

    model = GenomixPeftES(       
        model= genomix_masked_model,
        config=genomix_config,
        lora_config = lora_config,
    )
    print(f"State_dict Length of GenomixInfeModelAF is:{len(model.state_dict())}")
    model.load_pretrained(model_finetune_local_path)
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")


    model.config.use_cache = False
    model.to(training_args.device)
    
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
    
        
    data_collator = DataCollatorMaskedLMES(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=600, shuffle=False, collate_fn=data_collator,num_workers=num_process,sampler=sampler)
    all_preds = []
    all_trues = []
    model.eval()
    for batch in dataloader: 
        labels = batch['labels']
        input_ids = batch['input_ids'].to(training_args.device)
        refseq_ids = batch['refseq_ids'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, refseq_ids =refseq_ids, return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        preds = alt_out.cpu()
        labels = labels.reshape(-1)
        preds = preds.reshape(-1)
        labels_mask = labels != -100
        y_true_valid = labels[labels_mask]
        y_pred_valid =  preds[labels_mask]

        if len(y_true_valid) > 0:
            mse1 = mean_squared_error(y_true_valid,y_pred_valid)      
            r2_s = r2_score(y_true_valid,y_pred_valid)
            #brier_score = brier_score_loss(y_true_valid,y_pred_valid)      
            corr1 = pearsonr(y_pred_valid, y_true_valid)[0]
            spearman_r, p_value = spearmanr(y_pred_valid, y_true_valid)
            all_preds.append(y_pred_valid)
            all_trues.append(y_true_valid.numpy())
            logger.info(f"mse: {mse1}, r2_score: {r2_s}, pearsonr: {corr1}, spearmanr:{spearman_r}")
        
    total_preds = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 

    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_preds = []

        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]

   
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)


        final_mse = mean_squared_error(final_true, final_pred)
        final_pearsonr = pearsonr(final_true, final_pred)[0]
        final_spearmanr, p_value = spearmanr(final_true, final_pred)

        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体mse: {mean_squared_error(final_true, final_pred)}")
        logger.info(f"整体pearsonr: {pearsonr(final_true, final_pred)[0]}")
        logger.info(f"整体r2_score: {r2_score(final_true, final_pred)}")
        logger.info(f"整体spearmanr: {final_spearmanr}")
        
        with open('finetune_output/ft_EffectSize_Cells_Cultured/output_825.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'prediction'])
            for i in range(len(final_true)):
                #for j in range(len(final_true[i])):
                writer.writerow([final_true[i], final_pred[i]])

        
        plt.figure(figsize=(8,6))
        sns.scatterplot(x=final_true, y=final_pred, alpha=0.6)
        plt.plot([min(final_true), max(final_true)], [min(final_true), max(final_true)], 
                'r--', label='Perfect Fit')  # 对角线

        # 标注指标
        text = f'Pearson r = {final_pearsonr:.3f}\nMSE = {final_mse:.3f}'
        plt.gca().text(0.05, 0.95, text, transform=plt.gca().transAxes,
                    ha='left', va='top', bbox=dict(facecolor='white', alpha=0.8))

        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title('AF Regression Performance')
        plt.legend()
        plt.savefig(f'finetune_output/ft_EffectSize_Cells_Cultured/af_scatter_test_825.jpg')

        residuals = final_true - final_pred
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        sns.histplot(residuals, kde=True)
        plt.title(f'Residual Distribution\nMSE = {final_mse:.5f}')

        plt.subplot(1,2,2)
        sns.scatterplot(x=final_pred, y=residuals)
        plt.axhline(0, color='r', linestyle='--')
        plt.title(f'Residuals vs Predicted\nPearson r = {final_pearsonr:.5f}')
        plt.tight_layout()
        #plt.show()
        plt.savefig(f'finetune_output/ft_EffectSize_Cells_Cultured/af_residure_test_825.jpg')

def inference_eqtl_cause():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/GTEx/GTEx_Blood"

    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    num_process = 4

    test_dataset = clm_tokenized_ds["vali"]
    

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/GTEx_Blood_822/inter/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_clnsig_inter/inter/genomix-masked_lm-1024/checkpoint-50000"  
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",

    if model_pretraied_local_path != "":
        genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )
    model = GenomixPeftGTEx(
            model = genomix_masked_model,
            config = genomix_config, 
            lora_config = lora_config,
    ) 
    logger.info(f"length of state_dict of GenomixPeftCLNSIGTwo: {len(model.state_dict().keys())}")
    model.load_pretrained(model_finetune_local_path) 
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")

    model.config.use_cache = False
    model.to(training_args.device)
    
    
 
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
       
    data_collator = DataCollatorMaskedGTEx(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=600, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_chr = []
    all_pos = []
    all_ref = []
    all_alt = []
    model.eval()
    for batch in dataloader:

        labels = batch['labels']
        input_ids = batch['input_ids'].to(training_args.device)
        refseq_ids = batch['refseq_id'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, refseq_ids=refseq_ids,  return_dict=True)
        if isinstance(alt_out, tuple):
            print(f"alt_out is tuple")
            alt_out = alt_out[0]
        logits = alt_out
        logits = logits.cpu()
        preds = F.softmax(logits, dim=-1)
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 

        labels_mask = labels != -100
        labels = labels[labels_mask]
        preds =  preds[labels_mask]
        preds_acc = preds_acc[labels_mask]

        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())
        all_chr.append(batch['chr'])
        all_pos.append(batch['pos'])
        all_ref.append(batch['ref'])
        all_alt.append(batch['alt'])

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")
        accuracy = metric.compute(predictions=preds_acc, references=labels)
        auc_score = roc_auc_score(labels, preds[:,1])
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc, average='weighted')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")

    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_chr = [None for _ in range(num_process)]
    total_pos = [None for _ in range(num_process)]
    total_ref = [None for _ in range(num_process)]
    total_alt = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_chr,
        total_chr if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_pos,
        total_pos if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_ref,
        total_ref if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_alt,
        total_alt if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_chr = []
        combined_pos = []
        combined_ref = []
        combined_alt = []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_chr = [pred for sublist in total_chr for pred in sublist]
        combined_pos = [pred for sublist in total_pos for pred in sublist]
        combined_ref = [pred for sublist in total_ref for pred in sublist]
        combined_alt = [pred for sublist in total_alt for pred in sublist]

    
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_acc = np.concatenate(combined_accs)
        final_chr = np.concatenate(combined_chr)
        final_pos = np.concatenate(combined_pos)
        final_ref = np.concatenate(combined_ref)
        final_alt = np.concatenate(combined_alt)

        total_acc = metric.compute(predictions=final_acc, references=final_true)['accuracy']
        total_auc = roc_auc_score(final_true, final_pred[:,1])
        total_f1 = f1_score(final_true, final_acc, average='weighted')
        total_mcc = matthews_corrcoef(final_true, final_acc)
        total_recall = recall_score(final_true, final_acc, average='weighted')
        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体准确率:{total_acc}")
        logger.info(f"整体AUC: {total_auc}")
        logger.info(f"整体f1: {total_f1}")
        logger.info(f"整体recall: {total_recall}")
        logger.info(f"整体mcc: {total_mcc }")

        with open('finetune_output/GTEx_Blood_822/output_prediction_1015.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['chr', 'pos', 'ref', 'alt', 'label', 'probability', 'MC'])
            for i in range(len(final_true)):
                writer.writerow([final_chr[i], final_pos[i], final_ref[i], final_alt[i], final_true[i], final_acc[i], final_pred[i]])

        
        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        
        # 绘制混淆矩阵
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['noncausal', 'causal'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        #disp.plot(cmap=plt.cm.Blues)
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Identification of the causal relationship between variant and gene expression')
        #plt.show()
        plt.savefig(f'finetune_output/GTEx_Blood_822/confusion_matrix_merge_1015.jpg')

        n_classes = final_pred.shape[1]
        fpr, tpr, _ = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) of Causal relationship')
        plt.legend(loc="lower right")
        plt.savefig(f'finetune_output/GTEx_Blood_822/auc_merge_1015.jpg')        

def inference_combine():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnomad41_l024_tokened_vusintest_3X_910"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    num_process = 4

    tst_ds = clm_tokenized_ds["eval"]   #.select(range(500000))
    #test_dataset = test_dataset.filter(lambda example: example["CLNSIG_id"] != 2 and example["CLNSIG_id"] != '2', num_proc=40)
    tst_ds = tst_ds.filter(lambda example: example["CLNSIG_id"] <= 3  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    logger.info(f" The test dataset after filtering is: {tst_ds}")
    def reset_labels(example):
        if float(example["CLNSIG_id"]) <= 1:
            example["CLNSIG_class"] = 0  
        else:
            example["CLNSIG_class"] = 1
        return example
    tst_ds = tst_ds.map(reset_labels) 
  
    logger.info(f" The CLNSIG_id of test dataset is: {tst_ds.unique('CLNSIG_class')}") 
    tst_ds = tst_ds.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'pos', 'ref', 'alt'])
    
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_combine_3X_917/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_ner_conft_1/human/genomix-masked_lm-1024/cp-20500-backup" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"
    
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )

    model = GenomixMLMCombine3(       
        model= genomix_masked_model,
        config=genomix_config,
        lora_config = lora_config,
    )
    print(len(model.state_dict()))
    model.load_pretrained(model_finetune_local_path)
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")

    model.config.use_cache = False
    model.to(training_args.device)
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")  
        
    data_collator = DataCollatorForCRF(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        tst_ds,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(tst_ds, batch_size=600, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    all_pos = []
    all_location = []
    all_clnsig_preds = []
    all_clnsig_accs = []
    all_clnsig_trues = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels_ner = batch['labels_ner']
        labels_clnsig = batch['labels_clnsig']
        input_ids = batch['input_ids'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, return_dict=True)
        #print(alt_out)
        #print(alt_out.logits_ner)
        #print(alt_out.logits_clnsig)

        #if isinstance(alt_out, tuple):
        #    print(f"alt_out is tuple")
        #    alt_out = alt_out[0]
        logtis_ner = alt_out.logits_ner.cpu()
        preds_ner = F.softmax(logtis_ner, dim=1) 
        preds_ner = F.softmax(preds_ner, dim=-1) 
        ner_acc = preds_ner.argmax(dim=-1)
        
        probs = preds_ner[...,-1]
        thresholds = torch.quantile(probs, q=0.999, dim=1)
        #thresholds = torch.max(probs , dim=1)[0]
        ner_acc = (probs >= thresholds.unsqueeze(1)).to(torch.long)
        print(ner_acc.shape)
        pre_positions = find_one_positions(ner_acc)  # [5, 1]
        lable_positions = find_one_positions(labels_ner)  # [5, 2]
        distances =[]
        for a_p, b_p in zip(pre_positions, lable_positions):
            if a_p is not None and b_p is not None:
                if isinstance(a_p, tuple):
                    a_p = a_p[0]
                    distance = a_p - b_p
                    distances.append(distance)
                else:
                    distance = a_p - b_p
                    distances.append(distance)
        #print(distances)
        
        #distances = ([1]*1024)

        all_preds.append(preds_ner.numpy())
        all_acc.append(ner_acc.numpy())
        all_trues.append(labels_ner.numpy())
        all_MC.append(batch['MC'])
        all_pos.append(np.array(distances))
        all_location.append(batch['location'])

        labels_ner = labels_ner.reshape(-1)
        preds_ner = preds_ner.reshape(-1, preds_ner.shape[-1])      
        ner_acc = ner_acc.reshape(-1) 
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        accuracy = metric.compute(predictions=ner_acc, references=labels_ner)
        auc_score = roc_auc_score(labels_ner, preds_ner[:,1])
        f1 = f1_score(labels_ner, ner_acc, average='weighted') 
        recall =recall_score(labels_ner, ner_acc)
        mcc = matthews_corrcoef(labels_ner, ner_acc)
        logger.info(f"NER  accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")

        logtis_clnsig = alt_out.logits_clnsig.cpu()
        preds_clnsig = F.softmax(logtis_clnsig, dim=-1) 
        clnsig_acc = preds_clnsig.argmax(dim=-1)
        labels_mask = labels_clnsig != -100
        labels_clnsig = labels_clnsig[labels_mask]
        preds_clnsig =  preds_clnsig[labels_mask]
        clnsig_acc = clnsig_acc[labels_mask]

        all_clnsig_preds.append(preds_clnsig.numpy())
        all_clnsig_accs.append(clnsig_acc.numpy())
        all_clnsig_trues.append(labels_clnsig.numpy())

        labels_clnsig = labels_clnsig.reshape(-1)
        preds_clnsig = preds_clnsig.reshape(-1, preds_clnsig.shape[-1])
        clnsig_acc = clnsig_acc.reshape(-1) 

        accuracy_clnsig = metric.compute(predictions=clnsig_acc, references=labels_clnsig)
        auc_clnsig = roc_auc_score(labels_clnsig, preds_clnsig[:,1])
        f1_clnsig = f1_score(labels_clnsig, clnsig_acc, average='weighted') 
        recall_clnsig =recall_score(labels_clnsig, clnsig_acc)
        mcc_clnsig = matthews_corrcoef(labels_clnsig, clnsig_acc)
        logger.info(f"CLNSIG accuracy: {accuracy_clnsig['accuracy']} , auc: {auc_clnsig} , f1:{f1_clnsig} ,mcc:  {mcc_clnsig}, recall_score:{recall_clnsig}")



    logger.info(f"length of all_clnsig_trues is : {len(all_clnsig_trues)}")
    #logger.info(f"all_clnsig_trues.shapes is : {np.array(all_clnsig_trues).shape}")
    #logger.info(f"all_trues.shapes is : {np.array(all_trues).shape}")
    logger.info(f"length of all_clnsig_preds is : {len(all_clnsig_preds)}")
    logger.info(f"length of all_clnsig_accs is : {len(all_clnsig_accs)}")
    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_clnsig_preds = [None for _ in range(num_process)]
    total_clnsig_accs = [None for _ in range(num_process)]
    total_clnsig_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    total_pos = [None for _ in range(num_process)]
    total_location = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_clnsig_preds,
        total_clnsig_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_clnsig_accs,
        total_clnsig_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_clnsig_trues,
        total_clnsig_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_pos,
        total_pos if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_location,
        total_location if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_clnsig_trues = []
        combined_clnsig_accs = []
        combined_clnsig_preds = []
        combined_MC = []
        combined_pos = []

        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_clnsig_trues = [pred for sublist in total_clnsig_trues for pred in sublist]
        combined_clnsig_accs = [pred for sublist in total_clnsig_accs for pred in sublist]
        combined_clnsig_preds = [pred for sublist in total_clnsig_preds for pred in sublist]
        #combined_MC = [pred for sublist in total_MC for pred in sublist]
        combined_pos = [pred for sublist in total_pos for pred in sublist]

        final_true = np.concatenate([sub for sub_com in combined_trues for sub in sub_com])
        final_pred = np.concatenate([sub for sub_com in combined_preds for sub in sub_com])
        final_acc = np.concatenate([sub for sub_com in combined_accs for sub in sub_com]) 
        final_clnsig_true = np.concatenate([sub_com for sub_com in combined_clnsig_trues])
        final_clnsig_pred = np.concatenate([sub_com for sub_com in combined_clnsig_preds])
        final_clnsig_acc = np.concatenate([sub_com for sub_com in combined_clnsig_accs]) 
        #final_MC = np.concatenate([sub for sub_com in combined_MC for sub in sub_com]) 
        #final_chrom = np.concatenate(combined_chrom)
        final_pos = np.concatenate(combined_pos)
        #gc.collect()
        logger.info(f"NER totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_acc, references=final_true)['accuracy']}")
        logger.info(f"整体AUC: {roc_auc_score(final_true, final_pred[:,1])}")
        logger.info(f"整体f1: {f1_score(final_true, final_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_true, final_acc)}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_true, final_acc)}")

        logger.info(f"CLNSIG totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_clnsig_acc, references=final_clnsig_true)['accuracy']}")
        logger.info(f"整体AUC: {roc_auc_score(final_clnsig_true, final_clnsig_pred[:,1])}")
        logger.info(f"整体f1: {f1_score(final_clnsig_true, final_clnsig_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_clnsig_true, final_clnsig_acc)}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_clnsig_true, final_clnsig_acc)}")
        

        with open('finetune_output/ft_combine_3X_917/ner_records_test_thresholds0.999_925.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction','MC','distance'])
            for i in range(len(total_trues)):
                for j in range(len(total_trues[i])):
                    for k in range(len(total_trues[i][j])):
                        location = total_location[i][j][k]
                        writer.writerow([total_trues[i][j][k][location], total_preds[i][j][k][location], total_accs[i][j][k][location], total_MC[i][j][k], final_pos[i]])

        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['non-mutated', 'mutated']) #, normalize=True, values_format='.2f'
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f') 
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Mutation NER Confusion Matrix')
        plt.savefig(f'finetune_output/ft_combine_3X_917/ner_confusion_matrix_test_thresholds0.999_925.jpg')
        
        fpr, tpr, thresholds = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)
        # 绘制AUC曲线
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  # 随机猜测线
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        #plt.xlabel('False Positive Rate', fontsize=12)
        #plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Mutation Named Entity Recognition (ROC)', fontsize=14)
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.savefig(f'finetune_output/ft_combine_3X_917/ner_inter_V41_auc_test_thresholds0.999_925.jpg')
        
        with open('finetune_output/ft_combine_3X_917/clnsig_records_test_thresholds0.999_925.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['ture', 'prediction', 'probability'])
            for i in range(len(final_clnsig_true)):
                writer.writerow([final_clnsig_true[i], final_clnsig_acc[i], final_clnsig_pred[i]]) #[final_chr[i], final_pos[i], final_ref[i], final_alt[i],final_MC[i]

        
        cm = confusion_matrix(final_clnsig_true, final_clnsig_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['benign', 'pathogenic'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix  For Identifying CLNSIG ')
        #plt.show()
        plt.savefig(f'finetune_output/ft_combine_3X_917/clnsig_confusion_matrix_test_thresholds0.999_925.jpg')

        fpr, tpr, _ = roc_curve(final_clnsig_true, final_clnsig_pred[:,1])
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.savefig(f'finetune_output/ft_combine_3X_917/clnsig_auc_test_thresholds0.999_925.jpg')
        '''
        plt.figure(figsize=(10, 6))
        sns.kdeplot(final_pos, fill=True, color='red', alpha=0.5)
        plt.title('The distribution of the distance between the prediction and the label')
        plt.xlabel('distance')
        plt.ylabel('density')
        plt.grid(alpha=0.3)
        plt.savefig(f'finetune_output/ft_combine_903/distribution_distance_907_shreshold0.999.jpg')
        '''
def inference_crf():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    num_process = 4

    test_dataset = clm_tokenized_ds["test"]
    test_dataset = test_dataset.filter(lambda example: example["CLNSIG_id"] != 2 and example["CLNSIG_id"] != '2', num_proc=40)
    
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/combine_ner_clnsig_829/inter/genomix-masked_lm-1024/best_model/" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_ner_conft_1/human/genomix-masked_lm-1024/cp-20500-backup" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"
    model_crf_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/crf_combine+weight_901/inter/genomix-masked_lm-1024/checkpoint-4000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/crf_ner_829/inter/genomix-masked_lm-1024/checkpoint-1000"
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )

    combine_model = GenomixMLMCombine2(       
        model= genomix_masked_model,
        config=genomix_config,
        lora_config = lora_config,
    )
    print(len(combine_model.state_dict()))
    combine_model.load_pretrained(model_finetune_local_path)
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")
    model = GenomixMLMCRF(
        model = combine_model,
        config=genomix_config, 
        num_labels = 2
    )
    model.load_pretrained(model_crf_local_path)
    logger.info(f"Complete the loading of weights from :{model_crf_local_path}")
    model.config.use_cache = False
    model.to(training_args.device)
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")  
        
    data_collator = DataCollatorForCRF(tokenization.tokenizer, mlm_probability=0.15)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=600, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    
    from torchcrf import CRF
    #print(torchcrf.__version__)
    print("~~~~~~~~~~~")

    #all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    #all_pos = []
    all_location = []
    all_clnsig_preds = []
    all_clnsig_accs = []
    all_clnsig_trues = []
    model.eval()
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels_ner = batch['labels_ner'].to(training_args.device)
        #labels_clnsig = batch['labels_clnsig'].to(training_args.device)
        input_ids = batch['input_ids'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, labels_ner=labels_ner)


        #if isinstance(alt_out, tuple):
        #    print(f"alt_out is tuple")
        #    alt_out = alt_out[0]
        labels_ner = batch['labels_ner']
        labels_clnsig = batch['labels_clnsig']
        preds_ner = alt_out.logits_ner.cpu()
        logits = torch.tensor(preds_ner, dtype=torch.float32)
        logits = F.softmax(logits, dim=1)
        logits = F.softmax(logits, dim=-1)
        logits = logits.cuda()
        #paths = model.crf.decode(logits)
        
        marginals = model.compute_marginals_manual(logits, model.crf)  # [batch, seq_len, num_labels]
        
        threshold = 0.0027276986515   # <-- lower threshold to allow more 1s
        print(f"current threshold is:{threshold}")

        paths = (marginals[:, :, 1] > threshold).long()
        paths[:, :2] = 0
        print(paths)
        data_detail = basic_statistical_analysis(marginals[:, :, 1].detach())
        print(data_detail)
        ner_acc = paths.cpu()

        '''
        print(f"count of postive from crf output is :{np.count_nonzero(paths)}")
        preds_ner = np.zeros_like(labels_ner)
        for i, p in enumerate(paths):
            preds_ner[i, :len(p)] = p
        #preds_ner = F.softmax(preds_ner, dim=-1) 
        #ner_acc = preds_ner.argmax(dim=-1)
        ner_acc = preds_ner
        '''
        #all_preds.append(preds_ner.numpy())
        probability = marginals[:, :, 1]
        probability = probability.reshape(-1)
        #logger.info(f"max of marginals in dim = -1 is:{torch.max(probability)}")
        logits_ner = torch.tensor(marginals, dtype=torch.float32).cpu()
        logits_ner = logits_ner.reshape(-1, logits_ner.shape[-1])
        #ner_acc = logits_ner.argmax(dim=-1)
        

        all_acc.append(ner_acc)
        all_trues.append(labels_ner.numpy())
        all_MC.append(batch['MC'])
        all_location.append(batch['location'])
        labels_ner = labels_ner.reshape(-1)
        #preds_ner = preds_ner.reshape(-1, preds_ner.shape[-1])      
        ner_acc = ner_acc.reshape(-1) 
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        accuracy = metric.compute(predictions=ner_acc, references=labels_ner)
        #auc_score = roc_auc_score(labels_ner, logits_ner[:,1])
        f1 = f1_score(labels_ner, ner_acc, average='weighted') 
        recall =recall_score(labels_ner, ner_acc)
        mcc = matthews_corrcoef(labels_ner, ner_acc)
        logger.info(f"NER  accuracy: {accuracy['accuracy']} ,  f1:{f1} , mcc:{mcc}, recall_score:{recall} , count_1:{torch.sum(ner_acc == 1).item()} ,max_marginals:{torch.max(probability)}")  #auc:{auc_score },

        logtis_clnsig = alt_out.logits_clnsig.cpu()
        preds_clnsig = F.softmax(logtis_clnsig, dim=-1) 
        clnsig_acc = preds_clnsig.argmax(dim=-1)
        labels_mask = labels_clnsig != -100
        labels_clnsig = labels_clnsig[labels_mask]
        preds_clnsig =  preds_clnsig[labels_mask]
        clnsig_acc = clnsig_acc[labels_mask]

        all_clnsig_preds.append(preds_clnsig.numpy())
        all_clnsig_accs.append(clnsig_acc.numpy())
        all_clnsig_trues.append(labels_clnsig.numpy())

        labels_clnsig = labels_clnsig.reshape(-1)
        preds_clnsig = preds_clnsig.reshape(-1, preds_clnsig.shape[-1])
        clnsig_acc = clnsig_acc.reshape(-1) 

        accuracy_clnsig = metric.compute(predictions=clnsig_acc, references=labels_clnsig)
        auc_clnsig = roc_auc_score(labels_clnsig, preds_clnsig[:,1])
        f1_clnsig = f1_score(labels_clnsig, clnsig_acc, average='weighted') 
        recall_clnsig =recall_score(labels_clnsig, clnsig_acc)
        mcc_clnsig = matthews_corrcoef(labels_clnsig, clnsig_acc)
        logger.info(f"CLNSIG accuracy: {accuracy_clnsig['accuracy']} , auc: {auc_clnsig} , f1:{f1_clnsig} ,mcc:  {mcc_clnsig}, recall_score:{recall_clnsig}")


    
    logger.info(f"length of all_clnsig_trues is : {len(all_clnsig_trues)}")
    #logger.info(f"all_clnsig_trues.shapes is : {np.array(all_clnsig_trues).shape}")
    #logger.info(f"all_trues.shapes is : {np.array(all_trues).shape}")
    logger.info(f"length of all_clnsig_preds is : {len(all_clnsig_preds)}")
    logger.info(f"length of all_clnsig_accs is : {len(all_clnsig_accs)}")
    #total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_clnsig_preds = [None for _ in range(num_process)]
    total_clnsig_accs = [None for _ in range(num_process)]
    total_clnsig_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    #total_pos = [None for _ in range(num_process)]
    total_location = [None for _ in range(num_process)]
    #torch.distributed.gather_object(
    #    all_preds,
    #    total_preds if training_args.local_rank == 0 else None,
    #    dst=0
    #) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_clnsig_preds,
        total_clnsig_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_clnsig_accs,
        total_clnsig_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_clnsig_trues,
        total_clnsig_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    #torch.distributed.gather_object(
    #    all_pos,
    #    total_pos if training_args.local_rank == 0 else None,
    #    dst=0
    #) 
    torch.distributed.gather_object(
        all_location,
        total_location if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        #combined_preds = []
        combined_clnsig_trues = []
        combined_clnsig_accs = []
        combined_clnsig_preds = []
        combined_MC = []
        #combined_pos = []

        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        #combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_clnsig_trues = [pred for sublist in total_clnsig_trues for pred in sublist]
        combined_clnsig_accs = [pred for sublist in total_clnsig_accs for pred in sublist]
        combined_clnsig_preds = [pred for sublist in total_clnsig_preds for pred in sublist]
        #combined_MC = [pred for sublist in total_MC for pred in sublist]
        #combined_pos = [pred for sublist in total_pos for pred in sublist]

        final_true = np.concatenate([sub for sub_com in combined_trues for sub in sub_com])
        #final_pred = np.concatenate([sub for sub_com in combined_preds for sub in sub_com])
        final_acc = np.concatenate([sub for sub_com in combined_accs for sub in sub_com]) 
        final_clnsig_true = np.concatenate([sub_com for sub_com in combined_clnsig_trues])
        final_clnsig_pred = np.concatenate([sub_com for sub_com in combined_clnsig_preds])
        final_clnsig_acc = np.concatenate([sub_com for sub_com in combined_clnsig_accs]) 
        #final_MC = np.concatenate([sub for sub_com in combined_MC for sub in sub_com]) 
        #final_chrom = np.concatenate(combined_chrom)
        #final_pos = np.concatenate(combined_pos)
        #gc.collect()
        logger.info(f"NER totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_acc, references=final_true)['accuracy']}")
        #logger.info(f"整体AUC: {roc_auc_score(final_true, final_pred[:,1])}")
        logger.info(f"整体f1: {f1_score(final_true, final_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_true, final_acc)}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_true, final_acc)}")

        logger.info(f"CLNSIG totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_clnsig_acc, references=final_clnsig_true)['accuracy']}")
        logger.info(f"整体AUC: {roc_auc_score(final_clnsig_true, final_clnsig_pred[:,1])}")
        logger.info(f"整体f1: {f1_score(final_clnsig_true, final_clnsig_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_clnsig_true, final_clnsig_acc)}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_clnsig_true, final_clnsig_acc)}")
        

        with open('finetune_output/crf_combine+weight_901/ner_records_test_902_0.00272769866', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'prediction','MC'])
            for i in range(len(total_trues)):
                for j in range(len(total_trues[i])):
                    for k in range(len(total_trues[i][j])):
                        location = total_location[i][j][k]
                        writer.writerow([total_trues[i][j][k][location], total_accs[i][j][k][location], total_MC[i][j][k]])

        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['non-mutated', 'mutated']) #, normalize=True, values_format='.2f'
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f') 
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Mutation NER Confusion Matrix')
        plt.savefig(f'finetune_output/crf_combine+weight_901/ner_confusion_matrix_test_902_0.00272769866.jpg')
        
        
        with open('finetune_output/crf_combine+weight_901/clnsig_records_test_902_0.00272769866.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['ture', 'prediction', 'probability'])
            for i in range(len(final_clnsig_true)):
                writer.writerow([final_clnsig_true[i], final_clnsig_acc[i], final_clnsig_pred[i]]) #[final_chr[i], final_pos[i], final_ref[i], final_alt[i],final_MC[i]

        
        cm = confusion_matrix(final_clnsig_true, final_clnsig_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['benign', 'pathogenic'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix  For Identifying CLNSIG ')
        #plt.show()
        plt.savefig(f'finetune_output/crf_combine+weight_901/clnsig_confusion_matrix_test_902_0.00272769866.jpg')

        fpr, tpr, _ = roc_curve(final_clnsig_true, final_clnsig_pred[:,1])
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.savefig(f'finetune_output/crf_combine+weight_901/clnsig_auc_test_902_0.00272769866.jpg')

    
from scipy import stats 
def basic_statistical_analysis(tensor, name="张量"):
    """
    基础统计分析
    """
    print(f"=== {name} 基础统计 ===")
    print(f"形状: {tensor.shape}")
    print(f"数据类型: {tensor.dtype}")
    print(f"设备: {tensor.device}")
    
    # 转换为numpy用于分析
    if tensor.device.type == 'cuda':
        data = tensor.cpu().numpy().flatten()
    else:
        data = tensor.numpy().flatten()
    
    print(f"数据量: {len(data):,}")
    print(f"最小值: {data.min():.6f}")
    print(f"最大值: {data.max():.6f}")
    print(f"平均值: {data.mean():.6f}")
    print(f"中位数: {np.median(data):.6f}")
    print(f"标准差: {data.std():.6f}")
    print(f"方差: {data.var():.6f}")
    print(f"偏度: {stats.skew(data):.6f}")
    print(f"峰度: {stats.kurtosis(data):.6f}")
    
    # 分位数
    quantiles = np.quantile(data, [0.01, 0.05, 0.25, 0.5, 0.75, 0.80, 0.85, 0.90, 0.99])
    print("分位数:")
    print(f"  1%: {quantiles[0]:.16f}")
    print(f"  5%: {quantiles[1]:.16f}")
    print(f"  25%: {quantiles[2]:.16f}")
    print(f"  50%: {quantiles[3]:.16f}")
    print(f"  75%: {quantiles[4]:.16f}")
    print(f"  80%: {quantiles[5]:.16f}")
    print(f"  85%: {quantiles[6]:.16f}")
    print(f"  90%: {quantiles[7]:.16f}")
    print(f"  99%: {quantiles[8]:.16f}")
    
    return data


def inference_combine_3C():

    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnomad41_l024_tokened_vusintest_3X_910"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")

    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")

    use_streaming = False
    num_process = 4

    eval_ds = clm_tokenized_ds["eval"]   #.select(range(500000))
    tst_ds = clm_tokenized_ds["test"] 
    eval_ds = eval_ds.filter(lambda example: example["CLNSIG_id"] <= 4  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    tst_ds = tst_ds.filter(lambda example: example["CLNSIG_id"] <= 4  and example["CLNREVSTAT_id"] >= 2, num_proc=40)
    logger.info(f" The test dataset after filtering is: {eval_ds}")
    def reset_labels(example):
        if float(example["CLNSIG_id"]) <= 1:
            example["CLNSIG_class"] = 0  
        elif float(example["CLNSIG_id"]) <= 3:
            example["CLNSIG_class"] = 1
        else:
            example["CLNSIG_class"] = 2
        return example
    eval_ds = eval_ds.map(reset_labels)
    tst_ds = tst_ds.map(reset_labels) 
  
    logger.info(f" The CLNSIG_id of test dataset is: {eval_ds.unique('CLNSIG_class')}") 
    eval_ds = eval_ds.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'pos', 'ref', 'alt'])
    tst_ds = tst_ds.remove_columns(['variant_type', 'variant_id', 'gene_name', 'CLNSIG', 'AF', 'AF_id', 'pos', 'ref', 'alt'])
    
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"
    model_finetune_local_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_combine_3X_3C_1010/genomix-masked_lm-1024/bestmodel_1029_infe" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_combine_3X_3C_928/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_combine_3X_917/genomix-masked_lm-1024/best_model" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/ft_ner_conft_1/human/genomix-masked_lm-1024/cp-20500-backup" #"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/Variant_CLNSIG/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-26000"#"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/Clinvar/multispecies_clnsig/clinvar/genomix-masked_lm-1024-sr2-ks2_CV_FOR_Combine/checkpoint-21000"
    
    lora_rank = 8
    lora_config = LoraConfig(r=lora_rank, target_modules=["in_proj","x_proj","out_proj"], lora_alpha=32, lora_dropout=0.1) #"x_proj",
    
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )

    model = GenomixMLMCombine3(       
        model= genomix_masked_model,
        config=genomix_config,
        lora_config = lora_config,
    )

    print(len(model.state_dict()))
    model.load_pretrained(model_finetune_local_path)
    logger.info(f"Complete the loading of weights from :{model_finetune_local_path}")

    model.config.use_cache = False
    model.to(training_args.device)
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")  
        
    data_collator = DataCollatorForCRF(tokenization.tokenizer)
    
    sampler = DistributedSampler(
        eval_ds,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(eval_ds, batch_size=1200, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    #test_dataloader = DataLoader(tst_ds, batch_size=1200, shuffle=False, collate_fn=data_collator, num_workers=1, sampler=sampler)
    

    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    all_pos = []
    all_location = []
    all_clnsig_preds = []
    all_clnsig_accs = []
    all_clnsig_trues = []
    model.eval()
    '''
    for batch in test_dataloader:
        test_labels_ner = batch['labels_ner']
        input_ids = batch['input_ids'].to(training_args.device)
        with torch.no_grad():
            test_alt_out = model(input_ids=input_ids, return_dict=True)
        test_labels_ner = test_labels_ner.reshape(-1)
        test_logtis_ner = test_alt_out.logits_ner.cpu()
        test_preds_ner = F.softmax(test_logtis_ner, dim=1) 
        test_preds_ner = F.softmax(test_preds_ner, dim=-1) 
        ner_acc = test_preds_ner.argmax(dim=-1)
        test_probs = test_preds_ner[...,-1]
    print(test_probs.shape)
    #print(f"positive predicted probility is:{np.mean(test_probs[:,1])}")
    #print(f"positive predicted count is:{sum(test_probs[:,1] > 0.5)}")
    from sklearn.calibration import CalibratedClassifierCV
    # 假设 base_model 是你的模型
    calibrated_model = CalibratedClassifierCV(model, method='isotonic', cv='prefit')
    calibrated_model.fit(test_probs, test_labels_ner)
    '''
    for batch in dataloader:
        #mask_input_ids= batch['input_ids'] 
        labels_ner = batch['labels_ner']
        labels_clnsig = batch['labels_clnsig']
        input_ids = batch['input_ids'].to(training_args.device)
        with torch.no_grad():
            alt_out = model(input_ids=input_ids, return_dict=True)
        
        logtis_ner = alt_out.logits_ner.cpu()
        preds_ner = F.softmax(logtis_ner, dim=1) * logits_ner.shape[1]
        preds_ner = F.softmax(logtis_ner, dim=-1) 
        ner_acc = preds_ner.argmax(dim=-1)
        
        probs = preds_ner[...,-1]
        #print(f"(probs.reshape(-1) == 1).sum() is :{(probs.reshape(-1) == 1).sum()}")
        #thresholds = torch.quantile(probs, q=0.999, dim=1)
        thresholds = torch.max(probs , dim=1)[0]
        #print(f"when quantile = 0.999 thresholds is :{thresholds}   shape is :{thresholds.shape}")
        #preds_ner[..., 1] = preds_ner[..., 1] - 0.5 + thresholds.unsqueeze(1)
        #ner_acc = (probs >= thresholds.unsqueeze(1)).to(torch.long)
        print((ner_acc == 1).sum())
        
        pre_positions = find_one_positions(ner_acc)  
        lable_positions = find_one_positions(labels_ner)  
        distances =[]
        for a_p, b_p in zip(pre_positions, lable_positions):
            if a_p is not None and b_p is not None:
                if isinstance(a_p, tuple):
                    a_p = a_p[0]
                    distance = a_p - b_p
                    distances.append(distance)
                else:
                    distance = a_p - b_p
                    distances.append(distance)
        #print(distances)
        
        #distances = ([1]*1024)

        all_preds.append(preds_ner.numpy())
        all_acc.append(ner_acc.numpy())
        all_trues.append(labels_ner.numpy())
        all_MC.append(batch['MC'])
        all_pos.append(np.array(distances))
        all_location.append(batch['location'])

        labels_ner = labels_ner.reshape(-1)
        preds_ner = preds_ner.reshape(-1, preds_ner.shape[-1])      
        ner_acc = ner_acc.reshape(-1) 
        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")

        accuracy = metric.compute(predictions=ner_acc, references=labels_ner)
        auc_score = roc_auc_score(labels_ner, preds_ner[:,1])
        f1 = f1_score(labels_ner, ner_acc, average='weighted') 
        recall =recall_score(labels_ner, ner_acc)
        mcc = matthews_corrcoef(labels_ner, ner_acc)
        logger.info(f"NER  accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")

        logtis_clnsig = alt_out.logits_clnsig.cpu()
        preds_clnsig = F.softmax(logtis_clnsig, dim=-1) 
        clnsig_acc = preds_clnsig.argmax(dim=-1)
        labels_mask = labels_clnsig != -100
        labels_clnsig = labels_clnsig[labels_mask]
        preds_clnsig =  preds_clnsig[labels_mask]
        clnsig_acc = clnsig_acc[labels_mask]

        all_clnsig_preds.append(preds_clnsig.numpy())
        all_clnsig_accs.append(clnsig_acc.numpy())
        all_clnsig_trues.append(labels_clnsig.numpy())

        labels_clnsig = labels_clnsig.reshape(-1)
        preds_clnsig = preds_clnsig.reshape(-1, preds_clnsig.shape[-1])
        clnsig_acc = clnsig_acc.reshape(-1) 

        accuracy_clnsig = metric.compute(predictions=clnsig_acc, references=labels_clnsig)
        #auc_clnsig = roc_auc_score(labels_clnsig, preds_clnsig[:,1])
        auc_clnsig = roc_auc_score(labels_clnsig, preds_clnsig, multi_class='ovr')
        f1_clnsig = f1_score(labels_clnsig, clnsig_acc, average='weighted') 
        recall_clnsig =recall_score(labels_clnsig, clnsig_acc, average='weighted')
        mcc_clnsig = matthews_corrcoef(labels_clnsig, clnsig_acc)
        logger.info(f"CLNSIG accuracy: {accuracy_clnsig['accuracy']} , auc: {auc_clnsig} , f1:{f1_clnsig} ,mcc:  {mcc_clnsig}, recall_score:{recall_clnsig}")



    logger.info(f"length of all_clnsig_trues is : {len(all_clnsig_trues)}")
    #logger.info(f"all_clnsig_trues.shapes is : {np.array(all_clnsig_trues).shape}")
    #logger.info(f"all_trues.shapes is : {np.array(all_trues).shape}")
    logger.info(f"length of all_clnsig_preds is : {len(all_clnsig_preds)}")
    logger.info(f"length of all_clnsig_accs is : {len(all_clnsig_accs)}")
    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_clnsig_preds = [None for _ in range(num_process)]
    total_clnsig_accs = [None for _ in range(num_process)]
    total_clnsig_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    total_pos = [None for _ in range(num_process)]
    total_location = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_clnsig_preds,
        total_clnsig_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_clnsig_accs,
        total_clnsig_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_clnsig_trues,
        total_clnsig_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_pos,
        total_pos if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_location,
        total_location if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_clnsig_trues = []
        combined_clnsig_accs = []
        combined_clnsig_preds = []
        combined_MC = []
        combined_pos = []

        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_clnsig_trues = [pred for sublist in total_clnsig_trues for pred in sublist]
        combined_clnsig_accs = [pred for sublist in total_clnsig_accs for pred in sublist]
        combined_clnsig_preds = [pred for sublist in total_clnsig_preds for pred in sublist]
        combined_MC = [pred for sublist in total_MC for pred in sublist]
        combined_pos = [pred for sublist in total_pos for pred in sublist]

        final_true = np.concatenate([sub for sub_com in combined_trues for sub in sub_com])
        final_pred = np.concatenate([sub for sub_com in combined_preds for sub in sub_com])
        final_acc = np.concatenate([sub for sub_com in combined_accs for sub in sub_com]) 
        final_clnsig_true = np.concatenate([sub_com for sub_com in combined_clnsig_trues])
        final_clnsig_pred = np.concatenate([sub_com for sub_com in combined_clnsig_preds])
        final_clnsig_acc = np.concatenate([sub_com for sub_com in combined_clnsig_accs]) 
        #final_MC = np.concatenate([sub for sub_com in combined_MC for sub in sub_com]) 
        final_MC = np.concatenate(combined_MC)
        #final_chrom = np.concatenate(combined_chrom)
        final_pos = np.concatenate(combined_pos)
        #gc.collect()
        '''
        calibrated_probs = calibrated_model.predict_proba(final_pred)
        final_acc = calibrated_probs.argmax(dim=-1)
        calibrated_probs= calibrated_probs[:, 1]
        print(f"After probability correction positive predicted probility is:{np.mean(calibrated_probs)}")
        print(f"After probability correction positive predicted count is:{sum(calibrated_probs > 0.5)}")
        '''
        logger.info(f"NER totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_acc, references=final_true)['accuracy']}")
        logger.info(f"整体AUC: {roc_auc_score(final_true, final_pred[:,1])}")
        #logger.info(f"整体AUC: {roc_auc_score(final_true, calibrated_probs)}")
        logger.info(f"整体f1: {f1_score(final_true, final_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_true, final_acc)}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_true, final_acc)}")

        logger.info(f"CLNSIG totale metrics is below:")
        
        logger.info(f"整体准确率:{metric.compute(predictions=final_clnsig_acc, references=final_clnsig_true)['accuracy']}")
        logger.info(f"整体AUC: {roc_auc_score(final_clnsig_true, final_clnsig_pred, multi_class='ovr')}")
        logger.info(f"整体f1: {f1_score(final_clnsig_true, final_clnsig_acc, average='weighted')}")
        logger.info(f"整体recall: {recall_score(final_clnsig_true, final_clnsig_acc, average='weighted')}")
        logger.info(f"整体mcc: {matthews_corrcoef(final_clnsig_true, final_clnsig_acc)}")
        
        
        '''
        with open('finetune_output/ft_combine_3X_3C_1010/ner_records_variation_no_thresholds_1027.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction','MC','distance'])
            for i in range(len(total_trues)):
                for j in range(len(total_trues[i])):
                    for k in range(len(total_trues[i][j])):
                        location = total_location[i][j][k]
                        writer.writerow([total_trues[i][j][k][location], total_preds[i][j][k][location], total_accs[i][j][k][location], total_MC[i][j][k], final_pos[i]])
        '''
        with open('finetune_output/ft_combine_3X_3C_1010/ner_records_all_Nocomparison_1029.csv', 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['labels', 'probability', 'prediction','MC','distance'])
            for i in range(len(final_true)):
                writer.writerow([final_true[i], final_pred[i], final_acc[i]])



        

        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['non-mutated', 'mutated']) #, normalize=True, values_format='.2f'
        fig, ax = plt.subplots(figsize=(8, 8))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f') 
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Mutation NER Confusion Matrix')
        plt.savefig(f'finetune_output/ft_combine_3X_3C_1010/ner_confusion_matrix_Nocomparison_1029.jpg')
        
        fpr, tpr, thresholds = roc_curve(final_true, final_pred[:,1])   #final_pred[:,1]
        print(f"ner thresholds when conput auc is: {thresholds}")
        print(f"mean ner thresholds when conput auc is: {np.mean(thresholds)}")
        roc_auc = auc(fpr, tpr)
        # 绘制AUC曲线
        plt.figure(figsize=(8, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  # 随机猜测线
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        #plt.xlabel('False Positive Rate', fontsize=12)
        #plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Mutation Named Entity Recognition (ROC)', fontsize=14)
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.savefig(f'finetune_output/ft_combine_3X_3C_1010/ner_inter_auc_Nocomparison_1029.jpg')
        # 绘制PR曲线
        precision, recall, thresholds = precision_recall_curve(final_true, final_pred[:,1])  
        print(f"ner thresholds when comput precision_recall is: {thresholds}")
        print(f"mean ner thresholds when comput precision_recall is: {np.mean(thresholds)}")
        average_precision = average_precision_score(final_true, final_pred[:,1])
        prec_envelope = np.maximum.accumulate(precision[::-1])[::-1]
        plt.figure(figsize=(8, 8))
        plt.plot(recall, prec_envelope, color='blue', lw=2, 
                label=f'PR curve (AP = {average_precision:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Mutation Named Entity Recognition Precision-Recall Curve')
        plt.legend(loc='lower left')
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.savefig(f'finetune_output/ft_combine_3X_3C_1010/ner_inter_Nocomparison_1029.jpg')
        
        with open('finetune_output/ft_combine_3X_3C_1010/clnsig_records_vali_1029.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['ture', 'prediction', 'probability'])
            for i in range(len(final_clnsig_true)):
                writer.writerow([final_clnsig_true[i], final_clnsig_acc[i], final_clnsig_pred[i]]) #[final_chr[i], final_pos[i], final_ref[i], final_alt[i],final_MC[i]

        
        cm = confusion_matrix(final_clnsig_true, final_clnsig_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['benign', 'pathogenic', 'uncertain'])
        #disp.plot(cmap=plt.cm.Blues)
        #disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['benign', 'pathogenic'])
        fig, ax = plt.subplots(figsize=(8, 8))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix  For Identifying CLNSIG ')
        #plt.show()
        plt.savefig(f'finetune_output/ft_combine_3X_3C_1010/clnsig_confusion_matrix_vali_1029.jpg')
        '''
        fpr, tpr, _ = roc_curve(final_clnsig_true, final_clnsig_pred[:,1])
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        plt.savefig(f'finetune_output/ft_combine_3X_3C_1010/clnsig_auc_vali_1024.jpg')
        '''
        final_true_onehot = np.eye(3)[final_clnsig_true.reshape(-1)]
        n_classes = final_clnsig_pred.shape[1]
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(final_true_onehot[:, i], final_clnsig_pred[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])

        mean_tpr /= n_classes
        fpr["macro"] = all_fpr
        tpr["macro"] = mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

        plt.figure()
        plt.figure()
        colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color,
                    label='ROC curve of class {0} (area = {1:0.2f})'
                    ''.format(i, roc_auc[i]))
        
        plt.plot(fpr["macro"], tpr["macro"],
            label='macro-average ROC curve (area = {0:0.2f})'
                ''.format(roc_auc["macro"]),
            color='navy', linestyle=':', linewidth=4)
        
        #plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'finetune_output/ft_combine_3X_3C_1010/clnsig_auc_vali_1029.jpg')

        
if __name__ == "__main__":
    #inference_CLNSIG()
    #inference_CLNSIGTwo()
    #inference_AF()
    #plaint_plt()
    #inference_AFClass()
    #inference_AF_Mutil_Class()
    #inference_ner()
    #genemodel_peft_to_genomix()
    #inference_effect_size()
    #inference_eqtl_cause()
    #inference_combine()
    #inference_crf()
    inference_combine_3C()