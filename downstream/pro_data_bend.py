from datasets import load_dataset, DatasetDict
import numpy as np
from datasets import load_from_disk,concatenate_datasets,Dataset,Features,Value,Sequence
import logging
import sys
from multiprocessing import Pool
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from Bio import SeqIO
sys.path.append('..')

from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization

logger = logging.getLogger(__name__)
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
# 指定数据集目录
logger.setLevel(20)

tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = 1024,
        add_bos_token = False,
        add_eos_token = False,
    ))
        

tokenizer = tokenization.tokenizer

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
    
def extract_sequence(seq_record, start, end, strand="+"):
    """
    从 SeqRecord 对象中提取指定区域的序列。
    :param seq_record: SeqRecord 对象（来自 SeqIO）
    :param start: 起始位置（1-based）
    :param end: 结束位置（1-based）
    :param strand: 链方向（"+" 或 "-"）
    :return: 序列（字符串）
    """
    sequence = seq_record.seq[start-1:end]  # Python 使用 0-based 坐标
    if strand == "-":
        sequence = sequence.reverse_complement()  # 负链需要反向互补
    return sequence

def clean_sequence(seq: str) -> str:
    """
    Process a chunk of DNA to have all letters in upper and restricted to
    A, T, C, G and N.

    Parameters
    ----------
    seq : str
        input DNA sequence. 

    Returns
    -------
    str
        output DNA sequence after being filtered and cleaned.
    """

    seq = seq.upper()
    seq = map(filter_func, seq)
    seq = ''.join(list(seq))
    return seq

def generate_ds_from_gpn():
    print(12345)
    disease_bed = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/mamballm-data/bend/variant_effects_disease.bed'
    express_bed = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/mamballm-data/bend/variant_effects_expression.bed'

    disease_dir = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/mamballm-data/bend/variant_effects_disease_predone.csv'
    expres_dir = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/mamballm-data/bend/variant_effects_expression_predone.csv'
    train_list = []
    val_list = []
    test_list = []
    disease_bed = pd.read_csv(disease_bed, sep='\t', header=1, names=["chrom", "start", "end", "ref", "alt", "split",'label','full_label','Consequence'])
    #print(disease_bed)
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
            
    

        

    '''
    logger.info(f"Start generating dataset for: \n{expres_dir}")
    
    # 加载数据集
    hf_ds = load_dataset("csv", 
        delimiter=",",
        name="variant_express_dataset",  
        trust_remote_code=True, 
        data_files={
            "train": expres_dir,
        },
        num_proc=5,
    )
    logger.info(f"Generated HF datasets: \n{hf_ds}")
    print(hf_ds['train'][0]['alt_seq'])
    for split_name in ["train"]:
        hf_ds[split_name] = hf_ds[split_name].remove_columns([col for col in hf_ds[split_name].column_names if col not in ['ref_seq','alt_seq', 'chromosome', 'start', 'end', 'alt', 'ref', 'label', 'alt_pos']])

    logger.info(f"Generated datasets after remove: \n{hf_ds}")

  
        
        # 创建一个新的DatasetDict
    fold_data = DatasetDict({
        'train': hf_ds['train']
        #'val': val_subset,
        #'test': test_subset
    })
    logger.info(fold_data)
    #print(fold_data['train'][0])
    '''
    def generate_subds():
        for i, row in disease_bed.iterrows():
            print(row)
            chrom = row["chrom"]
            lenght = row["end"]-row["start"]+1
            start = row["start"] - (1024-lenght)//2
            end =  start + 1023
            ref = row["ref"]
            alt = row["alt"]
            label = row["label"]
            ref = row["ref"]
            full_label = row["full_label"]
            strand = "+"         
            if chrom == 'chrMT':
                chrom = 'chrM'
            dna_ref_seq = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand=strand)
            #dna_seq_neg = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand='-')
            
            clean_ref_seq = clean_sequence(dna_ref_seq) 
            

            if clean_ref_seq[512] != ref:
                logger.info(f"{i} sample clean_ref_seq[512] != ref")
                break 
            clean_alt_seq = clean_ref_seq
            clean_alt_seq = clean_alt_seq[:(1024-lenght)//2+1] + clean_sequence(alt) + clean_alt_seq[(1024-lenght)//2 + 2:]
            #print(clean_ref_seq[510:514])
            #print(clean_alt_seq[510:514])
            if len(clean_alt_seq) != 1024:
                logger.info(f"{i} sample len(clean_alt_seq) != 1024")
                break 
            if clean_alt_seq[512] != alt:
                logger.info(f"{i} sample clean_alt_seq[512] != alt")
                break
            token_ref_seq = tokenizer(clean_ref_seq)['input_ids']
            token_alt_seq = tokenizer(clean_alt_seq)['input_ids']
            yield {"input_refseq": token_ref_seq, "input_ids": token_alt_seq , "chrom":chrom, "alt":alt,"ref":ref,"CLNSIG_id":label,"pos":row["start"],"location":(1024-lenght)//2+1}
    features = Features({
    "input_ids":  Sequence(Value("int32")),    
    "input_refseq":  Sequence(Value("int32")),
    "chrom": Value("string"),
    "pos": Value("int64"),
    "alt": Value("string"),
    "ref": Value("string"),
    "CLNSIG_id": Value("int32"),
    "location": Value("int64")
    })
        
    train_ds = Dataset.from_generator(generate_subds) 
    
    new_fold_data = DatasetDict({
        'train': train_ds
        #'val': val_ds,
        #'test': test_ds
    })       
    logger.info(new_fold_data)
        # 保存到磁盘
    new_fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_disease_dataset_612')
    #fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_express_dataset')

if __name__ == "__main__":
    #generate_ds_from_flod()
    #generate_1024xds_from_8X1024()
    #filter_dataset()
    #stat_data
    #data_distribution()
    generate_ds_from_gpn()