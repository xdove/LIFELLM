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
from vcfpy import Reader, Writer
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
import gzip
import shutil
logger = logging.getLogger(__name__)
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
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

def generate_ds_for_GTEx():
    print("start!!!")
    #reader2 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_pos.vcf')
    #reader1 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_neg.vcf')

    length_fragment=1*1024
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
    
    logger.info(f"start Traverse the clinvar variation data by every variation!!!")
    
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))
    
    
    def generate_datas_train(): 
        file_path = ['/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_pos.vcf','/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_neg.vcf']
        for file in file_path:
            if file == file_path[0]:
                lable = 1
            else:
                lable =0
            with gzip.open(file, 'rb') as f_in:
                next(f_in)
                for line in f_in:
                    text_data = line.decode('utf-8')
                    fields = text_data.strip().split('\t')
                    num_chrom = fields[0]
                    ref_seq = fasta_sequences[num_chrom].seq
                    pos = int(fields[1])
                    ref = fields[3]    # 参考等位基因
                    alt = fields[4]
                    select_list = range(1,1024)
                    train_list = random.sample(select_list, 5)
                    for sub_location in train_list:
                        input_eqtl = []
                        get_seq = ""
                        get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"
                        get_seq = clean_sequence(get_seq)
                        seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

                        input_eqtl[0: sub_location] = [-100] * sub_location
                        input_eqtl[sub_location: sub_location + len(alt)] = [lable] * len(alt)
                        input_eqtl[sub_location + len(alt): length_fragment] = [-100] * (length_fragment-sub_location-len(alt))

                        if len(get_seq) ==1024 and len(input_eqtl) == 1024 and get_seq[sub_location] == alt:                                                     
                            yield {"input_ids": seq_tokenized,  "input_eqtl": input_eqtl, "variant_type":'SNV',"chr":num_chrom,"pos":pos,"ref":ref,"alt":alt,"location":sub_location}
                        else:
                            logger.info(f'catch one qc Abnormal data is : {seq_tokenized}')
                            logger.info(f'len(get_seq) is : {len(seq_tokenized)}')
                            logger.info(f'len(ner) == 1024 is : {len(input_eqtl)}')
                            logger.info(f'get_seq[sub_location] == alt.value is : {get_seq[sub_location]} and {alt}')
                            logger.info(f'ner[sub_location] is : {input_eqtl[sub_location]}') 
    
    hf_train_ds = Dataset.from_generator(generate_datas_train)                 
    logger.info(f"Generated HF train datasets: \n{hf_train_ds}")

    hf_train_ds = hf_train_ds.shuffle()
    num_test = int(len(hf_train_ds)*0.9)
    res_ds = DatasetDict()
    res_ds['train'] = hf_train_ds.select(range(0,num_test))   #train_test_split()
    res_ds['vali'] = hf_train_ds.select(range(num_test,len(hf_train_ds)))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/GTEx/GTEx_Blood"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

def generate_ds_GTEx_effectsize():
    print("start!!!")
    #reader2 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_pos.vcf')
    #reader1 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_neg.vcf')

    length_fragment=1*1024
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
    
    logger.info(f"start Traverse the clinvar variation data by every variation!!!")
    
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))
    
    
    def generate_datas_train(): 
        file_path = ['/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/GTEx/GTEx_Analysis_v10_eQTL_updated/Cells_Cultured_fibroblasts.v10.eGenes.txt']
        for file in file_path:
            with open(file, 'rb') as f_in:
                next(f_in)
                for line in f_in:
                    fields = line.decode().strip().split('\t')
                    num_chrom = fields[14]
                    ref_seq = fasta_sequences[num_chrom].seq
                    pos = int(fields[15])
                    ref = fields[16]    # 参考等位基因
                    alt = fields[17]
                    lable = float(fields[24])
                    select_list = range(1,1024)
                    train_list = random.sample(select_list, 5)
                    if len(ref)==1 and len(alt)==1:
                        for sub_location in train_list:
                            input_eqtl = []
                            get_seq = ""
                            get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"
                            get_seq = clean_sequence(get_seq)
                            seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

                            input_eqtl[0: sub_location] = [-100] * sub_location
                            input_eqtl[sub_location: sub_location + len(alt)] = [lable] * len(alt)
                            input_eqtl[sub_location + len(alt): length_fragment] = [-100] * (length_fragment-sub_location-len(alt))

                            if len(get_seq) ==1024 and len(input_eqtl) == 1024 and get_seq[sub_location] == alt: 
                                #print({"input_ids": seq_tokenized,  "input_slope": input_eqtl, "variant_type":'SNV',"chr":num_chrom,"pos":pos,"ref":ref,"alt":alt,"location":sub_location})
                                yield {"input_ids": seq_tokenized,  "input_slope": input_eqtl, "variant_type":'SNV',"chr":num_chrom,"pos":pos,"ref":ref,"alt":alt,"location":sub_location}
                            else:
                                logger.info(f'catch one qc Abnormal data is : {seq_tokenized}')
                                logger.info(f'len(get_seq) is : {len(seq_tokenized)}')
                                logger.info(f'len(ner) == 1024 is : {len(input_eqtl)}')
                                logger.info(f'get_seq[sub_location] == alt.value is : {get_seq[sub_location]} and {alt}')
                                logger.info(f'ner[sub_location] is : {input_eqtl[sub_location]}') 
    
    hf_train_ds = Dataset.from_generator(generate_datas_train)                 
    logger.info(f"Generated HF train datasets: \n{hf_train_ds}")

    hf_train_ds = hf_train_ds.shuffle()
    num_test = int(len(hf_train_ds)*0.9)
    res_ds = DatasetDict()
    res_ds['train'] = hf_train_ds.select(range(0,num_test))   #train_test_split()
    res_ds['vali'] = hf_train_ds.select(range(num_test,len(hf_train_ds)))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Effect_size/GTEx_Cells_Cultured"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

def generate_ds_GTEx_interaction():
    print("start!!!")
    #reader2 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_pos.vcf')
    #reader1 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/borzoi/qtl_eqtl_Whole_Blood_neg.vcf')

    length_fragment=1*1024
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
    
    logger.info(f"start Traverse the clinvar variation data by every variation!!!")
    
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))
    
    
    def generate_datas_train(): 
        file_path = ['/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/GTEx/GTEx_Analysis_v10_eQTL_updated/Cells_Cultured_fibroblasts.v10.eGenes.txt']
        for file in file_path:
            with open(file, 'rb') as f_in:
                next(f_in)
                for line in f_in:
                    fields = line.decode().strip().split('\t')
                    num_chrom = fields[14]
                    ref_seq = fasta_sequences[num_chrom].seq
                    pos = int(fields[15])
                    ref = fields[16]    # 参考等位基因
                    alt = fields[17]
                    lable = float(fields[24])
                    select_list = range(1,1024)
                    train_list = random.sample(select_list, 5)
                    if len(ref)==1 and len(alt)==1:
                        for sub_location in train_list:
                            input_eqtl = []
                            get_seq = ""
                            get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"
                            get_seq = clean_sequence(get_seq)
                            seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

                            input_eqtl[0: sub_location] = [-100] * sub_location
                            input_eqtl[sub_location: sub_location + len(alt)] = [lable] * len(alt)
                            input_eqtl[sub_location + len(alt): length_fragment] = [-100] * (length_fragment-sub_location-len(alt))

                            if len(get_seq) ==1024 and len(input_eqtl) == 1024 and get_seq[sub_location] == alt: 
                                #print({"input_ids": seq_tokenized,  "input_slope": input_eqtl, "variant_type":'SNV',"chr":num_chrom,"pos":pos,"ref":ref,"alt":alt,"location":sub_location})
                                yield {"input_ids": seq_tokenized,  "input_slope": input_eqtl, "variant_type":'SNV',"chr":num_chrom,"pos":pos,"ref":ref,"alt":alt,"location":sub_location}
                            else:
                                logger.info(f'catch one qc Abnormal data is : {seq_tokenized}')
                                logger.info(f'len(get_seq) is : {len(seq_tokenized)}')
                                logger.info(f'len(ner) == 1024 is : {len(input_eqtl)}')
                                logger.info(f'get_seq[sub_location] == alt.value is : {get_seq[sub_location]} and {alt}')
                                logger.info(f'ner[sub_location] is : {input_eqtl[sub_location]}') 
    
    hf_train_ds = Dataset.from_generator(generate_datas_train)                 
    logger.info(f"Generated HF train datasets: \n{hf_train_ds}")

    hf_train_ds = hf_train_ds.shuffle()
    num_test = int(len(hf_train_ds)*0.9)
    res_ds = DatasetDict()
    res_ds['train'] = hf_train_ds.select(range(0,num_test))   #train_test_split()
    res_ds['vali'] = hf_train_ds.select(range(num_test,len(hf_train_ds)))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Effect_size/GTEx_Cells_Cultured"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

if __name__ == "__main__":
    print(123)
    #generate_ds_for_GTEx()
    generate_ds_GTEx_effectsize()