from vcfpy import Reader, Writer
import pysam
from Bio import SeqIO
import gffutils
import sys
import os
sys.path.append('..')
import csv
import logging
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
import random
from datasets import load_dataset, DatasetDict, IterableDatasetDict, Dataset,Features, Value, load_from_disk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
logger.setLevel(20)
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

from itertools import islice

def split_sequence(sequence, chunk_size):
    """将序列分成指定长度的片段"""
    return [sequence[i:i + chunk_size] for i in range(0, len(sequence), chunk_size)]
chroms = ['chr1','chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10','chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20','chr21','chr22','chrX','chrY','chrM']
VARIAT_DICT = {'0':0,'B_SNV':1,'I_SNV':2,'B_DEL':3,'I_DEL':4,'B_INDEL':5,'I_INDEL':6,'B_INS':7,'I_INS':8,'B_MNV':9,'I_MNV':10}
#CLNSIG = {'Uncertain_significance':2, 'Likely_benign':0, 'Benign':0, 'Conflicting_classifications_of_pathogenicity':2, 'Benign/Likely_benign':0, 'Pathogenic':1, 'Likely_pathogenic':1, 'Pathogenic/Likely_pathogenic':1, 'not_provided':2, 'risk_factor':1, 'Affects':2, 'no_classification_for_the_single_variant':2, 'association':2, 'Benign|other':0, 'Pathogenic|risk_factor':1, 'Benign/Likely_benign|other':0, 'drug_response':2, 'Conflicting_classifications_of_pathogenicity|association':2, 'Benign|association':0, 'Uncertain_risk_allele':2, 'Conflicting_classifications_of_pathogenicity|other':2, 'other':2, 'Uncertain_significance|risk_factor':1, 'Likely_pathogenic|risk_factor':1, 'Likely_benign|association':2, 'no_classifications_from_unflagged_records':2, 'Likely_risk_allele':1, 'Pathogenic/Likely_pathogenic/Pathogenic':1, 'Pathogenic/Likely_pathogenic|other':1, 'Benign|drug_response':0, 'protective':2, 'Pathogenic/Likely_pathogenic|risk_factor':1, 'Conflicting_classifications_of_pathogenicity|risk_factor':1, 'Uncertain_significance/Uncertain_risk_allele':2, 'Pathogenic|association|protective':1, 'protective|risk_factor':1, 'Benign|protective':2, 'Benign|risk_factor':2, 'Benign/Likely_benign|other|risk_factor':2, 'Benign/Likely_benign|association':0, 'Benign|Affects|association|other':2, 'Pathogenic|protective':1, 'Conflicting_classifications_of_pathogenicity|drug_response|other':2, 'Conflicting_classifications_of_pathogenicity|drug_response':2, 'Pathogenic|other':1, 'Likely_pathogenic|other':1, 'Conflicting_classifications_of_pathogenicity|protective':2, 'Likely_pathogenic/Likely_risk_allele':1, 'association_not_found':2, 'Likely_benign|Affects|association':2, 'Uncertain_significance|association':2, 'Pathogenic/Likely_pathogenic/Likely_risk_allele':1, 'Uncertain_significance|other':2, 'Likely_benign|other':0, 'Conflicting_classifications_of_pathogenicity|association|risk_factor':1, 'Pathogenic|association':1, 'Benign/Likely_benign|risk_factor':2, 'Likely_benign|drug_response':2, 'Pathogenic/Pathogenic':1, 'Pathogenic/Likely_risk_allele|risk_factor':1, 'drug_response|risk_factor':1, 'Uncertain_significance|drug_response':2, 'other|risk_factor':1, 'Likely_pathogenic|drug_response':1, 'Pathogenic|drug_response':1, 'Likely_pathogenic|Affects':1, 'Uncertain_significance|Affects':2, 'association|drug_response|risk_factor':1, 'Pathogenic|Affects':1, 'Affects|risk_factor':1, 'confers_sensitivity':1, 'Likely_pathogenic|association':1, 'Benign|Affects':2, 'Likely_benign|protective':2, 'Uncertain_risk_allele|risk_factor':1, 'Pathogenic/Likely_risk_allele':1, 'Likely_benign|drug_response|other':0, 'Benign/Likely_benign|drug_response':0, 'Benign/Likely_benign|drug_response|other':0, 'drug_response|other':2, 'Pathogenic|confers_sensitivity':1, 'Conflicting_classifications_of_pathogenicity|Affects':0, 'Likely_benign|risk_factor':2, 'association|risk_factor':1, 'Pathogenic/Likely_pathogenic|association':1, 'Benign|confers_sensitivity':2, 'Conflicting_classifications_of_pathogenicity|other|risk_factor':1, 'confers_sensitivity|other':1,'':2,'Likely_pathogenic|protective':1}
CLNSIG = {
    'Uncertain_significance': 4, 
    'Likely_benign': 1, 
    'Benign': 0, 
    'Conflicting_classifications_of_pathogenicity': 5, 
    'Benign/Likely_benign': 0, 
    'Pathogenic': 2, 
    'Likely_pathogenic': 3, 
    'Pathogenic/Likely_pathogenic': 2, 
    'not_provided': 11, 
    'risk_factor': 6, 
    'Affects': 8, 
    'no_classification_for_the_single_variant': 11, 
    'association': 7, 
    'Benign|other': 0, 
    'Pathogenic|risk_factor': 2, 
    'Benign/Likely_benign|other': 0, 
    'drug_response': 10, 
    'Conflicting_classifications_of_pathogenicity|association': 5, 
    'Benign|association': 0, 
    'Uncertain_risk_allele': 6, 
    'Conflicting_classifications_of_pathogenicity|other': 5, 
    'other': 11, 
    'Uncertain_significance|risk_factor': 4, 
    'Likely_pathogenic|risk_factor': 3, 
    'Likely_benign|association': 1, 
    'no_classifications_from_unflagged_records': 11, 
    'Likely_risk_allele': 6, 
    'Pathogenic/Likely_pathogenic/Pathogenic': 2, 
    'Pathogenic/Likely_pathogenic|other': 2, 
    'Benign|drug_response': 0, 
    'protective': 9, 
    'Pathogenic/Likely_pathogenic|risk_factor': 2, 
    'Conflicting_classifications_of_pathogenicity|risk_factor': 5, 
    'Uncertain_significance/Uncertain_risk_allele': 4, 
    'Pathogenic|association|protective': 2, 
    'protective|risk_factor': 9, 
    'Benign|protective': 0, 
    'Benign|risk_factor': 0, 
    'Benign/Likely_benign|other|risk_factor': 0, 
    'Benign/Likely_benign|association': 0, 
    'Benign|Affects|association|other': 0, 
    'Pathogenic|protective': 2, 
    'Conflicting_classifications_of_pathogenicity|drug_response|other': 5, 
    'Conflicting_classifications_of_pathogenicity|drug_response': 5, 
    'Pathogenic|other': 2, 
    'Likely_pathogenic|other': 3, 
    'Conflicting_classifications_of_pathogenicity|protective': 5, 
    'Likely_pathogenic/Likely_risk_allele': 3, 
    'association_not_found': 11, 
    'Likely_benign|Affects|association': 1, 
    'Uncertain_significance|association': 4, 
    'Pathogenic/Likely_pathogenic/Likely_risk_allele': 2, 
    'Uncertain_significance|other': 4, 
    'Likely_benign|other': 1, 
    'Conflicting_classifications_of_pathogenicity|association|risk_factor': 5, 
    'Pathogenic|association': 2, 
    'Benign/Likely_benign|risk_factor': 0, 
    'Likely_benign|drug_response': 1, 
    'Pathogenic/Pathogenic': 2, 
    'Pathogenic/Likely_risk_allele|risk_factor': 2, 
    'drug_response|risk_factor': 10, 
    'Uncertain_significance|drug_response': 4, 
    'other|risk_factor': 6, 
    'Likely_pathogenic|drug_response': 3, 
    'Pathogenic|drug_response': 2, 
    'Likely_pathogenic|Affects': 3, 
    'Uncertain_significance|Affects': 4, 
    'association|drug_response|risk_factor': 7, 
    'Pathogenic|Affects': 2, 
    'Affects|risk_factor': 8, 
    'confers_sensitivity': 3, 
    'Likely_pathogenic|association': 3, 
    'Benign|Affects': 0, 
    'Likely_benign|protective': 1, 
    'Uncertain_risk_allele|risk_factor': 6, 
    'Pathogenic/Likely_risk_allele': 2, 
    'Likely_benign|drug_response|other': 1, 
    'Benign/Likely_benign|drug_response': 0, 
    'Benign/Likely_benign|drug_response|other': 0, 
    'drug_response|other': 10, 
    'Pathogenic|confers_sensitivity': 2, 
    'Conflicting_classifications_of_pathogenicity|Affects': 5, 
    'Likely_benign|risk_factor': 1, 
    'association|risk_factor': 7, 
    'Pathogenic/Likely_pathogenic|association': 2, 
    'Benign|confers_sensitivity': 0, 
    'Conflicting_classifications_of_pathogenicity|other|risk_factor': 5, 
    'confers_sensitivity|other': 3, 
    '': 11, 
    'Likely_pathogenic|protective': 3
}
ReviewS = {'practice_guideline':4,'reviewed_by_expert_panel':3,'criteria_provided_multiple_submitters_no_conflicts':2,'criteria_provided_single_submitter':1,'criteria_provided_conflicting_classifications':1,'no_classification_provided':0,'no_classification_for_the_single_variant':0,'no_classifications_from_unflagged_records':0,'no_assertion_criteria_provided':0}
def main():
    # 读取VCF文件

    
    #fetch_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz','r',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz.tbi')
    

    length_fragment=8*1024
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )

    #print("start load gff file to db!")
    #gff3_file = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/hg38/Homo_sapiens.GRCh38.113.chr.gff3'
    #db = gffutils.create_db(gff3_file, dbfn='hg38.db', force=True, keep_order=True, merge_strategy='merge', sort_attribute_values=True)
    #db = gffutils.FeatureDB("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/hg38.db")
    #print("end load gff file to db!!!")

    
    logger.info(f"start Traverse the clinvar variation data by every variation!!!")
    #chroms = ['chr1']
    
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))

    #clinvar_seq_plain_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar_ds_8x1024_byevery_328.csv"
    #with open(clinvar_seq_plain_file,'a+') as out_fh:
    #    writer = csv.writer(out_fh)
    #    writer.writerow(['seq','label', 'type','genename', 'CLNSIG','AF','chr','pos','ref','alt'])
    def generate_data(): 
        num = 0   
        for chr in chroms:
            total_lenth = len(fasta_sequences[chr])
            ref_seq = fasta_sequences[chr].seq
            logger.info(f"begin process {chr} ,length of the total sequence is {total_lenth}")
            num_chrom = chr[3:]
            if num_chrom == 'M':
                num_chrom = 'MT'
            reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_multianno.vcf')
            for record in reader: 
                if record.CHROM==num_chrom and record.ALT != []:
                    print(record)
                    if 'CLNSIG' in record.INFO.keys():
                        if isinstance(record.INFO['CLNSIG'],list):
                            CLNSIG_con = record.INFO['CLNSIG'][i]
                            CLNSIG_id = CLNSIG['CLNSIG_con']
                        else:
                            CLNSIG_con = record.INFO['CLNSIG']
                            CLNSIG_id = CLNSIG['CLNSIG_con']
                    else:
                        CLNSIG_con = ''
                        CLNSIG_id = CLNSIG['CLNSIG_con']
                    pos = int(record.POS)
                    ref = record.REF    # 参考等位基因
                    #alts = record.ALT[0].value   # 变异等位基因 (元组)
                    alts = record.ALT
                    #variant_type = record.ALT[0].type   # 复杂变异类型

                    if 'GENEINFO' in record.INFO.keys():
                        gene_name = record.INFO['GENEINFO']
                    else:
                        gene_name = ''

                    if 'gnomad312_AF' in record.INFO.keys():
                        AF = record.INFO['gnomad312_AF']
                    else:
                        AF = ''
                    #distance = (len(alts) - len(ref))
                    label = []
                    mask =[]
                    v_label = []
                    for alt in alts:
                        v_label.append(VARIAT_DICT["B_"+alt.type])
                        if len(alt.value) > 1:
                            for v in alt.value[1:]:
                                v_label.append(VARIAT_DICT["I_"+alt.type])
                        #str_label = ''.join(v_label)
                        if len(alt.value) < length_fragment//2 and len(ref) < length_fragment//2:
                            if (length_fragment -  len(alt.value)) % 2 ==0:
                                lenth_half = (length_fragment -  len(alt.value))//2
                                get_seq = f"{ref_seq[pos-1-lenth_half:pos-1]}{alt.value}{ref_seq[pos-1+len(ref):pos-1+len(ref)+lenth_half]}"
                                label[0:lenth_half] = [0] * lenth_half
                                label[lenth_half:lenth_half+len(alt.value)] = v_label
                                label[lenth_half+len(alt.value):2*lenth_half+len(alt.value)] = [0] * lenth_half
                                mask[0:lenth_half] = [1] * lenth_half
                                mask[lenth_half:lenth_half+len(alt.value)] = [0] * len(alt.value)
                                mask[lenth_half+len(alt.value):2*lenth_half+len(alt.value)] = [1] * lenth_half
                                #print(alt.value)
                                #print(len(get_seq))
                                #print(len(label))       
                                #print(len(mask))                        
                                #print(get_seq[lenth_half:lenth_half+len(alt.value)])
                                #print(ref)
                                #print(ref_seq[pos-1:pos-1+len(ref)])
                                #print(label[lenth_half:lenth_half+len(alt.value)])
                                #print(mask[lenth_half:lenth_half+len(alt.value)])
                                logging.info("~~~~~~~~~~~~~~")
                            else:
                                lenth_half = (length_fragment - len(alt.value))//2
                                get_seq = f"{ref_seq[pos-1-lenth_half:pos-1]}{alt.value}{ref_seq[pos-1+len(ref):pos+len(ref)+lenth_half]}"
                                label[0:lenth_half] = [0] * lenth_half
                                label[lenth_half:lenth_half+len(alt.value)] = v_label
                                label[lenth_half+len(alt.value):2*lenth_half+len(alt.value)+1] = [0] * (lenth_half+1)
                                mask[0:lenth_half] = [1] * lenth_half
                                mask[lenth_half:lenth_half+len(alt.value)] = [0] * len(alt.value)
                                mask[lenth_half+len(alt.value):2*lenth_half+len(alt.value)] = [1] * (lenth_half+1)
                                #logging.info(alt.value)                              
                                #logging.info(get_seq[lenth_half:lenth_half+len(alt.value)])
                                #logging.info(ref)
                                #logging.info(ref_seq[pos-1:pos-1+len(ref)])
                                #logging.info(label[lenth_half:lenth_half+len(alt.value)])
                                #logging.info(mask[lenth_half:lenth_half+len(alt.value)])
                                #print(len(get_seq))
                                #print(len(label))       
                                #print(len(mask))  
                                #logging.info("*****************")
                            get_seq = clean_sequence(get_seq)
                            seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']
                            #get_label = [''.join(label)]
                            #print(variation[record.POS])
                            #writer.writerow([seq_tokenized,label,variant_type,gene_name,CLNSIG,AF,chr,pos,ref,alts])
                            num +=1
                            yield {"input_ids": seq_tokenized, "attention_mask": mask, "input_ner": label, "variant_type":alt.type,"gene_name":gene_name,"CLNSIG":CLNSIG,"AF":AF,"chr":chr,"pos":pos,"ref":ref,"alt":alt.value,"location":lenth_half}
                            
            #logger.info(f"There are {num} variants on {chr} ")
    hf_ds = Dataset.from_generator(generate_data)                
    #logger.info(f"total number of generate variant data is :{num}")
    #logger.info("start generate the Clinvar anno dataset!!")
    #hf_ds = load_dataset("csv", 
    #    delimiter=",",
    #    name="Clinvar_annotation_seq_dataset",  
    #    trust_remote_code=True, 
    #    data_files={
    #        "train": clinvar_seq_plain_file,
    #    },
    #    num_proc=10,
    #)
    logger.info(f"Generated HF datasets: \n{hf_ds}")
    #num_train = int(len(hf_ds)*0.8)
    #num_test = int(len(hf_ds)*0.9)
    #raw_iterdataset = IterableDatasetDict()
    res_ds = DatasetDict()
    res_ds['train'] = hf_ds   #train_test_split()
    #res_ds['test'] = hf_ds.select(range(num_train,num_test))
    #res_ds['Val'] = hf_ds.select(range(num_test,len(hf_ds)))
    #raw_iterdataset['train'] = hf_ds['train'].to_iterable_dataset(num_shards=len(hf_ds['train']))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_byvariant_20250329"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

def stat_data():
    length_fragment=1*1024
    reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf')  #v211_Gnomad.hg38_multianno.vcf
    v4_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz.tbi')

    num_more_ref = 0  #>length_fragment
    num_more_half_ref =0 #>length_fragment//2
    max_len_ref =0 
    num_more_alt = 0
    num_more_half_alt =0
    max_len_alt =0 
    #CLNSIG=[]
    AF = []
    chroms_a = []
    nan_CLNSIG =0
    nan_AF = 0
    n = 0
    num_type = 0
    CLNSIG_0 = 0
    CLNSIG_1 = 0
    CLNSIG_2 = 0
    CLNSIG_same = 0
    CLNSIG_diffrent = 0
    CLNSIG_nomap = 0
    AF_same = 0
    AF_diffrent = 0
    AF_nomap = 0
    AF_0 = 0
    AF_1 = 0
    gnomad_ver = 'CSQ' #'gnomad41_genome_AF' gnomad312_AF
    for record in reader: 
        '''
        pos = int(record.POS)
        ref = record.REF    # 参考等位基因
        if len(ref)>length_fragment:
            num_more_ref +=1
        if len(ref)>length_fragment//2:
            num_more_half_ref +=1
        if len(ref)>max_len_ref:
            max_len_ref = len(ref)
        '''
        #print(record)
        #print(record.header.info)
        alts = record.ALT
        pos = int(record.POS)
        crs = []
        un_crs = 0
        for i, alt in enumerate(alts):
            #if len(alt.value)>length_fragment:
            #    num_more_alt +=1
            #if len(alt.value)>length_fragment//2:
            #    num_more_half_alt +=1
            #if len(alt.value)>max_len_alt:
            #    max_len_alt = len(alt.value)
            #print(alt.type)
            if alt.type == 'SNV' or alt.type == 'SNP':
            #    num_type +=1
                if 'CLNREVSTAT' in record.INFO.keys():
                    if isinstance(record.INFO['CLNREVSTAT'],list):
                        if record.INFO['CLNREVSTAT'][i] in crs:
                            un_crs += 1
                        else:
                            crs.append()

                    
                '''
                if 'CLNSIG' in record.INFO.keys():
                    if isinstance(record.INFO['CLNSIG'],list):
                        if record.INFO['CLNSIG'][i] in CLNSIG:
                            if record.INFO['CLNSIG'][i] =='':
                                nan_CLNSIG +=1
                            elif CLNSIG[record.INFO['CLNSIG'][i]] == 0:
                                CLNSIG_0 += 1
                            elif CLNSIG[record.INFO['CLNSIG'][i]] == 1:
                                CLNSIG_1 += 1
                            elif CLNSIG[record.INFO['CLNSIG'][i]] == 2:
                                CLNSIG_2 += 1 
                        for v4_record in v4_reader.fetch(record.CHROM , pos-1, pos):
                            if 'CLNSIG' in v4_record.info.keys() and record.ID[0] == v4_record.id:
                                if CLNSIG[record.INFO['CLNSIG'][i]] == CLNSIG[v4_record.info['CLNSIG'][i]]:
                                    CLNSIG_same += 1
                                else:
                                    CLNSIG_diffrent +=1 
                            else:
                                CLNSIG_nomap +=1                                                  
                    elif record.INFO['CLNSIG']=="":
                        nan_CLNSIG +=1
                    else:
                        print(f"record.INFO['CLNSIG'] is : {record.INFO['CLNSIG']}")                    
                else:
                    nan_CLNSIG +=1


                if gnomad_ver in record.INFO.keys():
                    #print(record.INFO[gnomad_ver][0].split('|')[47])
                    
                    if record.INFO[gnomad_ver][0].split('|')[47] == '': #record.INFO[gnomad_ver] ==[] or record.INFO[gnomad_ver] ==[''] or record.INFO[gnomad_ver] is None:
                        nan_AF +=1 
                    else:
                        AF.append(float(record.INFO[gnomad_ver][0].split('|')[47]))   #record.INFO[gnomad_ver][i]
                        if float(record.INFO[gnomad_ver][0].split('|')[47]) > 0.01:
                            AF_1 += 1
                        else:
                            AF_0 += 1
                        for v4_record in v4_reader.fetch(record.CHROM , pos-1, pos):
                            if 'gnomad41_genome_AF' in v4_record.info.keys() and record.ID[0] == v4_record.id:
                                print(record.INFO[gnomad_ver][0].split('|')[47])
                                print(v4_record.info['gnomad41_genome_AF'][i])
                                print(record.INFO[gnomad_ver][0].split('|')[47] == v4_record.info['gnomad41_genome_AF'][i])
                                print('gnomad41_genome_AF' in v4_record.info.keys())
                                if record.INFO[gnomad_ver][0].split('|')[47] == v4_record.info['gnomad41_genome_AF'][i]:
                                    AF_same += 1
                                else:
                                    AF_diffrent +=1 
                            else:
                                AF_nomap +=1                  
                else:
                    nan_AF +=1
                '''
            n += 1
    #missing_keys = set(CLNSIG) - set(CLNSIG_dict.keys())
    #print("不在字典键中的元素:", missing_keys)
    #logger.info(f"ref长于{length_fragment}的序列有：{num_more_ref}")
    #logger.info(f"ref长于{length_fragment//2}的序列有：{num_more_half_ref}")
    #logger.info(f"ref最长的序列长度为：{max_len_ref}")
    #logger.info(f"alt长于{length_fragment}的序列有：{num_more_alt}")
    #logger.info(f"alt长于{length_fragment//2}的序列有：{num_more_half_alt}")
    #logger.info(f"alt最长的序列长度为：{max_len_alt}")
    logger.info(f"The number of total seamples is ：{n}")
    logger.info(f"The number of cases where CLNSIG_id equals 0 is ：{CLNSIG_0}")
    logger.info(f"The number of cases where CLNSIG_id equals 1 is ：{CLNSIG_1}")
    logger.info(f"The number of cases where CLNSIG_id equals 2 is ：{CLNSIG_2}")
    logger.info(f"CLNSIG注释相同的有 ：{CLNSIG_same}，注释不同的有{CLNSIG_diffrent},v4中没有的有{CLNSIG_nomap}")
    #logger.info(f"chroms list 有：{chroms_a}")
    logger.info(f"CLNSIG list 为空的数是：{nan_CLNSIG} ")
    logger.info(f"AF 为空的数是：{nan_AF} ; AF不为空的数量是：{len(AF)} , 占比为：{nan_AF/num_type}")
    logger.info(f"AF注释相同的有 ：{AF_same}，注释不同的有{AF_diffrent},v4中没有的有{AF_nomap}")
    logger.info(f"SNV的变异数目为：{num_type}，snv 占的比例为：{num_type/n}")
    logger.info(f"af 高频：{AF_1}, af 低频：{AF_0}")

    continuous_data = pd.DataFrame(AF, columns=['AF'])['AF']
    stats = {
        "mean": np.mean(continuous_data),
        "median": np.median(continuous_data),
        "std": np.std(continuous_data),
        "min": np.min(continuous_data),
        "max": np.max(continuous_data),
        "25%": np.percentile(continuous_data, 25),
        "75%": np.percentile(continuous_data, 75)
    }
    feature_name = 'AF'
    print("="*40)
    print(f"特征 '{feature_name}' 的统计信息:")
    for key, value in stats.items():
        print(f"{key:>5}: {value:.6f}")
    print("="*40)
    #print(f"{empty_a_count/len(dataset['test'])}条数据的AF为None")
    # 4. 可视化分布
    '''
    plt.figure(figsize=(12, 6))

    # 直方图 + KDE曲线
    plt.subplot(1, 2, 1)
    
    stat='probability'
    #plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1])  #,[0, 0.2, 0.4, 0.6, 0.8, 1]
    sns.histplot(continuous_data, kde=True, bins=100, color='blue', stat=stat) #percent\density
    plt.axvline(stats['mean'], color='red', linestyle='--', label=f"Mean: {stats['mean']:.2f}")
    plt.axvline(stats['median'], color='green', linestyle=':', label=f"Median: {stats['median']:.2f}")
    plt.title(f'Distribution of {feature_name}')
    plt.xlabel(feature_name)
    if stat == 'percent':
        plt.gca().yaxis.set_major_formatter(PercentFormatter())  # 自动显示为百分比
        plt.ylabel('Percentage (%)')
    else:
        plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        plt.ylabel('Probability')
    plt.legend()
    '''
    #plt.hist(continuous_data, bins=100, color='skyblue', edgecolor='black', alpha=0.7)
    #plt.xlabel('Value')
    #plt.ylabel('Frequency')
    #plt.title('Distribution of Continuous Data (100 Bins)')
    #plt.grid(axis='y', linestyle='--', alpha=0.5)
    '''
    # 箱线图
    plt.subplot(1, 2, 2)
    sns.boxplot(x=continuous_data, color='lightgreen')
    plt.title(f'Boxplot of {feature_name}')
    plt.xlabel(feature_name)

    plt.tight_layout()
    plt.show()
    plt.savefig(f'image/data/AF_DATAdistribution_vep.jpg')
    
    # 5. 输出完整分布描述
    print("\n详细分布描述:")
    print(continuous_data.describe())

    # 6. 高级分析：正态性检验（可选）
    from scipy import stats as stats_test
    stat, p = stats_test.shapiro(continuous_data)
    print(f"\nShapiro-Wilk正态性检验: statistic={stat:.6f}, p-value={p:.6f}")
    if p > 0.05:
        print("数据可能符合正态分布")
    else:
        print("数据可能不符合正态分布")
    '''

def generat_ds_from_annoedvcf():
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
    

    def generate_data(): 
        reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf')
        #skip_lines = 3240000  # 假设跳过前50行（根据实际文件调整）
        #for _ in range(skip_lines):
        #    next(reader)
        for record in reader: 
            if record.CHROM != 'MT':
                num_chrom = 'chr'+record.CHROM
            else:
                num_chrom = 'chrM'
            
            if record.ALT != [] and int(record.POS) >= 1024 and num_chrom in chroms:
                ref_seq = fasta_sequences[num_chrom].seq
                #print(record)
                pos = int(record.POS)               
                ref = record.REF    # 参考等位基因
                #alts = record.ALT[0].value   # 变异等位基因 (元组)
                alts = record.ALT
                #variant_type = record.ALT[0].type   # 复杂变异类型

                if 'GENEINFO' in record.INFO.keys():
                    gene_name = record.INFO['GENEINFO']
                else:
                    gene_name = ''

                #distance = (len(alts) - len(ref))
                
                mask =[]
                v_label = []
                for i, alt in enumerate(alts):
                    if alt.type == 'SNV' and alt.value != "":
                        variant_id = record.ID[i]

                        if 'gnomad41_genome_AF' in record.INFO.keys() and record.INFO['gnomad41_genome_AF'] != [] and record.INFO['gnomad41_genome_AF'] != ['']:
                            AF = float(record.INFO['gnomad41_genome_AF'][i])
                            if AF > 0.01:
                                AF_id = 1
                            else:
                                AF_id = 0
                        else:
                            AF = None
                            AF_id = None

                        if 'CLNSIG' in record.INFO.keys():
                            #if isinstance(record.INFO['CLNSIG'],list):
                            CLNSIG_con = record.INFO['CLNSIG'][i]
                            CLNSIG_id = CLNSIG[CLNSIG_con]
                            #else:
                            #    CLNSIG = record.INFO['CLNSIG']
                        else:
                            CLNSIG_con = ''
                            CLNSIG_id = CLNSIG[CLNSIG_con]
                        
                        if 'MC' in record.INFO.keys():
                            MC = record.INFO['MC'][i].split('|')[1]
                        else:
                            MC = ''
                        select_list = range(1,1023)
                        train_list = random.sample(select_list, 5)
                        for sub_location in train_list:
                            input_ner = []
                            get_seq = ""
                            #if ref_seq[pos-1] != ref:
                            #    print(f"pos-1:{ref_seq[pos-1]}    ref is : {ref}")
                            get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt.value}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"

                            get_seq = clean_sequence(get_seq)
                            seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

                            input_ner[0: sub_location] = [0] * sub_location
                            input_ner[sub_location: sub_location + len(alt.value)] = [1] * len(alt.value)
                            input_ner[sub_location + len(alt.value): length_fragment] = [0] * (length_fragment-sub_location-len(alt.value))

                            #print(sub_location)
                            #print(ner)
                            #print(next((i for i, x in enumerate(ner) if x != 0), None))
                            
                            #print(f'alt.value is {alt.value}')
                            #print(f'get_seq[sub_location] is {get_seq[sub_location-2:sub_location+2]}')
                            #print(get_seq[sub_location] == alt.value)
                            #print(f'lenght of sequence is {len(get_seq)}')
                            #print(f'lenght of ner is {len(ner)}')
                            #print(ner[sub_location])
                            if len(get_seq) ==1024 and len(input_ner) == 1024 and get_seq[sub_location] == alt.value and input_ner[sub_location] == 1:                                                     
                                yield {"input_ids": seq_tokenized,  "input_ner": input_ner, "variant_type":alt.type,"variant_id":variant_id,"gene_name":gene_name,"CLNSIG_id":CLNSIG_id,"CLNSIG":CLNSIG_con,"AF":AF,"AF_id":AF_id,"MC":MC,"chr":record.CHROM,"pos":pos,"ref":ref,"alt":alt.value,"location":sub_location}
                                #print({"input_ids": seq_tokenized,  "input_ner": ner, "variant_type":alt.type,"variantid":variant_id,"gene_name":gene_name,"CLNSIG":CLNSIG_id,"CLNSIG_con":CLNSIG_con,"AF":AF,"MC":MC,"chr":record.CHROM,"pos":pos,"ref":ref,"alt":alt.value,"location":sub_location})
                            else:
                                logger.info(f'catch one qc Abnormal data is : {record}')
                                logger.info(f'len(get_seq) is : {len(get_seq)}')
                                logger.info(f'len(ner) == 1024 is : {len(input_ner)}')
                                logger.info(f'get_seq[sub_location] == alt.value is : {get_seq[sub_location]} and {alt.value}')
                                logger.info(f'ner[sub_location] is : {input_ner[sub_location]}')
                                
    
    hf_ds = Dataset.from_generator(generate_data)                
    logger.info(f"Generated HF datasets: \n{hf_ds}")
    
    hf_ds = hf_ds.shuffle()
    num_train = int(len(hf_ds)*0.8)
    num_test = int(len(hf_ds)*0.9)
    #raw_iterdataset = IterableDatasetDict()
    res_ds = DatasetDict()
    res_ds['train'] = hf_ds.select(range(0,num_train))   #train_test_split()
    res_ds['test'] = hf_ds.select(range(num_train,num_test))
    res_ds['Vali'] = hf_ds.select(range(num_test,len(hf_ds)))
    #raw_iterdataset['train'] = hf_ds['train'].to_iterable_dataset(num_shards=len(hf_ds['train']))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_Gnomad41_SNV_1024_tokened_807"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

def generat_VUSds():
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
    

    def generate_datas(): 
        reader2 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz')
        #reader2 = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz.tbi')

        reader1 = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz.tbi')  #Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/clinvar706_Gnomad312.hg38_multianno.vcf')
        #skip_lines = 3240000  # 假设跳过前50行（根据实际文件调整）
        #for _ in range(skip_lines):
        #    next(reader)
        vus_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/vus_gnomad312to41.csv"
        num_vus = 0
        with open(vus_file ,'a+') as out_fh:
            writer = csv.writer(out_fh)
            writer.writerow(['input_ids','input_ner', 'variant_type','variant_id', 'gene_name','CLNSIG_id','CLNSIG','AF','AF_id','MC','chr','pos','ref','alt','location'])
            for record in reader2:
                if record.CHROM != 'MT':
                    num_chrom = 'chr'+record.CHROM
                else:
                    num_chrom = 'chrM'
                
                if 'CLNSIG' in record.INFO.keys() and record.ALT != [] and int(record.POS) >= 1024 and num_chrom in chroms:
                    ref_seq = fasta_sequences[num_chrom].seq
                    #print(record)
                    pos = int(record.POS)               
                    ref = record.REF    # 参考等位基因
                    #alts = record.ALT[0].value   # 变异等位基因 (元组)
                    alts = record.ALT
                    #variant_type = record.ALT[0].type   # 复杂变异类型

                    if 'GENEINFO' in record.INFO.keys():
                        gene_name = record.INFO['GENEINFO']
                    else:
                        gene_name = ''

                    #distance = (len(alts) - len(ref))
                    ner = []
                    mask =[]
                    v_label = []
                    for i, alt in enumerate(alts):
                        if alt.type == 'SNV': # and CLNSIG[record.INFO['CLNSIG'][i]] == 2
                            if not list(reader1.fetch(record.CHROM , pos-1, pos)):
                                num_vus += 1
                           #for record1 in reader1.fetch(record.CHROM , pos-1, pos):     # pysam的pos是0-based
                            #    if  'CLNSIG' in record1.info.keys()  and record.ID[0] == record1.id and record1.info['CLNSIG'][i] != record.INFO['CLNSIG'][i]: #CLNSIG[record1.info['CLNSIG'][i]] != 2
                                CLNSIG_con = record.INFO['CLNSIG'][i]
                                CLNSIG_id = CLNSIG[CLNSIG_con]
                                variant_id = record.ID[i]
                                if 'gnomad41_genome_AF' in record.INFO.keys() and record.INFO['gnomad41_genome_AF'] != [] and record.INFO['gnomad41_genome_AF'] != ['']:
                                    AF = float(record.INFO['gnomad41_genome_AF'][i])
                                    if AF > 0.01:
                                        AF_id = 1
                                    else:
                                        AF_id = 0
                                else:
                                    AF = None
                                    AF_id = None
                                
                                if 'MC' in record.INFO.keys():
                                    MC = record.INFO['MC'][i].split('|')[1]
                                else:
                                    MC = ''
                                
                                #select_list = range(1,1024)
                                #train_list = random.sample(select_list, 5)
                                train_list = [512] 
                                for sub_location in train_list:
                                    get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt.value}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"
                                    get_seq = clean_sequence(get_seq)
                                    seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']
                                    ner[0:sub_location] = [0] * sub_location
                                    ner[sub_location:sub_location+len(alt.value)] = [1] * len(alt.value)
                                    ner[sub_location+len(alt.value):length_fragment] = [0] * (length_fragment-sub_location-len(alt.value))
                                    if len(get_seq) ==1024 and len(ner) == 1024 and get_seq[sub_location] == alt.value : 
                                        writer.writerow([seq_tokenized, ner, alt.type, variant_id, gene_name, CLNSIG_id, CLNSIG_con, AF, AF_id, MC, record.CHROM, pos, ref, alt.value, sub_location])                           
                                        yield {"input_ids": seq_tokenized,  "input_ner": ner, "variant_type":alt.type,"variant_id":variant_id,"gene_name":gene_name,"CLNSIG_id":CLNSIG_id,"CLNSIG":CLNSIG_con,"AF":AF,"AF_id":AF_id,"MC":MC,"chr":record.CHROM,"pos":pos,"ref":ref,"alt":alt.value,"location":sub_location}
                                        #print({"input_ids": seq_tokenized,  "input_ner": ner, "variant_type":alt.type,"variantid":variant_id,"gene_name":gene_name,"CLNSIG":CLNSIG_id,"CLNSIG_con":CLNSIG_con,"AF":AF,"MC":MC,"chr":record.CHROM,"pos":pos,"ref":ref,"alt":alt.value,"location":sub_location})
                                    else:
                                        logger.info(f'catch one qc Abnormal data is : {record} ,get_seq[sub_location] is :{get_seq[sub_location]} alt.value is: {alt.value }, len(get_seq) is:{len(get_seq)}')
    '''                            
    features = Features({
    "input_ids": Value("string"),
    "input_ner":Value("string"),
    "variant_type": Value("string"),
    "variant_id": Value("int64"),
    "gene_name": Value("string"),
    "CLNSIG_id": Value("int64"),
    "CLNSIG": Value("string"),
    "AF": Value("float64"),
    "AF_id": Value("int64"),
    "MC": Value("string"),
    "chr":Value("string"),
    "pos":Value("int64"),
    "ref":Value("string"),
    "alt":Value("string"),
    "location":Value("int64")
    })
    '''        
    
    hf_ds = Dataset.from_generator(generate_datas)                
    logger.info(f"Generated HF datasets: \n{hf_ds}")

    res_ds = DatasetDict()
    res_ds['test'] = hf_ds
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_VUS_between217_706_tokened_805"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

def generat_dataseet_v41_VUSinVali():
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
    

    def generate_datas_test(): 
        reader2 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz')
        reader1 = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz.tbi') 
        #skip_lines = 3510000  # 假设跳过前50行（根据实际文件调整）
        #for _ in range(skip_lines):
        #    next(reader2)
        for record in reader2:
            if record.CHROM != 'MT':
                num_chrom = 'chr'+record.CHROM
            else:
                num_chrom = 'chrM'
            
            if 'CLNSIG' in record.INFO.keys() and record.ALT != [] and int(record.POS) >= 1024 and num_chrom in chroms:
                ref_seq = fasta_sequences[num_chrom].seq
                pos = int(record.POS)               
                ref = record.REF    
                alts = record.ALT

                if 'GENEINFO' in record.INFO.keys():
                    gene_name = record.INFO['GENEINFO']
                else:
                    gene_name = ''

                for i, alt in enumerate(alts):
                    if alt.type == 'SNV': 
                        if not list(reader1.fetch(record.CHROM , pos-1, pos)):
                            variant_id = record.ID[i]
                            if 'gnomad41_genome_AF' in record.INFO.keys() and record.INFO['gnomad41_genome_AF'] != [] and record.INFO['gnomad41_genome_AF'] != ['']:
                                AF = float(record.INFO['gnomad41_genome_AF'][i])
                                if 1 >= AF > 0.1:
                                    AF_id = 0
                                elif 0.1 >= AF > 0.01:
                                    AF_id = 1
                                elif 0.01 >= AF > 0.001:
                                    AF_id = 2
                                elif 0.001 >= AF > 0.0001:
                                    AF_id = 3
                                elif 0.0001 >= AF > 0.00001:
                                    AF_id = 4
                                elif 0.00001 >= AF:
                                    AF_id = 5
                            else:
                                AF = None
                                AF_id = None

                            if 'CLNSIG' in record.INFO.keys():
                                CLNSIG_con = record.INFO['CLNSIG'][i]
                                CLNSIG_id = CLNSIG[CLNSIG_con]
                            else:
                                CLNSIG_con = ''
                                CLNSIG_id = CLNSIG[CLNSIG_con]

                            if 'CLNREVSTAT' in record.INFO.keys():
                                review_s = ''.join(record.INFO['CLNREVSTAT'])
                                review_id = ReviewS[review_s]
                            else:
                                review_s = ''
                                review_id = None
                            
                            if 'MC' in record.INFO.keys():
                                MC = record.INFO['MC'][i].split('|')[1]
                            else:
                                MC = ''
                            #select_list = range(1,1024)
                            #train_list = random.sample(select_list, 3)
                            train_list = [512]
                            for sub_location in train_list:
                                input_ner = []
                                get_seq = ""
                                get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt.value}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"

                                get_seq = clean_sequence(get_seq)
                                seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

                                input_ner[0: sub_location] = [0] * sub_location
                                input_ner[sub_location: sub_location + len(alt.value)] = [1] * len(alt.value)
                                input_ner[sub_location + len(alt.value): length_fragment] = [0] * (length_fragment-sub_location-len(alt.value))

                                if len(get_seq) ==1024 and len(input_ner) == 1024 and get_seq[sub_location] == alt.value and input_ner[sub_location] == 1:                                                     
                                    yield {"input_ids": seq_tokenized,  "input_ner": input_ner, "variant_type":alt.type,"variant_id":variant_id,"gene_name":gene_name,"CLNSIG_id":CLNSIG_id,"CLNSIG":CLNSIG_con,"CLNREVSTAT":review_s,"CLNREVSTAT_id":review_id,"AF":AF,"AF_id":AF_id,"MC":MC,"chr":record.CHROM,"pos":pos,"ref":ref,"alt":alt.value,"location":sub_location}
                                else:
                                    logger.info(f'catch one qc Abnormal data is : {record}')
                                    logger.info(f'len(get_seq) is : {len(get_seq)}')
                                    logger.info(f'len(ner) == 1024 is : {len(input_ner)}')
                                    logger.info(f'get_seq[sub_location] == alt.value is : {get_seq[sub_location]} and {alt.value}')
                                    logger.info(f'ner[sub_location] is : {input_ner[sub_location]}') 
    
    def generate_datas_train(): 
        reader2 = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz')
        reader1 = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_anno.vcf.gz.tbi') 
        #skip_lines = 3510000  # 假设跳过前50行（根据实际文件调整）
        #for _ in range(skip_lines):
        #    next(reader2)
        for record in reader2:
            if record.CHROM != 'MT':
                num_chrom = 'chr'+record.CHROM
            else:
                num_chrom = 'chrM'
            
            if 'CLNSIG' in record.INFO.keys() and record.ALT != [] and int(record.POS) >= 1024 and num_chrom in chroms:
                ref_seq = fasta_sequences[num_chrom].seq
                pos = int(record.POS)               
                ref = record.REF    # 参考等位基因
                alts = record.ALT

                if 'GENEINFO' in record.INFO.keys():
                    gene_name = record.INFO['GENEINFO']
                else:
                    gene_name = ''

                ner = []
                mask =[]
                v_label = []
                for i, alt in enumerate(alts):
                    if alt.type == 'SNV': 
                        if list(reader1.fetch(record.CHROM , pos-1, pos)):
                            variant_id = record.ID[i]
                            if 'gnomad41_genome_AF' in record.INFO.keys() and record.INFO['gnomad41_genome_AF'] != [] and record.INFO['gnomad41_genome_AF'] != ['']:
                                AF = float(record.INFO['gnomad41_genome_AF'][i])
                                if 1 >= AF > 0.1:
                                    AF_id = 0
                                elif 0.1 >= AF > 0.01:
                                    AF_id = 1
                                elif 0.01 >= AF > 0.001:
                                    AF_id = 2
                                elif 0.001 >= AF > 0.0001:
                                    AF_id = 3
                                elif 0.0001 >= AF > 0.00001:
                                    AF_id = 4
                                elif 0.00001 >= AF:
                                    AF_id = 5
                            else:
                                AF = None
                                AF_id = 6

                            if 'CLNSIG' in record.INFO.keys():
                                CLNSIG_con = record.INFO['CLNSIG'][i]
                                CLNSIG_id = CLNSIG[CLNSIG_con]
                            else:
                                CLNSIG_con = ''
                                CLNSIG_id = CLNSIG[CLNSIG_con]
                            
                            if 'CLNREVSTAT' in record.INFO.keys():
                                review_s = ''.join(record.INFO['CLNREVSTAT'])
                                review_id = ReviewS[review_s]
                            else:
                                review_s = ''
                                review_id = None

                            if 'MC' in record.INFO.keys():
                                MC = record.INFO['MC'][i].split('|')[1]
                            else:
                                MC = ''
                            #select_list = range(1,1024)
                            #train_list = random.sample(select_list, 3)
                            train_list = [512]
                            for sub_location in train_list:
                                input_ner = []
                                get_seq = ""
                                get_seq = f"{ref_seq[pos-1-sub_location : pos-1]}{alt.value}{ref_seq[pos-1+len(ref) : pos-1+length_fragment-sub_location]}"

                                get_seq = clean_sequence(get_seq)
                                seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']

                                input_ner[0: sub_location] = [0] * sub_location
                                input_ner[sub_location: sub_location + len(alt.value)] = [1] * len(alt.value)
                                input_ner[sub_location + len(alt.value): length_fragment] = [0] * (length_fragment-sub_location-len(alt.value))

                                if len(get_seq) ==1024 and len(input_ner) == 1024 and get_seq[sub_location] == alt.value and input_ner[sub_location] == 1:                                                     
                                    yield {"input_ids": seq_tokenized,  "input_ner": input_ner, "variant_type":alt.type,"variant_id":variant_id,"gene_name":gene_name,"CLNSIG_id":CLNSIG_id,"CLNSIG":CLNSIG_con,"CLNREVSTAT":review_s,"CLNREVSTAT_id":review_id,"AF":AF,"AF_id":AF_id,"MC":MC,"chr":record.CHROM,"pos":pos,"ref":ref,"alt":alt.value,"location":sub_location}
                                else:
                                    logger.info(f'catch one qc Abnormal data is : {record}')
                                    logger.info(f'len(get_seq) is : {len(get_seq)}')
                                    logger.info(f'len(ner) == 1024 is : {len(input_ner)}')
                                    logger.info(f'get_seq[sub_location] == alt.value is : {get_seq[sub_location]} and {alt.value}')
                                    logger.info(f'ner[sub_location] is : {input_ner[sub_location]}') 
    
    hf_train_ds = Dataset.from_generator(generate_datas_train) 
    hf_test_ds = Dataset.from_generator(generate_datas_test)                
    logger.info(f"Generated HF train datasets: \n{hf_train_ds}")
    logger.info(f"Generated HF test datasets: \n{hf_test_ds}")

    hf_train_ds = hf_train_ds.shuffle()
    num_test = int(len(hf_train_ds)*0.9)
    res_ds = DatasetDict()
    res_ds['train'] = hf_train_ds.select(range(0,num_test))   #train_test_split()
    res_ds['eval'] = hf_train_ds.select(range(num_test,len(hf_train_ds)))
    res_ds['test'] = hf_test_ds.shuffle()
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnomad41_l024_tokened_vusintest_910"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")

def af_dataset_panorama():
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
 
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")
    
    train_dataset = clm_tokenized_ds["train"] 
    train_dataset = train_dataset.filter(lambda example: example["AF"] != [] and example["AF"] != None, num_proc=40)
    logger.info(f"train_dataset  dataset is {train_dataset}")
    
    def reset_labels(example):
        if 0.1 < float(example["AF"][0]) <= 1:
            example["AF_class"] = 0  
        elif 0.01 < float(example["AF"][0]) <= 0.1:
            example["AF_class"] = 1
        elif 0.001 < float(example["AF"][0]) <= 0.01:
            example["AF_class"] = 2
        elif 0.0001 < float(example["AF"][0]) <= 0.001: 
            example["AF_class"] = 3
        elif 0.00001 < float(example["AF"][0]) <= 0.0001:
            example["AF_class"] = 4
        elif float(example["AF"][0]) <= 0.00001:
            example["AF_class"] = 5
        else:
            print(example["AF"][0])
        return example
    train_dataset = train_dataset.map(reset_labels)
    count_0 = 0
    count_1 = 0
    count_2 = 0
    count_3 = 0
    count_4 = 0
    count_5 = 0
    
    # 遍历数据集中的每个样本
    for item in train_dataset:
        if item['AF_class'] == 0:
            count_0 += 1
        elif item['AF_class'] == 1:
            count_1 += 1
        elif item['AF_class'] == 2:
            count_2 += 1
        elif item['AF_class'] == 3:
            count_3 += 1
        elif item['AF_class'] == 4:
            count_4 += 1
        elif item['AF_class'] == 5:
            count_5 += 1
    
    print(f"Number of 0s: {count_0}")
    print(f"Number of 1s: {count_1}")
    print(f"Number of 1s: {count_2}")
    print(f"Number of 1s: {count_3}")
    print(f"Number of 1s: {count_4}")
    print(f"Number of 1s: {count_5}")


if __name__ == "__main__":
    #main()
    #stat_data()
    #generat_ds_from_annoedvcf()
    #generat_VUSds()
    generat_dataseet_v41_VUSinVali()
    #af_dataset_panorama()

 