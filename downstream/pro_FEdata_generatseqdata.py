from vcfpy import Reader, Writer
from Bio import SeqIO
import pysam
import gffutils
import pybedtools
import csv
import sys
import os
import re
sys.path.append('..')
import csv
import logging
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from datasets import load_dataset, DatasetDict, IterableDatasetDict,Features, Value, Sequence
import pandas as pd

FU_LABEL_DICT = {'gene': 0,'transcript': 1, 'exon': 2, 'CDS': 3, 'start_codon': 4, 'stop_codon': 5, 'five_prime_UTR': 6, 'three_prime_UTR': 7, 'promoter': 8, 'enhancer': 9, 'silencer': 10}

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

from itertools import islice

def split_sequence(sequence, chunk_size):
    """将序列分成指定长度的片段"""
    return [sequence[i:i + chunk_size] for i in range(0, len(sequence), chunk_size)]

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

def complement(seq):
    """返回序列的互补序列"""
    complement_dict = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C','N':'N'}
    return ''.join(reversed(complement_dict[base] for base in seq))

def main():
    
    type = 'enhancer'
    #reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf','/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz.tbi')
    #with open('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf', 'r', encoding='utf-8', errors='ignore') as f:
    #    reader = Reader(f)
    if type == 'clinvar':
        vcf_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz','r',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz.tbi')
        gnomad_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_multianno.vcf',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz.tbi')
        #for records in gnomad_reader.fetch(contig="1"):  # 使用contig=num_chrom来指定染色体编号为1的变异     
    #    print(records)
    #writer = Writer.from_path('modified_example.vcf', reader)
    #prog = re.compile(r"cluster(\d*_\w*)")
    #print(list(vcf_reader.header.info))
    length_fragment=8*1024
    if type == 'silencer':
        with open('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/hg38/hg19.fa', 'rt') as f:
            fasta_hg19 =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
    else:
        with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
            fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
        #for record in SeqIO.parse(f, 'fasta'):
            # parse descriptions in the fasta file
            #description = record.description
            #print(description)
            #n += 1
            #if n>100:
                #print(regex_match)
                #print(sequence)
                #print(ddf)
    #print(fasta_sequences.keys())
    #print("start load gff file to db!")
    if type == 'exon' or  type == 'CDS':
        gff3_file = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/hg38/Homo_sapiens.GRCh38.113.chr.gff3'
        #db = gffutils.create_db(gff3_file, dbfn='hg38.db', force=True, keep_order=True, merge_strategy='merge', sort_attribute_values=True)
        gff3_db = gffutils.FeatureDB("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/hg38.db")
    if type == 'gencode':
        gff3_file = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/hg38/gencode.v47.annotation.gff3'
        #db = gffutils.create_db(gff3_file, dbfn='gencode1.db', force=True, keep_order=True, merge_strategy='merge', sort_attribute_values=True)
        gff3_db = gffutils.FeatureDB("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/gencode1.db")

    if type == 'promoter':
        #bed_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/hg38/epd128_HS_NCBI36.BED"  # 启动子BED文件
        f5_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/promoters/hg38_fair+new_CAGE_peaks_phase1and2.bed"  # 启动子BED文件
        epd_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/promoters/Hs_EPDnew.bed"
        f5_promoters = pd.read_csv(f5_file, sep='\t', header=1, names=["chrom", "start", "end", "name", "score", "strand",'a','b','c'])
        epd_promoters = pd.read_csv(epd_file, sep='\t', header=1, names=["data"])
        #promoters = pd.read_csv(bed_file)
    if type == 'enhancer':
        vista_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/enhancers/VISTA_locus.tsv"  # 增强子BED文件
        f5_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/enhancers/F5.hg38.enhancers.bed"  # 增强子BED文件
        vista_promoters = pd.read_csv(vista_file, sep='\t', header=1, names=["vista_id", "status", "tissue", "experiment", "backbone", "stage",'ass','coord','hg38','mm10'])
        f5_promoters = pd.read_csv(f5_file, sep='\t', header=1, names=["chrom", "start", "end", "genomon_ass", "score", "strand",'a','b','c','d','e','f'])
    if type == 'silencer':
        csv_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/silencer/202503190455455119pv.csv" 
        
             

    num = 0
    logger.info(f"start Traverse the exon data!!!")
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))
    
    FU_seq_plain_file = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/{type}_seq_token_v3.csv"

    with open(FU_seq_plain_file,'a+') as out_fh:
        writer = csv.writer(out_fh)
        #writer.writerow(['input_ids','attention_mask','label', 'chr','start','end','seq_id','strand','gene_name','gene_type'])
        writer.writerow(['seq','label','chr','start','end','seq_id','strand','gene_name','gene_type'])
        fe_dict = {}
        if type == 'silencer':
            with open(csv_file, mode='r', newline='', encoding='utf-8') as file:
                silencers = csv.reader(file)  # 创建 CSV 读取器
                next(silencers)
                for row in silencers:
                    
                    #print(row)
                    #print(exon.id)
                    start = int(row[3])
                    end = int(row[4])
                    strand = row[14]
                    gene_name = row[11]
                    #seq_len = end-start
                    #if seq_len < length_fragment:
                    chrom = row[2]
                    exon_id = row[1]          
                    if chrom == 'chrMT':
                        chrom = 'chrM'
                    dna_seq_pos = extract_sequence(fasta_hg19[chrom],start=start,end=end,strand='+')
                    clean_seq_pos = clean_sequence(dna_seq_pos)
                    #tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                    #mask_pos = tokenization.tokenizer(clean_seq_pos)['attention_mask']
                    writer.writerow([clean_seq_pos,type, chrom,start,end,exon_id,strand,gene_name,''])
                    num += 1
        if type == 'gencode':
            for fe in gff3_db.all_features():  #.features_of_type(type):
                #print(fe)
                start = fe.start
                end = fe.end
                strand = fe.strand
                type_fe = fe.featuretype
                if type_fe not in fe_dict:
                    #fe_dict[type] = 1
                    fe_dict.setdefault(type_fe, 1)
                else:
                    fe_dict[type_fe] +=1
                seq_len = fe.end-fe.start
                #if seq_len < length_fragment:
                chrom = fe.chrom
                fe_id = fe.id

                if 'gene_name' in fe.attributes.keys():
                    gene_name = fe.attributes['gene_name'][0]
                else:
                    gene_name = ''
                if 'gene_type' in fe.attributes.keys():
                    gene_type = fe.attributes['gene_type'][0]
                else:
                    gene_type = ''
        
                pad_len = length_fragment - seq_len
                pattern = r'chr(?!(\d))([\w]+)(\d+)$'  # 注意这里使用了前瞻断言 (?!(\d)) 来确保紧跟在任意字符序列后的是数字
                match = re.match(pattern, chrom)
                if match:
                    # 提取数字并重新构建字符串
                    number = match.group(2)
                    chrom = f'chr{number}'

                if chrom == 'chrMT':
                    chrom = 'chrM'
                dna_seq_pos = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand=strand)
                #dna_seq_neg = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand='-')
                #sequence_pos = f"{fasta_sequences[chrom].seq[start-1-seq_len:start-1]}{dna_seq_pos}"
                #pad_seq_neg = clean_sequence(fasta_sequences[chrom].seq[end+1:end+1+pad_len])
                #neg_seq = complement(pad_seq_neg)
                #neg_seq = neg_seq[::-1]
                #dna_seq_neg = f"{neg_seq}{dna_seq_neg}"
                clean_seq_pos = clean_sequence(dna_seq_pos)
                #clean_seq_neg = clean_sequence(dna_seq_neg)
                #tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                #mask_pos = tokenization.tokenizer(clean_seq_pos)['attention_mask']
                #tokenized_neg = tokenization.tokenizer(clean_seq_neg)['input_ids']
                writer.writerow([clean_seq_pos,type_fe, chrom,start,end,fe_id,strand,gene_name,gene_type])
                #writer.writerow([tokenized_neg,1, chrom,exon_id])
                num += 1
                #logger.info(f" gencode comment hg38 generates a total of {num} sequences, which are detailed as follows:{fe_dict}")
        if type == 'exon' or  type == 'CDS':
            for exon in gff3_db.features_of_type(type):
                #print(exon.id)
                start = exon.start
                end = exon.end
                seq_len = exon.end-exon.start
                #if seq_len < length_fragment:
                chrom = 'chr'+exon.chrom
                exon_id = exon.id           
                pad_len = length_fragment - seq_len
                if chrom == 'chrMT':
                    chrom = 'chrM'
                dna_seq_pos = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand='+')
                #dna_seq_neg = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand='-')
                #sequence_pos = f"{fasta_sequences[chrom].seq[start-1-seq_len:start-1]}{dna_seq_pos}"
                #pad_seq_neg = clean_sequence(fasta_sequences[chrom].seq[end+1:end+1+pad_len])
                #neg_seq = complement(pad_seq_neg)
                #neg_seq = neg_seq[::-1]
                #dna_seq_neg = f"{neg_seq}{dna_seq_neg}"
                clean_seq_pos = clean_sequence(dna_seq_pos)
                #clean_seq_neg = clean_sequence(dna_seq_neg)
                tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                
                #tokenized_neg = tokenization.tokenizer(clean_seq_neg)['input_ids']
                writer.writerow([tokenized_pos,mask_pos,1, chrom,start,end,exon_id])
                #writer.writerow([tokenized_neg,1, chrom,exon_id])
                num += 1
                #logger.info(num)
                #else:
                #    logger.info(f"Captures an exon sequence with a length greater than {length_fragment} ,it is :{exon_id}")
        if type == 'promoter':
            for _, row in f5_promoters.iterrows():
                chrom = row["chrom"]
                start = row["start"]
                end = row["end"]
                name = row["name"]
                if 1==1:
                    strand = row["strand"]         
                    if chrom == 'chrMT':
                        chrom = 'chrM'
                    #print(chrom)
                    #print(start)
                    dna_seq_pos = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand=strand)
                    #dna_seq_neg = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand='-')
                    clean_seq_pos = clean_sequence(dna_seq_pos)
                    #clean_seq_neg = clean_sequence(dna_seq_neg)
                    #tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                    #mask_pos = tokenization.tokenizer(clean_seq_pos)['attention_mask']
                    #tokenized_neg = tokenization.tokenizer(clean_seq_neg)['input_ids']
                    writer.writerow([clean_seq_pos,type, chrom,start,end,'',strand,name,''])
                    #writer.writerow([tokenized_neg,1, chrom,name])
                    num += 1
            for _, row in epd_promoters.iterrows():
                print(row)
                print(row['data'].split(' ')[0:3])
                chrom = row['data'].split(' ')[0]
                start = int(row['data'].split(' ')[1])
                end = int(row['data'].split(' ')[2])
                name = row['data'].split(' ')[3]
                strand = row['data'].split(' ')[5]        
                if chrom == 'chrMT':
                    chrom = 'chrM'
                dna_seq_pos = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand=strand)
                clean_seq_pos = clean_sequence(dna_seq_pos)
                #tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                #mask_pos = tokenization.tokenizer(clean_seq_pos)['attention_mask']
                writer.writerow([clean_seq_pos,type, chrom,start,end,'',strand,name,''])
        if type == 'enhancer':
            for _, row in f5_promoters.iterrows():
                
                chrom = row["chrom"]
                start = row["start"]
                end = row["end"]
                name = ''    
                if chrom == 'chrMT':
                    chrom = 'chrM'
                    #print(chrom)
                    #print(start)
                dna_seq_pos = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand='+')
                clean_seq_pos = clean_sequence(dna_seq_pos)
                #tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                #mask_pos = tokenization.tokenizer(clean_seq_pos)['attention_mask']
                writer.writerow([clean_seq_pos,type,chrom,start,end,name,'+','',''])
                num += 1
            for _, row in vista_promoters.iterrows():
                status = row["status"]
                if status == 'positive' and not pd.isna(row["hg38"]) :
                    chrom = row["hg38"].split(':')[0]
                    start = int(row["hg38"].split(':')[1].split('-')[0])
                    end = int(row["hg38"].split(':')[1].split('-')[1])
                    strand = '+'      
                    if chrom == 'chrMT':
                        chrom = 'chrM'
                    dna_seq_pos = extract_sequence(fasta_sequences[chrom],start=start,end=end,strand=strand)
                    clean_seq_pos = clean_sequence(dna_seq_pos)
                    #tokenized_pos = tokenization.tokenizer(clean_seq_pos)['input_ids']
                    #mask_pos = tokenization.tokenizer(clean_seq_pos)['attention_mask']
                    writer.writerow([clean_seq_pos,type,chrom,start,end,'','+','',''])


    logger.info(f"total number of generate {type} data is :{num}")
    logger.info(f"start generate the {type} dataset!!")
    '''
    features = Features({
    "input_ids": Sequence(Value("float64")),
    "attention_mask": Sequence(Value("float64")),
    "label":Value("int32"),
    "chr": Value("string"),
    "start": Value("int64"),
    "end": Value("int64"),
    "seq_id": Value("string"),
    "strand": Value("string"),
    "gene_name": Value("string"),
    "gene_type": Value("string")   # 列表类型
    })
    hf_ds = load_dataset("csv", 
        delimiter=",",
        name="Clinvar_annotation_seq_dataset",  
        trust_remote_code=True, 
        data_files={
            "train": FU_seq_plain_file,
        },
        features=features,
        num_proc=10,
    )
    logger.info(f"Generated HF datasets: \n{hf_ds}")
    num_train = int(len(hf_ds['train'])*0.9)
    num_test = int(len(hf_ds['train'])*0.9)
    #raw_iterdataset = IterableDatasetDict()
    res_ds = DatasetDict()
    res_ds['train'] = hf_ds['train'].select(range(num))    #train_test_split()
    res_ds['test'] = hf_ds['train'].select(range(num,len(hf_ds['train'])))
    #res_ds['pred'] = hf_ds['train'].select(range(num_test,len(hf_ds['train'])))
    #raw_iterdataset['train'] = hf_ds['train'].to_iterable_dataset(num_shards=len(hf_ds['train']))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/V3/{type}_token_dataset_v3"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")
    '''
if __name__ == "__main__":
    main()

 