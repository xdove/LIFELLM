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
from datasets import load_dataset, DatasetDict, IterableDatasetDict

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


def main():
    # 读取VCF文件

    reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_multianno.vcf')
    fetch_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz','r',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz.tbi')
    

    length_fragment=8*1024
    data=[]
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )

    #print("start load gff file to db!")
    #gff3_file = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/hg38/Homo_sapiens.GRCh38.113.chr.gff3'
    #db = gffutils.create_db(gff3_file, dbfn='hg38.db', force=True, keep_order=True, merge_strategy='merge', sort_attribute_values=True)
    db = gffutils.FeatureDB("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/hg38.db")
    #print("end load gff file to db!!!")

    num = 0
    label = []
    logger.info(f"start Traverse the variation data!!!")
    #chroms = ['chr1']
    chroms = ['chr1','chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10','chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20','chr21','chr22','chrX','chrY','chrM']
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))

    clinvar_seq_plain_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar_ds_8x1024_truthseq.csv"
    with open(clinvar_seq_plain_file,'a+') as out_fh:
        writer = csv.writer(out_fh)
        writer.writerow(['seq','label', 'type','genename', 'CLNSIG','AF'])
        
        for chr in chroms:
            total_lenth = len(fasta_sequences[chr])
            dict_sequece ={}
            dict_sequece[chr] = list(fasta_sequences[chr].seq)
            
            list_label = ['0']*len(fasta_sequences[chr].seq)
            logger.info(f"begin process {chr} ,length of the total sequence is {len(list_label)}")
            first_index = fasta_sequences[chr].seq.index(next((c for c in fasta_sequences[chr].seq if c != 'N'), 'N'))
            variation ={}
            num_chrom = chr[3:]
            if num_chrom == 'M':
                num_chrom = 'MT'
                
            for record in reader:    
                if record.CHROM ==num_chrom and record.ALT != []:
                    #print(record.alts)
                    if 'CLNSIG' in record.INFO.keys():
                        if isinstance(record.INFO['CLNSIG'],list):
                            CLNSIG = record.INFO['CLNSIG'][0]
                        else:
                            CLNSIG = record.INFO['CLNSIG']
                    else:
                        CLNSIG = ''

                    ref = record.REF    # 参考等位基因
                    alts = record.ALT[0].value   # 变异等位基因 (元组)
                    variant_type = record.ALT[0].type   # 复杂变异类型

                    if 'GENEINFO' in record.INFO.keys():
                        gene_name = record.INFO['GENEINFO']
                    else:
                        gene_name = ''

                    if 'gnomad312_AF' in record.INFO.keys():
                        AF = record.INFO['gnomad312_AF']
                    else:
                        AF = ''
                    variation[record.POS] = [ref,alts,variant_type,CLNSIG,gene_name,AF]
                    #print(variation[record.POS])
            variat_d = {k: variation[k] for k in sorted(variation, reverse=True)}
            logger.info(f"There are {len(variat_d)} variants on {chr} ")
            # 查看前n个元素（按照插入顺序）
            #for key, value in list(variat_d.items())[:10]:
            #    print(f"{key}: {value}")
            for vi,vs in variat_d.items():
                v_label = []
                dict_sequece[chr][vi-1:vi-1+len(vs[0])] = list(vs[1])
                v_label.append("B_"+vs[2])

                if len(vs[1]) > 1:
                    for v in vs[1][1:]:
                        v_label.append("I_"+vs[2])
                list_label[vi-1:vi-1+len(vs[0])] = v_label
            str_seq =  ''.join(dict_sequece[chr][first_index:])
            str_label = ''.join(list_label[first_index:])
            #print(str_seq)
            #print(str_label)
            split_seq = split_sequence(str_seq,length_fragment)
            split_label = split_sequence(str_label,length_fragment)
            #print(len(split_seq[0]))
            #print(len(split_label[0]))

            for num_seq in range(len(split_seq)):
                ref_seq = split_seq[num_seq]
                ref_seq = clean_sequence(ref_seq)
                seq_tokenized = tokenization.tokenizer(ref_seq)['input_ids']
                label_split = [split_label[num_seq]]
                l_start = first_index+num_seq*length_fragment
                l_end= first_index+num_seq*length_fragment+length_fragment
                num_v = len(list(fetch_reader.fetch(contig=num_chrom,start=l_start,end=l_end)))
                if num_v > 0:
                    list_pos = [l_recode.pos for l_recode in fetch_reader.fetch(contig=num_chrom,start=l_start,end=l_end)]
                    try:
                        l_type =[variation[pos_index][2] for pos_index in list_pos] 
                        l_gene_name =[variation[pos_index][4] for pos_index in list_pos] 
                        l_gene_clnsig =[variation[pos_index][3] for pos_index in list_pos] 
                        l_af =[variation[pos_index][5] for pos_index in list_pos] 
                    except Exception as e:
                        logger.info(e)

                else:
                    list_pos =[]
                    l_type=[]
                    l_gene_name=[]
                    l_gene_clnsig =[]
                    l_af=[]
                if num_v ==0:
                    logger.info(f"There was no mutation in the {num_seq} fragment of chromosome {chr}")        
                writer.writerow([seq_tokenized,label_split,l_type,l_gene_name,l_gene_clnsig,l_af])
                num +=1
    logger.info(f"total number of generate variant data is :{num}")
    logger.info("start generate the Clinvar anno dataset!!")
    hf_ds = load_dataset("csv", 
        delimiter=",",
        name="Clinvar_annotation_seq_dataset",  
        trust_remote_code=True, 
        data_files={
            "train": clinvar_seq_plain_file,
        },
        num_proc=10,
    )
    logger.info(f"Generated HF datasets: \n{hf_ds}")
    num_train = int(len(hf_ds['train'])*0.8)
    num_test = int(len(hf_ds['train'])*0.9)
    #raw_iterdataset = IterableDatasetDict()
    res_ds = DatasetDict()
    res_ds['train'] = hf_ds['train'].select(range(num_train))    #train_test_split()
    res_ds['test'] = hf_ds['train'].select(range(num_train,num_test))
    res_ds['pred'] = hf_ds['train'].select(range(num_test,len(hf_ds['train'])))
    #raw_iterdataset['train'] = hf_ds['train'].to_iterable_dataset(num_shards=len(hf_ds['train']))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_ds_truth_{length_fragment}"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")


if __name__ == "__main__":
    main()

 