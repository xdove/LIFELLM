from vcfpy import Reader, Writer
import pysam
from Bio import SeqIO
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

def process_vcf_and_fasta(vcf_file, fasta_file, output_file, chunk_size=8*1024):
    # 打开VCF文件
    vcf = pysam.VariantFile(vcf_file)
    
    # 打开参考基因组文件
    fasta = pysam.FastaFile(fasta_file)
    
    # 创建一个字典来存储每个染色体的序列
    chromosome_sequences = {}

    # 遍历VCF文件中的每个变异
    for record in vcf:
        chrom = ''.join(['chr',record.chrom])
        pos = record.pos
        ref = record.ref
        alts = record.alts
        
        # 如果染色体不在字典中，初始化该染色体的序列
        if chrom not in chromosome_sequences:
            chromosome_sequences[chrom] = list(fasta.fetch(chrom))
        #print(chromosome_sequences['chr1'])
        
        # 根据变异信息修改序列
        if alts is not None:
            for alt in alts:
                # 将参考碱基替换为变异碱基
                chromosome_sequences[chrom][pos-1:pos-1+len(ref)] = list(alt)
        else:
            print(f"{pos}in{chrom} have a avarit but alts is None")
    
    # 将字典中的序列转换为字符串
    for chrom in chromosome_sequences:
        chromosome_sequences[chrom] = ''.join(chromosome_sequences[chrom])
    
    # 除去序列中的'N'
    for chrom in chromosome_sequences:
        chromosome_sequences[chrom] = chromosome_sequences[chrom].replace('N', '')
    
    # 将序列分成指定长度的片段
    with open(output_file, 'w') as outfile:
        for chrom, sequence in chromosome_sequences.items():
            chunks = split_sequence(sequence, chunk_size)
            for i, chunk in enumerate(chunks):
                outfile.write(f">{chrom}_chunk_{i+1}\n{chunk}\n")

def main():
    vcf_file = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/T2T/clinvar_20241230.vcf'
    fasta_file = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa'
    output_file = 'output_sequences.fasta'

    process_vcf_and_fasta(vcf_file, fasta_file, output_file)






'''
def main():
    # 读取VCF文件

    reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/T2T/clinvar_20241230.vcf')
    vcf_reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz','r',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar/clinvar_20250217.vcf.gz.tbi')
    #writer = Writer.from_path('modified_example.vcf', reader)
    #prog = re.compile(r"cluster(\d*_\w*)")
    print(list(vcf_reader.header.info))
    length_fragment=8*1024
    data=[]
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
    
    #print(fasta_sequences['chr1'].seq[10000])
    #print(fasta_sequences['chr1'].seq[10000:10003])
    num = 0
    label = []
    logger.info(f"start Traverse the variation data!!!")
    chrom = ['chr1','chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10','chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20','chr21','chr22','chrX','chrY','chrM']
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))
    
    num = 0
    clinvar_seq_plain_file = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar_dataset_8x1024_20250303.csv"
    with open(clinvar_seq_plain_file,'a+') as out_fh:
        writer = csv.writer(out_fh)
        writer.writerow(['seq','label', 'alt','ref', 'CLNSIG'])
        
        for chr in chrom:
            total_lenth = len(fasta_sequences[chr])
            first_index = fasta_sequences[chr].seq.index(next((c for c in fasta_sequences[chr].seq if c != 'N'), 'N'))
            num_zone = (total_lenth-first_index)//length_fragment
            print(chr)
            for zone in range(num_zone):
                print(zone)
                start_point = zone * length_fragment+first_index
                ref_seq = fasta_sequences[chr].seq[start_point:start_point+length_fragment]
                #print(ref_seq)
                #seq_index = range(len(ref_seq))
                #print(seq_index )
                num_chrom = chr[3:]
                distance = 0
                rec_pos =[]
                rec_alt = []
                rec_ref = []
                rec_clngis = []
                if len(list(vcf_reader.fetch(contig=num_chrom,start=zone * length_fragment, end=(zone + 1) * length_fragment))) != 0:
                    for record in vcf_reader.fetch(contig=num_chrom,start=start_point, end=start_point+length_fragment):  # 使用contig=num_chrom来指定染色体编号为1的变异
                        print(reader)
                        if record.alts is not None:
                            #print(record.alts)
                            position = record.pos-start_point
                            distance += (len(record.alts[0]) - len(record.ref))
                            #print(ref_seq[record.pos-start_point-1:record.pos-start_point-1+len(record.ref)])
                            ref_seq = f"{ref_seq[:position+distance]}{record.alts[0]}{ref_seq[position+distance+len(record.ref):]}"
                            #if len(record.alts[0]) - len(record.ref) !=0:
                            #   for pos in range(position+1,len(seq_index)):
                            #       seq_index[pos] += distance
                            label[0:position+distance] = [0] * (position+distance)
                            label[position+distance:position+distance+len(record.alts[0])] = [1] * len(record.alts[0])
                            label[position+distance+len(record.alts[0]):len(ref_seq)] = [0] * (len(ref_seq)-len(label))
                            rec_pos.append(position+distance)
                            rec_ref.append(record.ref)
                            rec_alt.append(record.alts[0])
                            #print(record.info.keys())
                            #print(ref_seq[record.pos-start_point:record.pos-start_point+len(record.alts[0])])
                            if 'CLNSIG' in record.info.keys():
                                if isinstance(record.info['CLNSIG'],list):
                                    CLNSIG = record.info['CLNSIG'][0]
                                else:
                                    CLNSIG = record.info['CLNSIG']
                            else:
                                CLNSIG = ''
                            rec_clngis.append(CLNSIG)
                            print(sdd)
                    logging.info(f"genarate one fragment length is {len(ref_seq)},label's length is { {len(label)}}")
                    ref_seq = clean_sequence(ref_seq)
                    seq_tokenized = tokenization.tokenizer(ref_seq)['input_ids']
                    num += 1
                    writer.writerow([seq_tokenized,label,rec_pos,rec_ref,rec_alt,CLNSIG])
    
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
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_token_dataset_{length_fragment}"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")



    '''                

'''
    #print(fasta_sequences)
    print(sof)
    with open('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar_variant_dataset_all_8*1024_20250227.csv','a+') as out_fh:
        writer = csv.writer(out_fh)
        writer.writerow(['variantseq','label', 'varianttype', 'CLNSIG'])
        for record in reader:
            # 遍历记录
            #print(record)
            #print(reader['INFO'].split(';')[1])
            #print(record.CHROM)
            if 'NT_' in record.CHROM or 'NW_' in record.CHROM:
                logger.info(f"Found a mutation that wasn't in the chromosomes or mitochondria {record.CHROM}")
                continue
            elif record.CHROM != 'MT':
                chrom = 'chr'+record.CHROM
            else:
                chrom = 'chr'+'M'
            total_len = len(fasta_sequences[chrom].seq)
            #print(total_len)
            label = []
            #print(record.ALT[0].value)
            #if record.POS > (n*1024-len(record.ALT[0].value))//2 and record.POS + (n*1024-len(record.ALT[0].value))//2 <= total_len:
            try:
                if (n*1024-len(record.ALT[0].value))%2 == 0:
                    start_seq = int(record.POS - (n*1024-len(record.ALT[0].value))/2)
                    end_seq = int(record.POS + len(record.REF) + (n*1024-len(record.ALT[0].value))/2)
                    #label[a]=0 for a in range((8*1024-len(record.ALT[0].value))/2)
                    num_frontSeq=int((n*1024-len(record.ALT[0].value))/2)
                    label[0:num_frontSeq] = [0] * num_frontSeq
                    label[num_frontSeq:num_frontSeq+len(record.ALT[0].value)] = [1] * len(record.ALT[0].value)
                    label[num_frontSeq+len(record.ALT[0].value):n*1028] = [0] * num_frontSeq
                else:
                    start_seq = record.POS - (n*1024-len(record.ALT[0].value))//2 - 1
                    end_seq = record.POS + len(record.REF) + (n*1024-len(record.ALT[0].value))//2
                    num_frontSeq = (n*1024-len(record.ALT[0].value))//2
                    label[0:num_frontSeq+1] = [0] * (num_frontSeq + 1)
                    label[num_frontSeq+1:num_frontSeq+1+len(record.ALT[0].value)] = [1] * len(record.ALT[0].value)
                    label[num_frontSeq+1+len(record.ALT[0].value):n*1024] = [0] * num_frontSeq
                #print(len(fasta_sequences[chrom].seq[start_seq:record.POS]))
                #print(len(fasta_sequences[chrom].seq[record.POS+len(record.REF):end_seq]))
                seq_combine = fasta_sequences[chrom].seq[start_seq:record.POS] + record.ALT[0].value + fasta_sequences[chrom].seq[record.POS+len(record.REF):end_seq]
                seq_combine = clean_sequence(seq_combine)
                seq_combine = tokenization.tokenizer(seq_combine)['input_ids']
                #logger.info(seq_combine)
                if isinstance(record.INFO['CLNSIG'],list):
                    CLNSIG = record.INFO['CLNSIG'][0]
                else:
                    CLNSIG = record.INFO['CLNSIG']
                num += 1
                writer.writerow([seq_combine,label,record.ALT[0].type,CLNSIG])
            except Exception as e:
                logger.info(f"An error occurred: {e}")
                continue
            #writer.writerow([seq_combine,label,record.ALT[0].type,CLNSIG])
        logger.info(f"total number of generate variant data is :{num}")
        
        logger.info(f"Having finished writing the data to the hard disk, the next step is to generate the data set")
        raw_seq_plain_file_name_for_train = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/clinvar_variant_dataset_all_8*1024_20250222.csv"
    ''' 
if __name__ == "__main__":
    main()

 