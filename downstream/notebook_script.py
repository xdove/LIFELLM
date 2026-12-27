import gzip
import logging
logger = logging.getLogger(__name__)
logger.setLevel(20)
from datasets import load_dataset, IterableDatasetDict,load_from_disk
from Bio import SeqIO
from collections import Counter
import matplotlib.pyplot as plt
from glob import glob
import os
import gzip
def parse_vcf(vcf_path):
    """
    解析VCF文件，返回变异位点的集合（格式：CHROM:POS:REF:ALT）
    """
    variants = set()
    
    # 处理gzip压缩或普通VCF文件
    open_func = gzip.open if vcf_path.endswith('.gz') else open
    mode = 'rt' if vcf_path.endswith('.gz') else 'r'
    
    with open_func(vcf_path, mode) as vcf:
        for line in vcf:
            if line.startswith('#'):
                continue  # 跳过注释行
            fields = line.strip().split('\t')
            chrom, pos, ref, alt = fields[0], fields[1], fields[3], fields[4]
            
            # 处理多ALT情况（如ALT为A,T则拆分为两个变异）
            for alt_allele in alt.split(','):
                variant_id = f"{chrom}:{pos}:{ref}:{alt_allele}"
                variants.add(variant_id)
    
    return variants

def compare_vcf(vcf1_path, vcf2_path):
    """
    比较两个VCF文件，返回共同变异、仅v1、仅v2的变异集合
    """
    v1_variants = parse_vcf(vcf1_path)
    v2_variants = parse_vcf(vcf2_path)
    
    common = v1_variants & v2_variants  # 交集
    only_v1 = v1_variants - v2_variants  # 仅在v1
    only_v2 = v2_variants - v1_variants  # 仅在v2
    
    return common, only_v1, only_v2

def write_results(output_prefix, common, only_v1, only_v2):
    """
    将结果写入文件
    """
    with open(f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/{output_prefix}_common.txt", 'w') as f:
        f.write("\n".join(sorted(common)))
    
    with open(f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/{output_prefix}_only_v1.txt", 'w') as f:
        f.write("\n".join(sorted(only_v1)))
    
    with open(f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/{output_prefix}_only_v2.txt", 'w') as f:
        f.write("\n".join(sorted(only_v2)))
    
    # 打印统计信息
    print(f"Total variants in v1: {len(only_v1) + len(common)}")
    print(f"Total variants in v2: {len(only_v2) + len(common)}")
    print(f"Common variants: {len(common)}")
    print(f"Only in v1: {len(only_v1)}")
    print(f"Only in v2: {len(only_v2)}")

def compare_data():
    tokenized_dataset_dir1 = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427"
    tokenized_dataset_dir2 = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar0706_gnoad41_l024_tokened_vusintest_809"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir1}")
    logger.info(f"Start generate dataset for {tokenized_dataset_dir2}")
    clm_tokenized_ds1 = load_from_disk(tokenized_dataset_dir1)
    clm_tokenized_ds2 = load_from_disk(tokenized_dataset_dir2)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds1}")
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds2}")   
    train_dataset1 = clm_tokenized_ds1["train"] 
    train_dataset2 = clm_tokenized_ds2["train"]
    print(train_dataset1[0]['input_ids'])
    print(train_dataset1[0]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset1[0]['input_ner']) if x != 0), None))
    print(train_dataset1[0]['location'])
    print(train_dataset1[0]['input_ids'][train_dataset1[0]['location']])
    print(train_dataset1[0]['alt'])
    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~")

    print(train_dataset2[0]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset2[0]['input_ner']) if x != 0), None))
    print(train_dataset2[0]['location'])
    print(train_dataset2[0]['input_ids'][train_dataset2[0]['location']])
    print(train_dataset2[0]['input_ids'][next((i for i, x in enumerate(train_dataset2[0]['input_ner']) if x != 0), None)])
    print(train_dataset2[0]['alt'])


    print(train_dataset2[1]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset2[1]['input_ner']) if x != 0), None))
    print(train_dataset2[1]['location'])
    print(train_dataset2[1]['input_ids'][train_dataset2[1]['location']])
    print(train_dataset2[1]['input_ids'][next((i for i, x in enumerate(train_dataset2[1]['input_ner']) if x != 0), None)])
    print(train_dataset2[1]['alt'])


    print(train_dataset2[261]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset2[261]['input_ner']) if x != 0), None))
    print(train_dataset2[261]['location'])
    print(train_dataset2[261]['input_ids'][train_dataset2[261]['location']])
    print(train_dataset2[261]['input_ids'][next((i for i, x in enumerate(train_dataset2[261]['input_ner']) if x != 0), None)])
    print(train_dataset2[261]['alt'])

    

    print(train_dataset2[361]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset2[361]['input_ner']) if x != 0), None))
    print(train_dataset2[361]['location'])
    print(train_dataset2[361]['input_ids'][train_dataset2[361]['location']])
    print(train_dataset2[361]['input_ids'][next((i for i, x in enumerate(train_dataset2[361]['input_ner']) if x != 0), None)])
    print(train_dataset2[361]['alt'])

    print(train_dataset2[461]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset2[461]['input_ner']) if x != 0), None))
    print(train_dataset2[461]['location'])
    print(train_dataset2[461]['input_ids'][train_dataset2[461]['location']])
    print(train_dataset2[461]['input_ids'][next((i for i, x in enumerate(train_dataset2[461]['input_ner']) if x != 0), None)])
    print(train_dataset2[461]['alt'])

    print(train_dataset2[4]['input_ner'])
    print(next((i for i, x in enumerate(train_dataset2[4]['input_ner']) if x != 0), None))
    print(train_dataset2[4]['location'])
    print(train_dataset2[4]['input_ids'][train_dataset2[4]['location']])
    print(train_dataset2[4]['input_ids'][next((i for i, x in enumerate(train_dataset2[4]['input_ner']) if x != 0), None)])
    print(train_dataset2[4]['alt'])


def statistical_traindata():
    base_counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0}
    def count_bases_biopython(fasta_file):
        """
        使用Biopython统计FASTA文件中的碱基数量
        """ 

        for record in SeqIO.parse(fasta_file, "fasta"):
            sequence = str(record.seq).upper()
            counter = Counter(sequence)
            
            for base in base_counts:
                base_counts[base] += counter.get(base, 0)
        return base_counts

    print("star!!!")

    # 使用示例
    base_counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0}
    directory_CRGD = "/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/multi_species_genomes/original_urls_data/"
    fa_files = glob(os.path.join(directory_CRGD, "*.fna.gz"))
    logger.info(len(fa_files))
    for fa_file in fa_files:
        with gzip.open(fa_file, "rt") as handle:
            counts = count_bases_biopython(handle)
    logger.info(f"multi_species data : {base_counts}")

    base_counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0}
    logger.info(f"multi_species data : {base_counts}")
    directory_chr13 = "/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/T2T/ncbi_dataset/data/GCF_009914755.1/"
    fa_files = glob(os.path.join(directory_chr13, "*.fna"))
    logger.info(len(fa_files))
    for fa_file in fa_files:
        counts = count_bases_biopython(fa_file)
    logger.info(f"CHRM13 data : {base_counts}")

    base_counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0}
    logger.info(f"CHRM13 data : {base_counts}")
    directory_1000g = "/home/share/huadjyin/home/baiyong01/projects/biomlm/data/1000G/downloaded"
    fa_files = glob(os.path.join(directory_1000g, "*.fasta"))
    logger.info(len(fa_files))
    for fa_file in fa_files:
        counts = count_bases_biopython(fa_file)
    logger.info(f"1000G data : {base_counts}")

    base_counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0}
    logger.info(f"1000G data : {base_counts}")
    directory_CRGD = "/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/CRGD_T2T/CRGD_T2T"
    fa_files = glob(os.path.join(directory_CRGD, "*.fasta"))
    logger.info(len(fa_files))
    for fa_file in fa_files:
        counts = count_bases_biopython(fa_file)
    logger.info(f"CRGD data : {base_counts}")


import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

def count_nucleotides_in_file(file_path):
    """
    统计单个fasta文件中的ATCG数量
    """
    nucleotide_count = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0, 'other': 0}
    total_sequences = 0
    total_length = 0
    
    try:
        # 使用SeqIO解析fasta文件
        for record in SeqIO.parse(file_path, "fasta"):
            total_sequences += 1
            seq = str(record.seq).upper()
            total_length += len(seq)
            counter = Counter(seq)
            
            for base in nucleotide_count:
                nucleotide_count[base] += counter.get(base, 0)
            
        
        result = {
            'nucleotide_count': nucleotide_count,
            'total_sequences': total_sequences,
            'total_length': total_length,
            'file_size': os.path.getsize(file_path)
        }
        
        print(f"Processed: {os.path.basename(file_path)} "
              f"({total_sequences} sequences, {total_length:,} bp)")
        return file_path, nucleotide_count
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return file_path, None

def count_nucleotides_in_directory(directory_path, pattern="*.fasta", max_workers=8):
    """
    使用多线程统计目录下所有fasta文件中的ATCG数量
    """
    # 获取所有fasta文件
    search_pattern = os.path.join(directory_path, pattern)
    fasta_files = glob(search_pattern)
    
    if not fasta_files:
        print(f"No {pattern} files found in {directory_path}")
        return {}
    
    print(f"Found {len(fasta_files)} fasta files. Processing with {max_workers} threads...")
    
    # 使用线程池处理文件
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_file = {
            executor.submit(count_nucleotides_in_file, file_path): file_path 
            for file_path in fasta_files
        }
        
        # 收集结果
        for future in as_completed(future_to_file):
            file_path = future_to_file[future]
            try:
                file_path, counts = future.result()
                if counts:
                    results[file_path] = counts
            except Exception as e:
                print(f"Error getting result for {file_path}: {e}")
    
    return results

def print_statistics(results):
    """
    打印统计结果
    """
    total_counts = {'A': 0, 'T': 0, 'C': 0, 'G': 0, 'N': 0, 'other': 0}
    
    print("\n" + "="*80)
    print("NUCLEOTIDE COUNT STATISTICS")
    print("="*80)
    
    for file_path, counts in results.items():
        filename = os.path.basename(file_path)
        print(f"\nFile: {filename}")
        for nt, count in counts.items():
            print(f"  {nt}: {count:,}")
            total_counts[nt] += count
    
    # 打印总计
    print("\n" + "="*80)
    print("TOTAL COUNTS")
    print("="*80)
    total_all = sum(total_counts.values())
    for nt, count in total_counts.items():
        percentage = (count / total_all * 100) if total_all > 0 else 0
        print(f"{nt}: {count:,} ({percentage:.2f}%)")
    
    print(f"\nTotal nucleotides: {total_all:,}")

def main():
    # 设置路径和参数
    print("starting!!!!!")
    directory_path = "/home/share/huadjyin/home/baiyong01/projects/biomlm/data/1000G/downloaded"  # 请修改为你的实际路径
    pattern = "*.fasta"  # 可以修改为 "*.fa", "*.fna", "*.fasta.gz" 等
    max_workers = 44      # 根据你的CPU核心数调整线程数
    
    # 统计核苷酸
    results = count_nucleotides_in_directory(directory_path, pattern, max_workers)
    
    # 打印结果
    if results:
        print_statistics(results)
    else:
        print("No results to display.")

  

if __name__ == "__main__":
    #statistical_traindata()
    #vcf1_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v3.hg38_multianno250708.vcf"
    #vcf2_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf"
    #output_prefix = "comparison_result"
    #compare_data()
    #common, only_v1, only_v2 = compare_vcf(vcf1_path, vcf2_path)
    #write_results(output_prefix, common, only_v1, only_v2)
    main()
    
    