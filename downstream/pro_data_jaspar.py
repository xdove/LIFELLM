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
import glob
import tempfile
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import sqlite3
from collections import defaultdict
import requests
from pathlib import Path
import gzip
import json
import time
from collections import defaultdict
import pickle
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

def reverse_complement(sequence: str) -> str:
        """反向互补序列"""
        complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'N': 'N',
                     'a': 't', 't': 'a', 'c': 'g', 'g': 'c', 'n': 'n'}
        return ''.join(complement.get(base, 'N') for base in reversed(sequence))

from itertools import islice

def split_sequence(sequence, chunk_size):
    """将序列分成指定长度的片段"""
    return [sequence[i:i + chunk_size] for i in range(0, len(sequence), chunk_size)]

def parse_matrix_data(matrix_data: Dict) -> Dict:
    """解析矩阵数据并计算PFM、PPM、PWM"""
    try:
        # 基本信息
        motif_id = matrix_data.get('matrix_id', '')
        name = matrix_data.get('name', '')
        #family = matrix_data.get('family', [''])[0]
        #tf_class = matrix_data.get('class', [''])[0]
        species = matrix_data.get('species', [''])[0]
        uniprot_ids = matrix_data.get('uniprot_ids', [])
        tax_group = matrix_data.get('tax_group', '')
        
        # 提取PFM矩阵
        pfm_dict = matrix_data.get('pfm', {})
        bases = ['A', 'C', 'G', 'T']
        
        # 确保所有碱基都有数据
        matrix_length = len(next(iter(pfm_dict.values()))) if pfm_dict else 0
        filled_pfm = {}
        
        for base in bases:
            if base in pfm_dict:
                filled_pfm[base] = pfm_dict[base]
            else:
                filled_pfm[base] = [0] * matrix_length
        
        # 转换为numpy数组
        pfm_matrix = np.array([filled_pfm['A'], filled_pfm['C'], 
                                filled_pfm['G'], filled_pfm['T']])
        
        # 计算PPM（位置概率矩阵）- 添加伪计数
        #ppm_matrix = self._pfm_to_ppm(pfm_matrix)
        
        # 计算PWM（位置权重矩阵）
        #pwm_matrix = self._ppm_to_pwm(ppm_matrix)
        
        # 计算共识序列和信息含量
        #consensus = self._get_consensus_sequence(ppm_matrix)
        #information_content = self._calculate_information_content(ppm_matrix)
        
        return {
            'motif_id': motif_id,
            'name': name,
            #'family': family,
            #'class': tf_class,
            'species': species,
            'uniprot_ids': uniprot_ids,
            'tax_group': tax_group,
            'length': pfm_matrix.shape[1],
            'pfm_matrix': pfm_matrix,    # 位置频率矩阵
            #'ppm_matrix': ppm_matrix,    # 位置概率矩阵
            #'pwm_matrix': pwm_matrix,    # 位置权重矩阵
            #'consensus_sequence': consensus,
            #'information_content': information_content,
            #'max_scores': self._calculate_max_scores(pwm_matrix),
            #'min_scores': self._calculate_min_scores(pwm_matrix)
        }
        
    except Exception as e:
        logger.error(f"解析矩阵数据失败: {e}")
        return {}

def extract_all_matrices(all_matrices: Dict) -> pd.DataFrame:
    """提取所有矩阵数据到DataFrame"""
    records = []
    
    for motif_id, matrix_data in all_matrices.items():
        parsed = parse_matrix_data(matrix_data)
        if parsed:
            records.append(parsed)
    
    return pd.DataFrame(records)   

chroms = ['chr1','chr2','chr3','chr4','chr5','chr6','chr7','chr8','chr9','chr10','chr11','chr12','chr13','chr14','chr15','chr16','chr17','chr18','chr19','chr20','chr21','chr22','chrX','chrY','chrM']

def generat_dataseet_jaspar():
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
        sequence_length = 1024
        bed_files = glob.glob("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/jaspar/bed/*.bed")
        data_file = Path("jaspar_human/all_human_matrices.pkl.gz")
        if data_file.exists():
            with gzip.open(data_file, 'rb') as f:
                all_matrices = pickle.load(f)
            df = extract_all_matrices(all_matrices)
        for index, row in df.iterrows():
            print(row['motif_id'])
            bed_file = os.path.join("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/jaspar/bed/", row['motif_id']+".bed")
            print(bed_file)
            if not os.path.exists(bed_file):
                continue
            logger.info(f"处理文件: {bed_file}")
            motif_name = row['motif_id'] #bed_file.split('/')[-1].split('.')[0]+'.'+bed_file.split('/')[-1].split('.')[1]

            with open(bed_file, 'r') as infile:
                for line_num, line in enumerate(infile, 1):
                    if line.startswith(('#', 'track', 'browser')):
                        continue
                    
                    parts = line.strip().split('\t')
                    if len(parts) < 3:
                        continue
                    
                    # 转换BED到GFF
                    chrom = parts[0]
                    start = int(parts[1]) + 1
                    end = int(parts[2])
                    if chrom not in chroms:
                        continue
                    ref_seq = fasta_sequences[chrom].seq
                    mtf_seq = ref_seq[start:end]
                    mtf_seq = clean_sequence(mtf_seq)
                    mtf_seq = tokenization.tokenizer(mtf_seq)['input_ids']
                    if len(parts) > 4 and parts[4] != '.':
                        score = parts[4]
                    
                    strand = parts[5] if len(parts) > 5 and parts[5] in ['+', '-'] else '.'
                    

                   
                    motif_length = end - start
                    half_length = sequence_length // 2
                    
                    # 计算中心位置
                    motif_center = start + (motif_length // 2)
                    
                    # 计算提取区域的起始和结束
                    extract_start = max(0, motif_center - half_length)
                    extract_end = extract_start + sequence_length
                    
                    try:
                        # 提取序列
                        sequence_region = ref_seq[extract_start:extract_end]
                        sequence = clean_sequence(sequence_region)
                        
                        
                        # 计算motif在提取序列中的位置
                        motif_in_extracted_start = start - extract_start
                        motif_in_extracted_end = end - extract_start
                        
                        # 创建标签数组
                        labels = np.zeros(sequence_length, dtype=np.int8)
                        
                        # 设置motif位置的标签为1
                        motif_start_idx = max(0, motif_in_extracted_start)
                        motif_end_idx = min(sequence_length, motif_in_extracted_end)
                        
                        if motif_start_idx < motif_end_idx:
                            labels[motif_start_idx:motif_end_idx] = 1
                        
                        # 如果是负链，需要反向互补序列和反转标签
                        if strand == '-':
                            sequence = reverse_complement(sequence)
                            labels = labels[::-1]
                    except Exception as e:
                        logger.error(f"提取序列时出错: {chrom}:{start}-{end}: {e}")
                    seq_tokenized = tokenization.tokenizer(sequence)['input_ids']

                    pfm_matrix = np.array(row['pfm_matrix'])
                    ppm_matrix = pfm_matrix / np.sum(pfm_matrix, axis=0, keepdims=True)
                    background = np.array([0.25, 0.25, 0.25, 0.25])
                    pwm_matrix = np.log2((ppm_matrix + 1e-6) / background[:, None])

                    '''
                    if not df[df['motif_id'] == motif_name]['pfm_matrix'].empty:
                        pfm_matrix =  np.array(df[df['motif_id'] == motif_name]['pfm_matrix'])
                        pfm_matrix = pfm_matrix[0]
                        ppm_matrix = pfm_matrix / np.sum(pfm_matrix, axis=0, keepdims=True)
                        background = np.array([0.25, 0.25, 0.25, 0.25])
                        pwm_matrix = np.log2((ppm_matrix + 1e-6) / background[:, None])
                        pwm_matrix = pwm_matrix.T
                    else:   
                        url = f"http://jaspar.genereg.net/api/v1/matrix/{motif_name}/"
                        params = {"format": 'json'}  
                        try:
                            logger.info(f"查询motif: {motif_name}")
                            response = requests.get(url, params=params, timeout=90)
                            response.raise_for_status()
                            
                            if params["format"] == "json":
                                result = response.json()
                            else:
                                result =  response.text
                                
                        except requests.exceptions.HTTPError as e:
                            logger.error(f"HTTP错误: {e}")
                            if response.status_code == 404:
                                logger.error(f"Motif {motif_name} 不存在")
                            return None
                        except Exception as e:
                            logger.error(f"查询失败: {e}")
                            return None
                        
                        pfm = result.get('pfm', {})

                        bases = ['A', 'C', 'G', 'T']
                        matrix_dict = {}
                        
                        for base in bases:
                            if base in pfm:
                                matrix_dict[base] = pfm[base]
                            else:
                                # 如果某个碱基缺失，填充0
                                matrix_length = len(next(iter(pfm.values()))) if pfm else 0
                                matrix_dict[base] = [0] * matrix_length
                        
                        # 转换为numpy数组
                        pfm_matrix = np.array([matrix_dict['A'], matrix_dict['C'], 
                                            matrix_dict['G'], matrix_dict['T']])
                    
                        # 计算PPM（位置概率矩阵）
                        ppm_matrix = pfm_matrix / np.sum(pfm_matrix, axis=0, keepdims=True)
                        
                        # 计算PWM（位置权重矩阵）
                        background = np.array([0.25, 0.25, 0.25, 0.25])
                        pwm_matrix = np.log2((ppm_matrix + 1e-6) / background[:, None])
                        pwm_matrix = pwm_matrix.T
                    #print(pwm_matrix)
                        '''
                    if len(sequence) ==1024 and len(labels) == 1024:                                                     
                        yield {"input_ids": seq_tokenized,  "mtf_labels": labels,"chr":chrom,"start":start,"end":end,"motif_ids":mtf_seq,"motif_name":motif_name,"pfm_matrix":pfm_matrix,"ppm_matrix":ppm_matrix,"pwm_matrix":pwm_matrix}
                    else:
                        logger.info(f'len(get_seq) is : {len(sequence)}')
                        logger.info(f'len(motif) == 1024 is : {len(labels)}')
    
    hf_train_ds = Dataset.from_generator(generate_datas_train)                
    logger.info(f"Generated HF train datasets: \n{hf_train_ds}")
    hf_train_ds = hf_train_ds.shuffle()
    res_ds = DatasetDict()
    res_ds['train'] = hf_train_ds
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Jaspar"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")





class JasparGFFDatabase:
    def __init__(self, db_path: str = "jaspar_motifs_919.db"):
        self.db_path = db_path
        self.db = None
        self._initialize_database()
    
    def _initialize_database(self):
        """初始化gffutils数据库"""
        if os.path.exists(self.db_path):
            try:
                self.db = gffutils.FeatureDB(self.db_path)
                logger.info(f"已加载现有数据库: {self.db_path}")
            except Exception as e:
                logger.warning(f"加载数据库失败，将创建新数据库: {e}")
                self._create_new_database()
        else:
            self._create_new_database()
    
    def _create_new_database(self):
        """创建新的空数据库"""
        # 创建空的GFF文件来初始化数据库
        with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as tmp:
            tmp.write("##gff-version 3\n")
            tmp.write("chr1\tJASPAR\tmotif\t1\t100\t.\t+\t.\tID=temp;Name=temp\n")
            tmp_path = tmp.name
        
        try:
            # 创建数据库
            self.db = gffutils.create_db(
                tmp_path,
                dbfn=self.db_path,
                force=True,
                keep_order=True,
                merge_strategy='merge',
                sort_attribute_values=True,
                disable_infer_genes=True,
                disable_infer_transcripts=True
            )
            logger.info(f"创建新数据库: {self.db_path}")
            
            # 删除临时记录
            self._clean_temp_records()
            
        finally:
            os.unlink(tmp_path)
    
    def _clean_temp_records(self):
        """清理临时记录"""
        try:
            # 使用SQLite连接直接删除临时记录
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM features WHERE attributes LIKE '%temp%'")
            conn.commit()
            conn.close()
            logger.info("已清理临时记录")
        except Exception as e:
            logger.warning(f"清理临时记录时出错: {e}")

    def bed_to_gff(self, bed_file: str, source: str = "JASPAR") -> str:
        """将BED文件转换为GFF格式并保存到临时文件"""
        with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
            fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
        
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.gff', delete=False) as tmp:
                tmp.write("##gff-version 3\n")
                motif_id = bed_file.split('/')[-1].split('.')[0]
                with open(bed_file, 'r') as f:
                    for line_num, line in enumerate(f, 1):
                        if line.startswith(('#', 'track', 'browser')):
                            continue
                        
                        parts = line.strip().split('\t')
                        if len(parts) < 3:
                            continue
                        
                        # 解析BED字段
                        chrom = parts[0]
                        start = int(parts[1]) + 1  # BED是0-based, GFF是1-based
                        end = int(parts[2])
                        ref_seq = fasta_sequences[chrom].seq
                        seq = ref_seq[start:end]
                        # 构建属性字段
                        attributes = []
                        
                        
                        attributes.append(f"ID={motif_id}_{chrom}_{start}_{end}")
                        attributes.append(f"Name={motif_id}")

                        
                        if len(parts) > 4 and parts[4] != '.':
                            score = float(parts[4])
                            attributes.append(f"score={score}")
                        
                        if len(parts) > 5 and parts[5] in ['+', '-']:
                            strand = parts[5]
                        else:
                            strand = '.'
                        
                        if len(parts) > 6 and parts[6] != '.':
                            p_value = float(parts[6])
                            attributes.append(f"p_value={p_value}")
                        
                        if len(parts) > 7 and parts[7] != '.':
                            q_value = float(parts[7])
                            attributes.append(f"q_value={q_value}")
                        

                        sequence = seq
                        attributes.append(f"sequence={sequence}")
                        
                        attributes.append(f"source_file={os.path.basename(bed_file)}")
                        
                        # 构建GFF行
                        gff_line = f"{chrom}\t{source}\tmotif\t{start}\t{end}\t.\t{strand}\t.\t{';'.join(attributes)}"
                        tmp.write(gff_line + '\n')
                
                return tmp.name
                
        except Exception as e:
            logger.error(f"转换BED文件 {bed_file} 时出错: {e}")
            return None

    def import_bed_files(self, bed_files: List[str]):
        """批量导入BED文件到gffutils数据库 - 修正版本"""
        total_imported = 0
        
        for bed_file in bed_files:
            if not os.path.exists(bed_file):
                logger.warning(f"文件不存在: {bed_file}")
                continue
            
            logger.info(f"处理文件: {bed_file}")
            
            # 转换为GFF格式
            gff_file = self.bed_to_gff(bed_file)
            if not gff_file:
                continue
            
            try:
                # 重新创建数据库以包含新数据
                self._merge_into_database(gff_file)
                
                # 统计导入的记录数
                with open(gff_file, 'r') as f:
                    line_count = sum(1 for line in f if not line.startswith('#'))
                total_imported += line_count - 1  # 减去header行
                
                logger.info(f"完成导入 {bed_file}, 新增 {line_count - 1} 条记录")
                
            except Exception as e:
                logger.error(f"导入文件 {bed_file} 时出错: {e}")
            finally:
                os.unlink(gff_file)
        
        logger.info(f"导入完成！总共导入 {total_imported} 条记录")
        self._create_indexes()

    def _merge_into_database(self, gff_file: str):
        """将GFF文件合并到现有数据库"""
        try:
            # 创建临时数据库
            temp_db_path = self.db_path + ".temp"
            
            # 合并现有数据库和新数据
            if os.path.exists(self.db_path):
                # 使用gffutils的合并功能
                db = gffutils.create_db(
                    gff_file,
                    dbfn=temp_db_path,
                    force=True,
                    keep_order=True,
                    merge_strategy='merge',
                    sort_attribute_values=True,
                    disable_infer_genes=True,
                    disable_infer_transcripts=True
                )
                
                # 现在将现有数据库的内容复制到临时数据库
                self._copy_database_contents(self.db_path, temp_db_path)
                
                # 替换数据库文件
                os.replace(temp_db_path, self.db_path)
                
            else:
                # 直接创建新数据库
                db = gffutils.create_db(
                    gff_file,
                    dbfn=self.db_path,
                    force=True,
                    keep_order=True,
                    merge_strategy='merge',
                    sort_attribute_values=True,
                    disable_infer_genes=True,
                    disable_infer_transcripts=True
                )
            
            # 重新加载数据库
            self.db = gffutils.FeatureDB(self.db_path)
            
        except Exception as e:
            logger.error(f"合并数据库时出错: {e}")
            if os.path.exists(temp_db_path):
                os.unlink(temp_db_path)

    def _copy_database_contents(self, source_db: str, target_db: str):
        """使用SQLite复制数据库内容"""
        try:
            # 使用SQLite的ATTACH DATABASE功能
            source_conn = sqlite3.connect(source_db)
            target_conn = sqlite3.connect(target_db)
            
            # 附加源数据库
            target_conn.execute(f"ATTACH DATABASE '{source_db}' AS source")
            
            # 复制数据
            target_conn.execute("INSERT INTO features SELECT * FROM source.features")
            target_conn.execute("INSERT INTO relations SELECT * FROM source.relations")
            
            # 提交并关闭
            target_conn.commit()
            target_conn.execute("DETACH DATABASE source")
            source_conn.close()
            target_conn.close()
            
        except Exception as e:
            logger.error(f"复制数据库内容时出错: {e}")

    def import_bed_files_simple(self, bed_files: List[str]):
        """简单的BED文件导入方法 - 一次性创建数据库"""
        # 创建合并的GFF文件
        merged_gff = self.db_path + ".merged.gff"
        with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
            fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
        with open(merged_gff, 'w') as outfile:
            outfile.write("##gff-version 3\n")
            
            for bed_file in bed_files:
                if not os.path.exists(bed_file):
                    continue
                
                logger.info(f"处理文件: {bed_file}")
                motif_id = bed_file.split('/')[-1].split('.')[0]

                with open(bed_file, 'r') as infile:
                    for line_num, line in enumerate(infile, 1):
                        if line.startswith(('#', 'track', 'browser')):
                            continue
                        
                        parts = line.strip().split('\t')
                        if len(parts) < 3:
                            continue
                        
                        # 转换BED到GFF
                        chrom = parts[0]
                        start = int(parts[1]) + 1
                        end = int(parts[2])
                        if chrom not in chroms:
                            continue
                        ref_seq = fasta_sequences[chrom].seq
                        seq = ref_seq[start:end]
                        seq = clean_sequence(seq)
                        attributes = []

                        attributes.append(f"ID={motif_id}_{chrom}_{start}_{end}")
                        attributes.append(f"Name={motif_id}")
                        
                        if len(parts) > 4 and parts[4] != '.':
                            attributes.append(f"score={parts[4]}")
                        
                        strand = parts[5] if len(parts) > 5 and parts[5] in ['+', '-'] else '.'
                        
                        
                        attributes.append(f"sequence={seq}")
                        
                        attributes.append(f"source_file={os.path.basename(bed_file)}")
                        
                        gff_line = f"{chrom}\tJASPAR\tmotif\t{start}\t{end}\t.\t{strand}\t.\t{';'.join(attributes)}\n"
                        outfile.write(gff_line)
        
        # 创建数据库
        try:
            self.db = gffutils.create_db(
                merged_gff,
                dbfn=self.db_path,
                force=True,
                keep_order=True,
                merge_strategy='merge',
                sort_attribute_values=True,
                disable_infer_genes=True,
                disable_infer_transcripts=True
            )
            logger.info(f"数据库创建完成: {self.db_path}")
            
        finally:
            os.unlink(merged_gff)

    def _create_indexes(self):
        """创建数据库索引"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_chrom_start_end 
            ON features (seqid, start, end)
            ''')
            
            cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_motif_name 
            ON features (attributes)
            ''')
            
            conn.commit()
            conn.close()
            
            logger.info("数据库索引创建完成")
            
        except Exception as e:
            logger.error(f"创建索引时出错: {e}")

    # 查询方法保持不变
    def query_region(self, chrom: str, start: int, end: int, 
                    min_score: float = None, strand: str = None) -> List[gffutils.Feature]:
        """查询特定基因组区域"""
        try:
            region = f"{chrom}:{start}-{end}"
            features = list(self.db.region(region, featuretype='motif'))
            
            filtered_features = []
            for feature in features:
                if min_score is not None:
                    score_str = feature.attributes.get('score', ['0'])[0]
                    try:
                        if float(score_str) < min_score:
                            continue
                    except ValueError:
                        continue
                
                if strand is not None and feature.strand != strand:
                    continue
                
                filtered_features.append(feature)
            
            return filtered_features
            
        except Exception as e:
            logger.error(f"区域查询出错: {e}")
            return []

    def query_by_motif_name(self, motif_name: str, chrom: str = None, 
                          limit: int = 1000) -> List[gffutils.Feature]:
        """按motif名称查询"""
        try:
            features = []
            for feature in self.db.features_of_type('motif'):
                if feature.attributes.get('Name', [''])[0] == motif_name:
                    if chrom is None or feature.seqid == chrom:
                        features.append(feature)
                        if len(features) >= limit:
                            break
            return features
            
        except Exception as e:
            logger.error(f"Motif名称查询出错: {e}")
            return []

# 使用示例
def main():
    # 初始化数据库
    db = JasparGFFDatabase("jaspar_motifs_gff.db")
    
    # 查找所有BED文件
    bed_files = glob.glob("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/jaspar/bed/*.bed")  #+ glob.glob("jaspar_bed_files/*.bed.gz")
    
    if not bed_files:
        logger.warning("没有找到BED文件")
        return
    
    # 使用简单方法导入文件
    logger.info(f"找到 {len(bed_files)} 个BED文件，开始导入...")
    db.import_bed_files_simple(bed_files)
    
    # 示例查询
    print("查询chr1:1000000-1005000区域的motif:")
    results = db.query_region("chr1", 1000000, 1005000)
    print(f"找到 {len(results)} 个motif")
    
    for feature in results[:3]:
        name = feature.attributes.get('Name', ['unknown'])[0]
        print(f"  {name}: {feature.seqid}:{feature.start}-{feature.end}")

if __name__ == "__main__":
    #main()
    generat_dataseet_jaspar()