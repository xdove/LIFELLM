from itertools import islice
import pysam
import pandas as pd
from pandas import read_parquet
import sys
from datasets import load_dataset, DatasetDict, IterableDatasetDict,load_from_disk,concatenate_datasets,Features, Value, Sequence,Dataset
sys.path.append('..')
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
import logging
import gc
import numpy as np
import ast
logger = logging.getLogger(__name__)
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
logger.setLevel(20)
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
                print(type(chromosome_sequences[chrom][pos-5:pos+4+len(ref)]))
                chromosome_sequences[chrom][pos-1:pos-1+len(ref)] = list(alt)
                print(len(chromosome_sequences[chrom]))
                break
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
FU_LABEL_DICT = {'gene': 0,'transcript': 1, 'exon': 2, 'CDS': 3, 'start_codon': 4, 'stop_codon': 5, 'five_prime_UTR': 6, 'three_prime_UTR': 7, 'promoter': 8, 'enhancer': 9, 'silencer': 10}
VARIAT_DICT = {'0':0,'B_SNV':1,'I_SNV':2,'B_DEL':3,'I_DEL':4,'B_INDEL':5,'I_INDEL':6,'B_INS':7,'I_INS':8,'B_MNV':9,'I_MNV':10}
def main():
    type = 'clinver'
    length_fragment = 1024*1024
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = length_fragment,
        add_bos_token = False,
        add_eos_token = False,
    ))
    genecode_file ='/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/gencode_seq_token_v3.csv'
    promoter_file ='/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/promoter_seq_token_v3.csv'
    enhancer_file='/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/enhancer_seq_token_v3.csv'
    silencer_file='/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/CSV/silencer_seq_token_v3.csv'

    features = Features({
    "seq": Value("string"),
    "label":Value("string"),
    "chr": Value("string"),
    "start": Value("int64"),
    "end": Value("int64"),
    "seq_id": Value("string"),
    "strand": Value("string"),
    "gene_name": Value("string"),
    "gene_type": Value("string")   # 列表类型
    })
    silencer = load_dataset("csv", 
        delimiter=",",
        name="Clinvar_annotation_seq_dataset",  
        trust_remote_code=True, 
        data_files={
            "train": silencer_file,
        },
        features=features,
        num_proc=10,
    )
    silencer['test'] =  silencer['train'].filter(lambda x: x["chr"] == "chr21")
    silencer['train'] =  silencer['train'].filter(lambda x: x["chr"] != "chr21")
    enhancer = load_dataset("csv", 
        delimiter=",",
        name="Clinvar_annotation_seq_dataset",  
        trust_remote_code=True, 
        data_files={
            "train":  enhancer_file,
        },
        features=features,
        num_proc=10,
    )
    enhancer['test'] =   enhancer['train'].select(range(63283,len(enhancer['train'])))
    enhancer['train'] =   enhancer['train'].select(range(63283))
    promoter = load_dataset("csv", 
        delimiter=",",
        name="Clinvar_annotation_seq_dataset",  
        trust_remote_code=True, 
        data_files={
            "train": promoter_file,
        },
        features=features,
        num_proc=10,
    )
    promoter['test'] =   promoter['train'].select(range(209909,len(promoter['train'])))
    promoter['train'] =   promoter['train'].select(range(209909))
    genecode = load_dataset("csv", 
        delimiter=",",
        name="Clinvar_annotation_seq_dataset",  
        trust_remote_code=True, 
        data_files={
            "train": genecode_file,
        },
        features=features,
        num_proc=10,
    )
    genecode['test'] =  genecode['train'].filter(lambda x: x["chr"] == "chr21")
    genecode['train'] =  genecode['train'].filter(lambda x: x["chr"] != "chr21")
    
    feature = Features({
    "input_ids": Sequence(Value("int32")),
    "attention_mask": Sequence(Value("int32")),
    "label":Value("int32"),
    #"chr": Value("string")
    #"start": Value("int64"),
    #"end": Value("int64"),
    #"seq_id": Value("string"),
    #"strand": Value("string"),
    #"gene_name": Value("string"),
    #"gene_type": Value("string")   # 列表类型
    })
    combines_ds = DatasetDict()
    for ds in [promoter,silencer,enhancer,genecode]:
        logger.info(f"start process: {ds}")
        #silencer_data = {'input_ids':[],'attention_mask':[],'label':[],'chr':[],'start':[],'end':[],'seq_id':[],'strand':[],'gene_name':[],'gene_type':[]}
        silencer_data = {'input_ids':[],'attention_mask':[],'label':[]}
        test_data = {'input_ids':[],'attention_mask':[],'label':[]}
        for data_set in ds['train']:
            if data_set['label'] != 'stop_codon_redefined_as_selenocysteine':
                tokenized_seq = tokenization.tokenizer(data_set['seq'])
                tokenized_pos =tokenized_seq['input_ids']
                mask_pos = tokenized_seq['attention_mask']
                silencer_data['input_ids'].append(tokenized_pos)
                silencer_data['attention_mask'].append(mask_pos)
                silencer_data['label'].append(FU_LABEL_DICT[data_set['label']])
                #silencer_data['chr'].append(data_set['chr'])
                #silencer_data['start'].append(data_set['start'])
                #silencer_data['end'].append(data_set['end'])
                #silencer_data['seq_id'].append(data_set['seq_id'])
                #silencer_data['strand'].append(data_set['strand'])
                #silencer_data['gene_name'].append(data_set['gene_name'])
                #silencer_data['gene_type'].append(data_set['gene_type'])
        dataset_train = Dataset.from_dict(
            silencer_data,
            features=feature,
        )
        if "train" in combines_ds:
            combines_ds['train'] =  concatenate_datasets([combines_ds['train'], dataset_train])
        else:
            combines_ds['train'] = dataset_train
        for data_set in ds['test']:
            if data_set['label'] != 'stop_codon_redefined_as_selenocysteine':
                tokenized_seq = tokenization.tokenizer(data_set['seq'])
                tokenized_pos =tokenized_seq['input_ids']
                mask_pos = tokenized_seq['attention_mask']
                test_data['input_ids'].append(tokenized_pos)
                test_data['attention_mask'].append(mask_pos)
                test_data['label'].append(FU_LABEL_DICT[data_set['label']])
                #test_data['chr'].append(data_set['chr'])
                #test_data['start'].append(data_set['start'])
                #test_data['end'].append(data_set['end'])
                #test_data['seq_id'].append(data_set['seq_id'])
                #test_data['strand'].append(data_set['strand'])
                #test_data['gene_name'].append(data_set['gene_name'])
                #test_data['gene_type'].append(data_set['gene_type'])
        dataset_test = Dataset.from_dict(
            test_data,
            features=feature,
        )
        #if ds is genecode:
        #    ds['train'] = ds['train'].filter(lambda x: x["label"] != "stop_codon_redefined_as_selenocysteine")
        if "test" in combines_ds:
            combines_ds['test'] =  concatenate_datasets([combines_ds['test'], dataset_test])
        else:
            combines_ds['test'] = dataset_test
        
        logger.info(f"fnished process {ds}")
        del ds
        gc.collect()

    logger.info(combines_ds)
    num_train = int(len(combines_ds['train'])*0.9)
    #num_test = int(len(combines_ds['train'])*0.9)
    combines_ds['eval'] =  combines_ds['train'].select(range(num_train,len(combines_ds['train'])))
    combines_ds['eval'] = combines_ds['eval'].shuffle()
    combines_ds['train'] = combines_ds['train'].select(range(num_train))
    combines_ds['train'] = combines_ds['train'].shuffle()
    combines_ds['test'] =  combines_ds['test'].shuffle()

    print(combines_ds)
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/V3/combin_token_datasetv4"
    combines_ds.save_to_disk(output_dir)
    #raw_iterdataset = IterableDatasetDict()
    '''
    num_train = int(len(hf_ds['train'])*0.9)
    num_test = int(len(hf_ds['train'])*0.9)
    res_ds = DatasetDict()
    res_ds['train'] = hf_ds['train'].select(range(num))    #train_test_split()
    res_ds['test'] = hf_ds['train'].select(range(num,len(hf_ds['train'])))
    #res_ds['pred'] = hf_ds['train'].select(range(num_test,len(hf_ds['train'])))
    #raw_iterdataset['train'] = hf_ds['train'].to_iterable_dataset(num_shards=len(hf_ds['train']))
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/V3/{type}_token_dataset_v3"
    res_ds.save_to_disk(output_dir)
    logger.info(f"Generated HF datasets: \n{res_ds}")
    logger.info("序列提取完成。")   
    genecode_ds = load_from_disk(genecode_file)
    print(genecode_ds)
    genecode_ds['train'] = genecode_ds['train'].filter(lambda x: x["label"] != "stop_codon_redefined_as_selenocysteine")
    genecode_ds['test'] = genecode_ds['test'].filter(lambda x: x["label"] != "stop_codon_redefined_as_selenocysteine")
    print(genecode_ds)
    promoter_ds = load_from_disk(promoter_file)
    print(promoter_ds)
    enhancer_ds = load_from_disk(enhancer_file)
    print(enhancer_ds)
    silencer_ds = load_from_disk(silencer_file)
    print(silencer_ds)
    #logger.info(f"Generated HF datasets: \n{hf_ds}")
    combines_ds = DatasetDict()
    combine_ds = DatasetDict()
    gc_ds = genecode_ds['train']
    pro_ds = promoter_ds['train'].cast(genecode_ds['train'].features)
    #enh_ds = enhancer_ds['train'].remove_columns('__index_level_0__')
    enh_ds = enhancer_ds['train'].cast(genecode_ds['train'].features)
    sil_ds = silencer_ds['train'].cast(genecode_ds['train'].features)

    combines_ds['train'] =  concatenate_datasets([gc_ds, pro_ds,enh_ds,sil_ds])
    combines_ds['train'] = combines_ds['train'].shuffle()
    num_train = int(len(combines_ds['train'])*0.9)
    combine_ds['train'] = combines_ds['train'].select(range(num_train))
    combine_ds['ver'] =  combines_ds['train'].select(range(num_train,len(combines_ds['train'])))

    tgc_ds = genecode_ds['test']
    tpro_ds = promoter_ds['test'].cast(genecode_ds['train'].features)
    #tenh_ds = enhancer_ds['test'].remove_columns('__index_level_0__')
    tenh_ds = enhancer_ds['test'].cast(genecode_ds['train'].features)
    tsil_ds = silencer_ds['test'].cast(genecode_ds['train'].features)
    combine_ds['test'] =  concatenate_datasets([tgc_ds, tpro_ds,tenh_ds,tsil_ds])
    combine_ds['test'] = combine_ds['test'].shuffle()
    print(combine_ds)
    output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/combin_token_datasetv2"
    combine_ds.save_to_disk(output_dir)
    '''
    #process_vcf_and_fasta(vcf_file, fasta_file, output_file)
def transfor():
    type = 'clinver'
    ds_file = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/combin_token_datasetv2"
    clinvar_file='/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_byvariant_8192_fin'
    if type == 'clinver':
        str_dataset = load_from_disk(clinvar_file)
        print(str_dataset)
        print(str_dataset['train'][0])
        #str_dataset['train']=str_dataset['train'].rename_column('seq','input_ids')
        str_dataset['train']=str_dataset['train'].rename_column('seq','input_ids')
        str_dataset['pred']=str_dataset['pred'].rename_column('seq','input_ids')
        str_dataset['test']=str_dataset['test'].rename_column('seq','input_ids')
        def string_to_int32_list(example):
            try:
                # 解析字符串为列表
                string_list = ast.literal_eval(example['input_ids'])
                labels = ast.literal_eval(example['label'])
                af_list = ast.literal_eval(example['AF'])
                # 将列表中的元素转换为 int32
                example['input_ids'] = [np.int32(x) for x in string_list]
                example['attention_mask'] = [1 for _ in string_list] #torch.full((1,len(example['seq'])), 1, dtype=torch.long)
                a_list =[]
                for x in labels:
                    if isinstance(x, str):
                        a_list.append(VARIAT_DICT[x])
                    else:
                        a_list.append(x)
                example['label'] = a_list #[np.int32(VARIAT_DICT[x]) if type(x) is str else x for x in labels]
                example['AF'] = [np.float64(x) for x in af_list]
            except (ValueError, SyntaxError):
                # 如果解析失败，设置为空列表或默认值
                logger.info(f"capture a excep !!!")
            return example
        str_dataset['train'] = str_dataset['train'].map(string_to_int32_list, num_proc=30)
        str_dataset['pred'] = str_dataset['pred'].map(string_to_int32_list, num_proc=30)
        str_dataset['test'] = str_dataset['test'].map(string_to_int32_list, num_proc=30)
        print(str_dataset)
        output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/combin_token_dataset_324"
        str_dataset.save_to_disk(output_dir)
    
    else:
        str_dataset = load_from_disk(ds_file)
        print(str_dataset)
        str_dataset['train']=str_dataset['train'].rename_column('seq','input_ids')
        str_dataset['ver']=str_dataset['ver'].rename_column('seq','input_ids')
        str_dataset['test']=str_dataset['test'].rename_column('seq','input_ids')
        print(str_dataset)
        def string_to_int32_list(example):
            try:
                # 解析字符串为列表
                string_list = ast.literal_eval(example['input_ids'])
                # 将列表中的元素转换为 int32
                example['input_ids'] = [np.int32(x) for x in string_list]
                example['attention_mask'] = [1 for _ in string_list] #torch.full((1,len(example['seq'])), 1, dtype=torch.long)
                example['label'] = np.int32(FU_LABEL_DICT[example['label']])
            except (ValueError, SyntaxError):
                # 如果解析失败，设置为空列表或默认值
                logger.info(f"capture a excep !!!")
            return example
        str_dataset['train'] = str_dataset['train'].map(string_to_int32_list, num_proc=30)
        str_dataset['ver'] = str_dataset['ver'].map(string_to_int32_list, num_proc=30)
        str_dataset['test'] = str_dataset['test'].map(string_to_int32_list, num_proc=30)
        print(str_dataset)
        output_dir = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/FU/V3/combin_token_dataset_322"
        str_dataset.save_to_disk(output_dir)
if __name__ == "__main__":
    #main()
    transfor()
'''
a = "abcdefghijklmn"
print(a[9:11])
a[9:11] = list('1')
print(a)
print(len(a))
print(a[10])
a[2:4] = list('987654')
print(a)
print(len(a))
print(a[3])
'''
