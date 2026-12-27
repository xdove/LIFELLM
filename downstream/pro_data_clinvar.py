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
from vcfpy import Reader, Writer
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
CLNSIG = {'Uncertain_significance':2, 'Likely_benign':0, 'Benign':0, 'Conflicting_classifications_of_pathogenicity':2, 'Benign/Likely_benign':0, 'Pathogenic':1, 'Likely_pathogenic':1, 'Pathogenic/Likely_pathogenic':1, 'not_provided':2, 'risk_factor':1, 'Affects':2, 'no_classification_for_the_single_variant':2, 'association':2, 'Benign|other':0, 'Pathogenic|risk_factor':1, 'Benign/Likely_benign|other':0, 'drug_response':2, 'Conflicting_classifications_of_pathogenicity|association':2, 'Benign|association':0, 'Uncertain_risk_allele':2, 'Conflicting_classifications_of_pathogenicity|other':2, 'other':2, 'Uncertain_significance|risk_factor':1, 'Likely_pathogenic|risk_factor':1, 'Likely_benign|association':2, 'no_classifications_from_unflagged_records':2, 'Likely_risk_allele':1, 'Pathogenic/Likely_pathogenic/Pathogenic':1, 'Pathogenic/Likely_pathogenic|other':1, 'Benign|drug_response':0, 'protective':2, 'Pathogenic/Likely_pathogenic|risk_factor':1, 'Conflicting_classifications_of_pathogenicity|risk_factor':1, 'Uncertain_significance/Uncertain_risk_allele':2, 'Pathogenic|association|protective':1, 'protective|risk_factor':1, 'Benign|protective':2, 'Benign|risk_factor':2, 'Benign/Likely_benign|other|risk_factor':2, 'Benign/Likely_benign|association':0, 'Benign|Affects|association|other':2, 'Pathogenic|protective':1, 'Conflicting_classifications_of_pathogenicity|drug_response|other':2, 'Conflicting_classifications_of_pathogenicity|drug_response':2, 'Pathogenic|other':1, 'Likely_pathogenic|other':1, 'Conflicting_classifications_of_pathogenicity|protective':2, 'Likely_pathogenic/Likely_risk_allele':1, 'association_not_found':2, 'Likely_benign|Affects|association':2, 'Uncertain_significance|association':2, 'Pathogenic/Likely_pathogenic/Likely_risk_allele':1, 'Uncertain_significance|other':2, 'Likely_benign|other':0, 'Conflicting_classifications_of_pathogenicity|association|risk_factor':1, 'Pathogenic|association':1, 'Benign/Likely_benign|risk_factor':2, 'Likely_benign|drug_response':2, 'Pathogenic/Pathogenic':1, 'Pathogenic/Likely_risk_allele|risk_factor':1, 'drug_response|risk_factor':1, 'Uncertain_significance|drug_response':2, 'other|risk_factor':1, 'Likely_pathogenic|drug_response':1, 'Pathogenic|drug_response':1, 'Likely_pathogenic|Affects':1, 'Uncertain_significance|Affects':2, 'association|drug_response|risk_factor':1, 'Pathogenic|Affects':1, 'Affects|risk_factor':1, 'confers_sensitivity':1, 'Likely_pathogenic|association':1, 'Benign|Affects':2, 'Likely_benign|protective':2, 'Uncertain_risk_allele|risk_factor':1, 'Pathogenic/Likely_risk_allele':1, 'Likely_benign|drug_response|other':0, 'Benign/Likely_benign|drug_response':0, 'Benign/Likely_benign|drug_response|other':0, 'drug_response|other':2, 'Pathogenic|confers_sensitivity':1, 'Conflicting_classifications_of_pathogenicity|Affects':0, 'Likely_benign|risk_factor':2, 'association|risk_factor':1, 'Pathogenic/Likely_pathogenic|association':1, 'Benign|confers_sensitivity':2, 'Conflicting_classifications_of_pathogenicity|other|risk_factor':1, 'confers_sensitivity|other':1,'':2}

tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = 1024,
        add_bos_token = False,
        add_eos_token = False,
    ))
        

tokenizer = tokenization.tokenizer
'''
dataset_dir = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_SVN_1024_best_410'
    # 加载数据集
dataset = load_from_disk(dataset_dir)

train_dataset = concatenate_datasets([dataset['train'], dataset['val']])
logger.info(train_dataset)
'''
def check_data():
    length_fragment=8*1024
    num_ex_len_ids = 0
    num_ex_len_mask = 0
    num_ex_len_alt = 0
    num_ex_len_ref = 0
    num_mask_location = 0
    logger.info(type(train_dataset['train'][0]['input_ids']))
    #print(type(train_dataset['train'][0]['attention_mask']))
    logger.info(type(train_dataset['train'][0]['location']))
    for id,ds in enumerate(train_dataset['train']):
        if len(ds['input_ids']) != length_fragment:
            num_ex_len_ids +=1
            logger.info(f"{id}  input_ids's lenth don't equal 8*1024")
        if len(ds['input_ner']) != length_fragment:
            num_ex_len_mask +=1
            logger.info(f"{id}  input_ner's lenth don't equal 8*1024")
        if len(ds['alt']) >length_fragment//2:
            num_ex_len_alt +=1
            logger.info(f"{id}  alt's lenth don't less than 4*1024")
        if len(ds['ref']) >length_fragment//2:
            num_ex_len_ref +=1
            logger.info(f"{id}  ref's lenth don't less than 4*1024")
        if ds['input_ner'][ds['location']] == 0:
            num_mask_location +=1
            logger.info(f"{id}  sample's attention_mask don't maping location")
    #parts = 20  # 进程数
    #chunk_size = len(train_dataset['train']) // parts
    #check_clincar_ds(train_dataset['train'])
    #data_parts = [train_dataset['train'][i*chunk_size:(i+1)*chunk_size] if i != parts-1 
    #              else train_dataset['train'][i*chunk_size:] 
    #              for i in range(parts)]

    #with Pool(processes=parts) as pool:
    #    pool.map(check_clincar_ds, data_parts)
    logger.info(f"inout_ids 不等于{length_fragment}的序列有：{ num_ex_len_ids}")
    logger.info(f"attention_mask 不等于{length_fragment}的序列有：{ num_ex_len_mask}")
    logger.info(f"num_ex_len_alt 大于{length_fragment//2} 的样本有： {num_ex_len_alt}")
    logger.info(f"num_ex_len_ref 大于{length_fragment//2} 的样本有： {num_ex_len_ref}")
    logger.info(f"mask 与location对不上的数目是： {num_mask_location}")

def del_noequel_len():
    ds1 = train_dataset['train'].select(range(3245236))
    logger.info(type(ds1))
    ds2 = train_dataset['train'].select(range(3245586,3247231))
    ds3 = train_dataset['train'].select(range(3247232,3247368))
    combine_ds = concatenate_datasets([ds1 , ds2, ds3])
    logger.info(combine_ds)
    combine_ds.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_dataset_402')
    print(len(train_dataset['train'][3246736]['input_ids']))
    print(len(train_dataset['train'][3245236]['input_ids']))
    print(len(train_dataset['train'][3245268]['input_ids']))
    print(len(train_dataset['train'][3245310]['input_ids']))
    print(len(train_dataset['train'][3245310]['input_ids']))
    print(len(train_dataset['train'][3245415]['input_ids']))
    print(len(train_dataset['train'][3247016]['input_ids']))
    print(len(train_dataset['train'][3246176]['input_ids']))
    print(len(train_dataset['train'][3245236]['input_ids']))
    print(len(train_dataset['train'][3246231]['input_ids']))
    print(len(train_dataset['train'][3246368]['input_ids']))
    # 获取训练集





def generat_k_foids():
    # 创建10个折叠的索引
    np.random.seed(42)
    k_folds = 10
    indices = np.arange(len(train_dataset['train']))
    np.random.shuffle(indices)  # 打乱索引
    folds = np.array_split(indices, k_folds)

    # 创建10个DatasetDict对象来存储每个折叠的训练集和验证集
    for i in range(k_folds):
        # 验证集是当前折叠的索引
        val_indices = folds[i]
        # 训练集是除了当前折叠之外的所有索引
        train_indices = np.concatenate(folds[:i] + folds[i+1:])
        train_lines = [str(number) + ',' for number in train_indices]
        val_lines = [str(number) + ',' for number in val_indices]
        with open(f'/dataset/Clinvar/10_folds/10folds_{i}.txt', 'w') as f:
            f.writelines(train_lines)
            f.writelines(val_lines)
        # 使用这些索引来创建子数据集
        #train_subset = train_dataset['train'].select(train_indices)
        #val_subset = train_dataset['train'].select(val_indices)
        
        # 创建一个新的DatasetDict
        #fold_data = DatasetDict({
        #    'train': train_subset,
        #    'val': val_subset
        #})
        
        # 保存到磁盘
        #fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/10_folds/fold_{i+1}')
    print("所有折叠的数据集已成功保存！")

def generate_ds_from_flod():
    print(12345)
    train_dir = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/5_folds_420/5folds_4_train.txt'
    val_dir = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/5_folds_420/5folds_4_val.txt'
    train_list = []
    val_list = []
    test_list = []
    with open(train_dir,'r') as file:
        for line in file:
            print(len(line))
            line_numbers = line.split(',') 
            line_numbers = line_numbers[:len(line_numbers)-1]
            print(len(line_numbers))
            train_list.extend([float(num) for num in line_numbers])
    with open(val_dir,'r') as file:
        for line in file:
            line_numbers = line.split(',')
            line_numbers = line_numbers[:len(line_numbers)-1]  
            val_list.extend([float(num) for num in line_numbers])
    test_list = val_list[0:len(val_list)//2]
    val_list = val_list[len(val_list)//2:]
    print(len(train_list))
    print(len(val_list))
    print(len(test_list))
    train_subset = train_dataset.select(train_list)
    val_subset = train_dataset.select(val_list)
    test_subset = train_dataset.select(test_list)
        
        # 创建一个新的DatasetDict
    fold_data = DatasetDict({
        'train': train_subset,
        'val': val_subset,
        'test': test_subset
    })
    logger.info(fold_data)
    #print(fold_data['train'][0])
    '''
    def generate_subds(orig_dataset):
        for fold_ds in orig_dataset:

            
            alt_start = fold_ds['location']
            #print( alt_start)
            alt_end = fold_ds['location']+len(fold_ds['alt'])
            #print(alt_end)
            if alt_end - alt_start < 1024//2:
                select_list = range(alt_end -1024,alt_start)
                train_list = random.sample(select_list, 5)
                #print(train_list)
                for sub_seq in train_list:
                    sub_inputid = fold_ds['input_ids'][sub_seq:sub_seq+1024]
                    sub_ner = fold_ds['input_ner'][sub_seq:sub_seq+1024]
                    sub_type = fold_ds['variant_type']
                    sub_genename = fold_ds['gene_name']
                    sub_CLNSIG = fold_ds['CLNSIG']
                    sub_CLNSIGid = CLNSIG[fold_ds['CLNSIG']]
                    sub_AF = fold_ds['AF']
                    sub_chr = fold_ds['chr']
                    sub_pos = fold_ds['pos']
                    sub_ref = fold_ds['ref']
                    sub_alt = fold_ds['alt']
                    sub_location = alt_start - sub_seq
                    #print(sub_ner[sub_location])
                    yield {"input_ids": sub_inputid, "input_ner": sub_ner, "variant_type":sub_type,"gene_name":sub_genename,"CLNSIG":sub_CLNSIG,'CLNSIG_id':sub_CLNSIGid,"AF":sub_AF,"chr":sub_chr,"pos":sub_pos,"ref":sub_ref,"alt":sub_alt,"location":sub_location}

                    #val_list = random.sample(val_indices, 5000)
            else:
                logger.info('Capture a mutation sequence longer than 512 and discard it!!!')
        

    train_ds = Dataset.from_generator(generate_subds,gen_kwargs={"orig_dataset": fold_data['train']}) 
    val_ds = Dataset.from_generator(generate_subds,gen_kwargs={"orig_dataset": fold_data['val']})
    test_ds = Dataset.from_generator(generate_subds,gen_kwargs={"orig_dataset": fold_data['test']})
    new_fold_data = DatasetDict({
        'train': train_ds,
        'val': val_ds,
        'test': test_ds
    })       
    logger.info(new_fold_data)
        # 保存到磁盘
    new_fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_best_410')
    '''
    fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427')

def filter_dataset():
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_1024_best"
    variant_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    print(variant_tokenized_ds)
    test_dataset = variant_tokenized_ds['train']
    val_dataset = variant_tokenized_ds['val']
    print(test_dataset[0]['input_ids'][test_dataset[0]['location']])
    print(type(test_dataset[0]['input_ids'][test_dataset[0]['location']]))
    print(tokenizer(test_dataset[0]["alt"])['input_ids'][0])
    print(type(tokenizer(test_dataset[0]["alt"])['input_ids'][0]))
    print(test_dataset[0]['input_ids'][test_dataset[0]['location']] == tokenizer(test_dataset[0]["alt"])['input_ids'][0])
    test_ds_filted = test_dataset.filter(lambda example: example["variant_type"] == "SNV" and len(example["alt"]) == 1 and len(example["ref"]) == 1 and example['input_ids'][example['location']] == tokenizer(example["alt"])['input_ids'][0], num_proc=40)
    val_ds_filted = val_dataset.filter(lambda example: example["variant_type"] == "SNV" and len(example["alt"]) == 1 and len(example["ref"]) == 1 and example['input_ids'][example['location']] == tokenizer(example["alt"])['input_ids'][0], num_proc=40)
    Dataset_filted = DatasetDict({
        'train': test_ds_filted,
        'val': val_ds_filted
    }) 
    logger.info(f"test_dataset is \n {Dataset_filted}")
    Dataset_filted.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_SVN_CV_1024_410')
    print(f"lenth of first input_ids element is : {len(test_dataset[0]['input_ids'])}")
    print(f"lenth of first ref element is : {test_dataset[0]['input_ner']}")

def generate_1024xds_from_8X1024():
    print(12345)
    dataset_dir = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_SVN_8x1024_402'
    train_subset = load_from_disk(dataset_dir)
    
    #val_subset = train_dataset['train'].select(val_list)
        
        # 创建一个新的DatasetDict
    fold_data = DatasetDict({
        'train': train_subset
    })
    #print(fold_data['train'][0])
    
    def generate_subds(orig_dataset):
        for fold_ds in orig_dataset:
            alt_start = fold_ds['location']
            #print( alt_start)
            alt_end = fold_ds['location']+len(fold_ds['alt'])
            sub_seq = alt_start - 512
            #print(alt_end)
            if alt_end - alt_start < 2 and fold_ds['variant_type'] == 'SNV':
                sub_inputid = fold_ds['input_ids'][sub_seq:sub_seq+1024]
                sub_ner = fold_ds['input_ner'][sub_seq:sub_seq+1024]
                sub_type = fold_ds['variant_type']
                sub_genename = fold_ds['gene_name']
                sub_CLNSIG = fold_ds['CLNSIG']
                sub_CLNSIGid = CLNSIG[fold_ds['CLNSIG']]
                sub_AF = fold_ds['AF']
                sub_chr = fold_ds['chr']
                sub_pos = fold_ds['pos']
                sub_ref = fold_ds['ref']
                sub_alt = fold_ds['alt']
                sub_location = alt_start - sub_seq
                #print(sub_ner[sub_location])
                yield {"input_ids": sub_inputid, "input_ner": sub_ner, "variant_type":sub_type,"gene_name":sub_genename,"CLNSIG":sub_CLNSIG,'CLNSIG_id':sub_CLNSIGid,"AF":sub_AF,"chr":sub_chr,"pos":sub_pos,"ref":sub_ref,"alt":sub_alt,"location":sub_location}

                    #val_list = random.sample(val_indices, 5000)
            else:
                logger.info('Capture a exceptional sequence and discard it!!!')

    train_ds = Dataset.from_generator(generate_subds,gen_kwargs={"orig_dataset": fold_data['train']}) 
    #val_ds = Dataset.from_generator(generate_subds,gen_kwargs={"orig_dataset": fold_data['val']})
    new_fold_data = DatasetDict({
        'train': train_ds
    })       
    logger.info(new_fold_data)
        # 保存到磁盘
    new_fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SVN_1024_nobest_423')
    #fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_8X1024_best')
#dataset_dir = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinvar_dataset_402'
# 加载数据集
#dataset = load_from_disk(dataset_dir)
#train_dataset = DatasetDict()
#train_dataset['train'] = dataset #.remove_columns('attention_mask') #concatenate_datasets([dataset['train'], dataset['test'],dataset['vali']])

# 设置随机种子以保证结果的可重复性


def data_distribution():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 1. 加载数据集（以iris数据集为例）
    
    dataset = load_from_disk("/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Clinvar/clinver_SNV_1024_CV_427")
    dataset = dataset['test'].filter(lambda example: example["AF"] != [] , num_proc=40)
    print(dataset)
    df = pd.DataFrame(dataset)
    
    # 2. 选择需要分析的连续特征列（假设分析'sepal_length'）
    feature_name = 'AF'
    continuous_data = df[feature_name]
    print(continuous_data)
    '''
    #reader = Reader.from_path('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf')
    df = pd.read_csv('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf', sep='\t', skiprows=67, names=["chrom", "pos", "id", "ref", "alt", "qc",'filfter','info'])
    # 2. 检查数据
    print("数据预览：")
    print(df.head())
    #print("\nMC列的唯一值：", df['MC'].unique())
    feature_name = 'info'
    print(type(df[feature_name]))
    continuous_data = df[feature_name]['gnomad41_genome_AF']
    print(continuous_data)
    empty_a_count = df['AF'].apply(lambda x: x is None).sum()
    #df['probability_value'] = df['probability'].apply(parse_probability)
    '''

    #continuous_data = continuous_data.apply(lambda x: np.mean(x))
    #empty_a_count = sum(1 for sample in dataset if sample["a"] is None)
    empty_a_count = df['AF'].apply(lambda x: x is None).sum()
    #continuous_data = continuous_data.apply(lambda x: float(x[0]))
    #continuous_data = continuous_data.apply(np.log)
    #continuous_data = np.array(continuous_data).flatten()
    #print(continuous_data)
    # 3. 计算基本统计量
    stats = {
        "mean": np.mean(continuous_data),
        "median": np.median(continuous_data),
        "std": np.std(continuous_data),
        "min": np.min(continuous_data),
        "max": np.max(continuous_data),
        "25%": np.percentile(continuous_data, 25),
        "75%": np.percentile(continuous_data, 75)
    }

    print("="*40)
    print(f"特征 '{feature_name}' 的统计信息:")
    for key, value in stats.items():
        print(f"{key:>5}: {value:.2f}")
    print("="*40)
    print(f"{empty_a_count/len(dataset['test'])}条数据的AF为None")
    # 4. 可视化分布
    
    plt.figure(figsize=(12, 6))

    # 直方图 + KDE曲线
    plt.subplot(1, 2, 1)
    plt.yticks([0, 0.2, 0.4, 0.6, 0.8, 1],[0, 0.2, 0.4, 0.6, 0.8, 1])
    sns.histplot(continuous_data, kde=True, bins=10000, color='blue',stat = 'percent')
    plt.axvline(stats['mean'], color='red', linestyle='--', label=f"Mean: {stats['mean']:.2f}")
    plt.axvline(stats['median'], color='green', linestyle=':', label=f"Median: {stats['median']:.2f}")
    plt.title(f'Distribution of {feature_name}')
    plt.xlabel(feature_name)
    plt.ylabel('percent')
    plt.legend()

    # 箱线图
    plt.subplot(1, 2, 2)
    sns.boxplot(x=continuous_data, color='lightgreen')
    plt.title(f'Boxplot of {feature_name}')
    plt.xlabel(feature_name)

    plt.tight_layout()
    plt.show()
    plt.savefig(f'image/AF_DATAdistribution3.jpg')

    # 5. 输出完整分布描述
    print("\n详细分布描述:")
    print(continuous_data.describe())

    # 6. 高级分析：正态性检验（可选）
    from scipy import stats as stats_test
    stat, p = stats_test.shapiro(continuous_data)
    print(f"\nShapiro-Wilk正态性检验: statistic={stat:.3f}, p-value={p:.3f}")
    if p > 0.05:
        print("数据可能符合正态分布")
    else:
        print("数据可能不符合正态分布")
    


def generate_ds_from_gpn():
    print(12345)
    disease_dir = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/mamballm-data/bend/variant_effects_disease_predone.csv'
    expres_dir = '/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/mamballm-data/bend/variant_effects_expression_predone.csv'
    train_list = []
    val_list = []
    test_list = []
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
    
    def generate_subds(orig_dataset):
        for fold_ds in orig_dataset:
            #print(fold_ds)
            sub_refseq = tokenizer(fold_ds['ref_seq'])['input_ids']
            sub_altseq = tokenizer(fold_ds['alt_seq'])['input_ids']
            sub_chrom = fold_ds['chromosome']
            sub_start = fold_ds['start']
            sub_alt= fold_ds['alt']
            sub_ref = fold_ds['ref']
            sub_lable = fold_ds['label']
            sub_pos = fold_ds['alt_pos']
            sub_location = '1023'
            yield {"input_refseq": sub_refseq, "input_ids": sub_altseq, "chrom":sub_chrom, "alt":sub_alt,"ref":sub_ref,"CLNSIG_id":sub_lable,"pos":sub_pos,"location":sub_location}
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
        

    train_ds = Dataset.from_generator(generate_subds,gen_kwargs={"orig_dataset": fold_data['train']}) 
    
    new_fold_data = DatasetDict({
        'train': train_ds
        #'val': val_ds,
        #'test': test_ds
    })       
    logger.info(new_fold_data)
        # 保存到磁盘
    new_fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_express_dataset_tokeniked')
    fold_data.save_to_disk(f'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/gpn_express_dataset')

if __name__ == "__main__":
    #generate_ds_from_flod()
    #generate_1024xds_from_8X1024()
    #filter_dataset()
    #stat_data
    data_distribution()
    #generate_ds_from_gpn()