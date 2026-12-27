import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, matthews_corrcoef, confusion_matrix, accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

import numpy as np
import seaborn as sns
def main():
    file_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/new/gpn_clm_inter_512x1024_express_801-1.csv" #'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/image/final/clnsig_human_fine/output_merge.csv' #'/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/gpn/cos_integration_disease_1000.csv'
    #fp='/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/biomlm/outputs/finetune/variant_diease/T2T/distance_kmers_1000g_1024_all_0106.csv'
    #df = pd.read_csv(fp)
    try:
        df2 = pd.read_csv(file_path, encoding='cp1252')
    except:
        try:
            df2 = pd.read_csv(file_path, encoding='ISO-8859-1')
        except:
            try:
                df2 = pd.read_csv(file_path, encoding='gbk')
            except:
                df2 = pd.read_csv(file_path, encoding='big5')
    #df2 = pd.read_csv(file_path)
    '''
    print(df)
    #labels = df.iloc[:, 0].values

    #predictions = df.iloc[:, 1].values
    positive_probabilities1 = df.iloc[:, 2].values
    positive_probabilities2 = df.iloc[:, 6].values
    positive_probabilities3 = df.iloc[:, 7].values
    positive_probabilities4 = df.iloc[:, 8].values
    labels = df.iloc[:, 3].values
    print(labels)
    n = 0
    #for i in range(len(labels)):
    #    if labels[i] != 0:
    #        n=n+1
    #        print(f'{n} th is {labels[i]}')
    #score = df.iloc[:, 4].values
    auc1 = roc_auc_score(labels, positive_probabilities1)
    auc2 = roc_auc_score(labels, positive_probabilities2)
    auc3 = roc_auc_score(labels, positive_probabilities3)
    auc4 = roc_auc_score(labels, positive_probabilities4)
    print(f"AUC1: {auc1}")
    print(f"AUC2: {auc2}")
    print(f"AUC3: {auc3}")
    print(f"AUC4: {auc4}")
    '''
    labels_ngp = df2.iloc[:, 5].values
    print(labels_ngp[0:28])
    score_ngp = df2.iloc[:, 4].values
    print(score_ngp[0:28])
    #sig = nn.Sigmoid()
    score_ngp_fwd = df2.iloc[:, 2].values
    score_ngp_rev = df2.iloc[:, 3].values
    #score_ngp1=sig(torch.from_numpy(score_ngp)) 

    #new_labels = [1-x for x in labels_ngp]

    #auc_ngp1 = roc_auc_score(labels_ngp, new_list)
    auc_ngp_fwd = roc_auc_score(labels_ngp, -score_ngp_fwd)
    auc_ngp_rev = roc_auc_score(labels_ngp, -score_ngp_rev)
    auc_ngp_total = roc_auc_score(labels_ngp, -score_ngp)
    #auc_ngp_revlabel = roc_auc_score(labels_ngp,score_ngp_fwd)
    print(f"auc_ngp_fwd is :{auc_ngp_fwd}")
    print(f"auc_ngp_rev is :{auc_ngp_rev}")
    print(f"auc_ngp_total is :{auc_ngp_total}")
    #print(f"auc_ngp_revlabel is :{auc_ngp_revlabel}")

    #mcc = matthews_corrcoef(labels_ngp, score_ngp)
    #print(f"AUC_NGP: {auc_ngp}")
    fpr, tpr, _ = roc_curve(labels_ngp, score_ngp)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
            label='ROC curve (AUC = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')  # 随机猜测线
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    #plt.savefig(f'finetune_output/gpn/cos_integration_express.jpg')
    #print(f"MCC_NGP: {mcc}")

def parse_probability(s):
    try:
        # 方法1：处理类似'[0.9987828  0.00121722]'的字符串
        s_clean = s.replace('[', '').replace(']', '').replace('  ', ' ').strip()
        return float(s_clean.split()[1])  # 取第一个概率值（假设是正类的概率）
    except:
        return np.nan

def result_each_variantion():

    file_path = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/finetune_output/v4_ner_unmask_811/ner_inter_V41_test_825.csv'  
    df = pd.read_csv(file_path)

    # 2. 检查数据
    print("数据预览：")
    print(df.head())
    print("\nMC列的唯一值：", df['MC'].unique())

    df['probability_value'] = df['probability'].apply(parse_probability)
    # 3. 按MC分组计算AUC
    auc_results = {}
    for group_name, group_data in df.groupby('MC'):
        try:
            #auc = roc_auc_score(group_data['labels'], group_data['probability_value'])
            auc = accuracy_score(group_data['labels'], group_data['prediction'])
            auc_results[group_name] = auc
        except ValueError as e:
            print(f"跳过分组 {group_name} (原因: {str(e)})")

    # 4. 转换为DataFrame并排序
    auc_df = pd.DataFrame.from_dict(auc_results, orient='index', columns=['AUC'])
    auc_df = auc_df.sort_values('AUC', ascending=False)

    # 5. 绘制柱状图
    plt.figure(figsize=(12, 6))
    print(auc_df.index)
    print(auc_df['AUC'])
    sns.barplot(x=auc_df.index, y=auc_df['AUC'], palette='viridis')

    # 添加数值标签
    for i, value in enumerate(auc_df['AUC']):
        plt.text(i, value + 0.01, f'{value:.3f}', ha='center', va='bottom')

    #plt.title('AUC Scores For Identifying CLNSIG by Sequence Ontology Group (Descending Order)')
    #plt.title('AUC Scores For Identifying AF by Sequence Ontology Group (Descending Order)')
    plt.title('ACC For Mutation Identification by Sequence Ontology Group')
    plt.xlabel('Sequence Ontology Group')
    plt.ylabel('ACC')
    plt.xticks(rotation=30, ha='right')
    plt.ylim(0, 1.1)  # AUC范围固定为0-1
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'finetune_output/v4_ner_unmask_811/inter_V41_each_variantion_827.jpg')

    # 6. 输出结果表格
    print("\nAUC结果表：")
    print(auc_df)

def effect_variantion():

    model_name = ['NT-MS','DNABERT','ResNet-LM','GENA-LM BERT','GENOMIX','GENA-LM BigBird','DNABERT-2','GROVER','NT-1000G','NT-H','NT-V2','HyenaDNA large','AWD-LSTM','HyenaDNA tiny'] #['DNABERT','GROVER','GENOMIX','ResNet-LM','NT-H','NT-MS','AWD-LSTM','HyenaDNA larg','DNABERT-2','GENA-LM BERT','GENA-LM BigBird','NT-V2','HyenaDNA tiny','NT-1000G']
    vf_score = [0.77,0.56,0.55,0.55,0.53,0.52,0.51,0.51,0.49,0.48,0.48,0.45,0.45,0.44] #[0.60,0.56,0.55,0.55,0.55,0.54,0.53,0.51,0.49,0.49,0.49,0.48,0.47,0.45]

    # 5. 绘制柱状图
    plt.figure(figsize=(12, 6))

    sns.barplot(x=model_name, y=vf_score, palette='viridis')

    # 添加数值标签
    for i, value in enumerate(vf_score):
        plt.text(i, value + 0.01, f'{value:.3f}', ha='center', va='bottom')

    #plt.title('AUC Scores For Identifying CLNSIG by Sequence Ontology Group (Descending Order)')
    #plt.title('AUC Scores For Identifying AF by Sequence Ontology Group (Descending Order)')
    plt.title('The best performance of DNA LLMs When using the residual distance of the likelihood to measure the variant effects(disease)')
    plt.xlabel('DNA LLMs')
    plt.ylabel('score')
    plt.xticks(rotation=30, ha='right')
    plt.ylim(0, 1.1)  # AUC范围固定为0-1
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'variant_effect/final/vfscort_cos_disease.jpg')

    # 6. 输出结果表格
    print("\nAUC结果表：")
    print(vf_score)

def gpn_plt():
    categories = ['disease', 'express']
    series_labels = ['genomix', 'evo', 'evo2', 'HyenaDNA','GPN','GPN-MSA']

    # 每个类别下4个系列的数据（示例数据）
    data = {
        'disease': [0.84, 0.48, 0.71, 0.49, 0.51, 0.60],
        'express': [0.50, 0.50, 0.48, 0.50, 0.49, 0.51]
    }

    # 设置柱状图位置和宽度
    bar_width = 0.1  # 每个柱子的宽度
    index = np.arange(len(categories))  # 类别的位置 [0, 1]

    # 绘制柱状图
    plt.figure(figsize=(10, 6))
    for i, series in enumerate(series_labels):
        # 计算每个系列的位置（横向偏移）
        bar_positions = index + i * bar_width
        # 提取当前系列的数据（所有类别）
        values = [data[cat][i] for cat in categories]
        #plt.bar(bar_positions, values, width=bar_width, label=series)
        bars = plt.bar(bar_positions, values, width=bar_width, label=series)
    
        # 在柱子上方添加数据标签
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,  # x坐标：柱子中心
                height + 0.01,  # y坐标：高度略高于柱子
                f'{height}',  # 显示的文本
                ha='center',  # 水平居中
                va='bottom',  # 垂直对齐底部
                fontsize=10
            )

    # 添加标题和标签
    plt.title('the performance of variant effects of LLM ', fontsize=14)
    plt.xlabel('dataset', fontsize=12)
    plt.ylabel('AUC', fontsize=12)
    plt.xticks(index + bar_width * 1.5, categories)  # 调整x轴标签位置
    plt.legend(title='Series', bbox_to_anchor=(1.05, 1), loc='upper left')

    # 显示网格和图形
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'variant_effect/total.jpg')

if __name__ == "__main__":
    #main()
    result_each_variantion()
    #gpn_plt()
    #effect_variantion()