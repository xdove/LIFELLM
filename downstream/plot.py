import copy
import sys
import os
import logging
import math

# import this FIRST, before anything from the pytorch or transformer libraries.
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

#
# Why appear the following warning?
# ------------------------
# huggingface/tokenizers: The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...
# To disable this warning, you can either:
#   - Avoid using `tokenizers` before the fork if possible
#   - Explicitly set the environment variable TOKENIZERS_PARALLELISM=(true | false)
# ------------------------
# Caused by fast tokenizer in streaming mode or DataCollatorForLanguageModeling
# See: https://stackoverflow.com/questions/62691279/how-to-disable-tokenizers-parallelism-true-false-warning
# and  https://github.com/huggingface/transformers/issues/5486#issuecomment-833768404
# os.environ["TOKENIZERS_PARALLELISM"] = "false"

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy as np
import torch
import datasets
from transformers import (
    HfArgumentParser,
    set_seed,
    EvalPrediction,
)
import transformers
from transformers.utils import check_min_version
from transformers.trainer_utils import get_last_checkpoint

import random
sys.path.append('..')

from training.trainer_config import GenoMixTrainingConfig
from training.data_config import GenoMixDataConfig
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
TRITON_CACHE_DIR = "/tmp/.triton/cache"

logger = logging.getLogger(__name__)
logger.info(">>>>>>>>>>>>>>>>Start training and evaluatoin......")
def paint():

    # 原始数据整理
    training_sizes = [100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200]
    measurements = [
        [134.7, 134.6, 134.6, 135.6, 135.9],
        [116.8, 116.5, 116.5, 116.8, 116.9],
        [104.1, 104.0, 104.1, 104.2, 104.2],
        [95.6, 95.0, 95.1, 95.0, 95.0],
        [88.5, 87.4, 87.1, 87.3, 87.3],
        [82.7, 80.9, 80.3, 80.9, 80.9],
        [78.2, 75.7, 74.6, 75.4, 75.5],
        [75.0, 71.0, 69.6, 70.4, 70.4],
        [73.3, 66.8, 65.1, 65.7, 65.8],
        [73.1, 63.7, 61.3, 61.6, 61.7]
    ]

    # 计算均值和标准差
    means = [np.mean(group) for group in measurements]
    stds = [np.std(group, ddof=1) for group in measurements]  # 样本标准差

    # 创建专业图表
    plt.figure(figsize=(10, 6), dpi=300)
    plt.style.use('seaborn-whitegrid')

    # 绘制误差线图
    errorbar = plt.errorbar(
        training_sizes, means, yerr=stds,
        fmt='o-',  # 圆形标记+实线连接
        markersize=8,
        capsize=5,
        capthick=2,
        elinewidth=2,
        color='#1f77b4',
        markerfacecolor='white',
        markeredgewidth=2,
        label='Experimental Data (mean ± SD)'
    )

    # 设置对数坐标轴
    ax = plt.gca()
    ax.set_xscale('log')
    ax.set_yscale('linear')  # 根据数据特点选择线性或对数Y轴

    # 设置坐标轴刻度和标签
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2,10)*0.1, numticks=10))
    ax.set_xlabel('Training Dataset Size', fontsize=12, labelpad=10, fontweight='bold')
    ax.set_ylabel('Measurement Value (units)', fontsize=12, labelpad=10, fontweight='bold')
    ax.set_title('Training Size vs. Measurement Performance', fontsize=14, pad=15, fontweight='bold')

    # 添加网格线
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.5, alpha=0.5)

    # 添加图例和注释
    plt.legend(frameon=True, loc='upper right', fontsize=10)
    plt.text(0.02, 0.95, 'n=5 replicates per point', 
            transform=ax.transAxes, fontsize=10, 
            bbox=dict(facecolor='white', alpha=0.8))

    # 调整边距和保存图片
    plt.tight_layout()
    plt.savefig('training_size_vs_performance.png', bbox_inches='tight', dpi=300)
    plt.show()


def paint2():
    data = [
        [134.7, 134.6, 134.6, 135.6, 135.9],
        [116.8, 116.5, 116.5, 116.8, 116.9],
        [104.1, 104.0, 104.1, 104.2, 104.2],
        [95.6, 95.0, 95.1, 95.0, 95.0],
        [88.5, 87.4, 87.1, 87.3, 87.3],
        [82.7, 80.9, 80.3, 80.9, 80.9],
        [78.2, 75.7, 74.6, 75.4, 75.5],
        [75.0, 71.0, 69.6, 70.4, 70.4],
        [73.3, 66.8, 65.1, 65.7, 65.8],
        [73.1, 63.7, 61.3, 61.6, 61.7]
    ]

    # X轴和Y轴标签
    x_labels = ['10^3', '10^4', '10^5', '10^6', '10^7']
    y_labels = ['5.12×10^4', '2.56×10^4', '1.28×10^4', '6.4×10^3', '3.2×10^3', '1.6×10^3', '8×10^2', '4×10^2', '2×10^2',
                '10^2']

    # 创建图形和轴
    fig, ax = plt.subplots()
    im = ax.imshow(data, cmap='Blues', vmin=np.nanmin(data), vmax=np.nanmax(data))

    # 设置X轴和Y轴标签
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)

    # 旋转刻度标签并设置对齐
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.legend()
    plt.show()
def paint3():
    vocab_sizes = [1008, 3008, 5008, 100008]
    training_sizes = [1000, 10000, 20000, 30000, 40000, 50000, 60000, 70000]
    data = np.array([
        [8.82, 21.98, 24.32, 25.49, 26.13, 26.72, 27.1, 27.41],
        [4.68, 18.63, 21.14, 22.23, 22.92, 23.39, 23.8, 24.14],
        [1.66, 15.36, 19.6, 20.89, 21.79, 22.39, 22.85, 23.16],
        [0.62, 11.31, 13.79, 14.47, 15.22, 15.57, 15.92, 16.17],
    ])

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 5))
    c = ax.imshow(data, cmap='Blues', aspect='auto')

    # 添加颜色条
    cbar = fig.colorbar(c)

    # 设置坐标轴刻度与标签
    ax.set_xticks(np.arange(len(training_sizes)))
    #ax.set_xticklabels([f"{int(t):.0e}" for t in training_sizes])
    ax.set_xticklabels([f"{int(t)}" for t in training_sizes])
    ax.set_yticks(np.arange(len(vocab_sizes)))
    #ax.set_yticklabels([f"{int(v):.0e}" for v in vocab_sizes])
    ax.set_yticklabels([f"{int(v)}" for v in vocab_sizes])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Vocabulary size")
    ax.set_title("NTP-ACC using BPE(%)")

    # 添加每格数值标签
    for i in range(len(vocab_sizes)):
        for j in range(len(training_sizes)):
            text = ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", color="black")

    plt.tight_layout()
    plt.show()
def paint4():
    vocab_sizes = [1008, 3008, 5008, 100008]
    training_sizes = [1000,10000, 20000, 30000, 40000, 50000, 60000,70000]
    data = np.array([
        [7.14, 19.93, 22.38, 23.32, 24.03, 24.55, 24.86, 25.24],
        [1.49, 16.17, 18.70, 19.65, 20.35, 20.75, 21.1, 21.41],
        [0.55, 11.60, 14.77, 16.34, 17.15, 17.63, 17.95, 18.42],
        [0.31, 7.31, 10.37, 11.34, 11.84, 12.09, 12.34, 12.55],
    ])

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 5))
    c = ax.imshow(data, cmap='Reds', aspect='auto')

    # 添加颜色条
    cbar = fig.colorbar(c)

    # 设置坐标轴刻度与标签
    ax.set_xticks(np.arange(len(training_sizes)))
    #ax.set_xticklabels([f"{int(t):.0e}" for t in training_sizes])
    ax.set_xticklabels([f"{int(t)}" for t in training_sizes])
    ax.set_yticks(np.arange(len(vocab_sizes)))
    #ax.set_yticklabels([f"{int(v):.0e}" for v in vocab_sizes])
    ax.set_yticklabels([f"{int(v)}" for v in vocab_sizes])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Vocabulary size")
    ax.set_title("NTP-ACC using Unigram(%)")

    # 添加每格数值标签
    for i in range(len(vocab_sizes)):
        for j in range(len(training_sizes)):
            text = ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", color="black")

    plt.tight_layout()
    plt.show()
def paint5():
    vocab_sizes = [3, 6]
    training_sizes = [1000,10000, 20000, 30000, 40000, 50000, 60000,70000]
    data = np.array([
        [16.89, 28.82, 30.59, 31.63, 32.50, 33.20, 33.79, 34.20],
        [4.44, 17.02, 19.63, 20.94, 21.89, 22.61, 22.98, 23.18],
    ])

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 3))
    c = ax.imshow(data, cmap='Greens', aspect='auto')

    # 添加颜色条
    cbar = fig.colorbar(c)

    # 设置坐标轴刻度与标签
    ax.set_xticks(np.arange(len(training_sizes)))
    #ax.set_xticklabels([f"{int(t):.0e}" for t in training_sizes])
    ax.set_xticklabels([f"{int(t)}" for t in training_sizes])
    ax.set_yticks(np.arange(len(vocab_sizes)))
    #ax.set_yticklabels([f"{int(v):.0e}" for v in vocab_sizes])
    ax.set_yticklabels([f"{int(v)}" for v in vocab_sizes])
    ax.set_xlabel("Training step")
    ax.set_ylabel("K")
    ax.set_title("NTP-ACC using K-mer(%)")

    # 添加每格数值标签
    for i in range(len(vocab_sizes)):
        for j in range(len(training_sizes)):
            text = ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", color="black")

    plt.tight_layout()
    plt.show()
def paint6():
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    # 示例数据
    data = {
        "Tokenizer": ["CHAR", "K-MER", "K-MER", "BPE", "BPE", "BPE", "BPE", "UNI", "UNI", "UNI", "UNI", "SPM", "SPM", "SPM", "SPM"],
        "ACC": [59.23, 34.20, 23.18, 27.41, 24.14, 23.16, 16.17, 25.24, 21.39, 18.38, 12.58, 28.00, 24.53, 22.54, 20.31],
        "Vocab_sizes": [4, 264, 4096, 1008, 3008, 5008, 10008, 1008, 3008, 5008, 10008, 1008, 3008, 5008, 10008],
        "Dict size": [700, 546, 231, 274, 241, 231, 161, 252, 213, 183, 125 , 280, 242, 225, 203]
    }

    # 转换成DataFrame
    df = pd.DataFrame(data)

    # 设置绘图风格
    sns.set(style="whitegrid")

    # 创建图形
    plt.figure(figsize=(14, 6))

    # 绘制气泡图
    scatter = sns.scatterplot(
        x="Vocab_sizes",
        y="ACC",
        hue="Tokenizer",
        size="ACC",
        sizes=(100, 700),
        data=df,
        alpha=0.7,
        palette="bright",
        edgecolor="black"
    )

    # 图例设置
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    #plt.xlabel("vocabulary size")
    plt.xticks([4, 264, 4096, 1008, 3008, 5008, 10008, 1008, 3008, 5008, 10008, 1008, 3008, 5008, 10008], [4, 64, 4096, 1008, 3008, 5008, 10008, 1008, 3008, 5008, 10008, 1008, 3008, 5008, 10008])
    plt.ylabel("NTP-ACC")
    #plt.title("Fold task")
    plt.grid(False)
    # 添加(a)标签
    #plt.text(0.9, 0.015, "(a)", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.show()

def paint7():
    vocab_sizes = [1008, 3008, 5008, 10008]
    training_sizes = [1000, 10000, 20000, 30000, 40000, 50000, 60000,70000]
    data = np.array([
        [10.09, 21.78, 24.10, 25.60, 26.51, 27.17, 27.66, 28.00],
        [4.57, 18.05, 20.43, 21.80, 22.69, 23.36, 23.84, 24.23],
        [2.12, 16.04, 18.74, 20.21, 21.02, 21.63, 22.13, 22.54],
        [0.65, 13.81, 16.54, 18.06, 18.78, 19.46, 19.95, 20.31],
    ])

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 5))
    c = ax.imshow(data, cmap='BuPu', aspect='auto')

    # 添加颜色条
    cbar = fig.colorbar(c)

    # 设置坐标轴刻度与标签
    ax.set_xticks(np.arange(len(training_sizes)))
    #ax.set_xticklabels([f"{int(t):.0e}" for t in training_sizes])
    ax.set_xticklabels([f"{int(t)}" for t in training_sizes])
    ax.set_yticks(np.arange(len(vocab_sizes)))
    #ax.set_yticklabels([f"{int(v):.0e}" for v in vocab_sizes])
    ax.set_yticklabels([f"{int(v)}" for v in vocab_sizes])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Vocabulary size")
    ax.set_title("NTP-ACC using SPM(%)")

    # 添加每格数值标签
    for i in range(len(vocab_sizes)):
        for j in range(len(training_sizes)):
            text = ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", color="black")

    plt.tight_layout()
    plt.show()
    


if __name__ == "__main__":
    print("1234")
    statistical_traindata()