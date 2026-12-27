#!/usr/bin/env python3
"""
evaluate_pwm.py

Evaluate DNA model PWM outputs vs ground-truth motifs.

Dependencies:
    numpy, scipy, sklearn, matplotlib

Example:
    python evaluate_pwm.py
"""

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import entropy, pearsonr
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, average_precision_score
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
from datasets import load_dataset, IterableDatasetDict, load_from_disk, concatenate_datasets
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score,matthews_corrcoef,recall_score,confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,r2_score,mean_squared_error,brier_score_loss
import logging
import sys
sys.path.append('..')
import torch
from genomix.models.genomix_modeling import (GenoMixForCausalLM, GenoMixForMaskedLM)
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from genomix.models.genomix_config import (
    GenoMixConfig,
    GenoMixMamba2SSMConfig,
    GenoMixAttnConfig,
    GenoMixMoEConfig,
    GenoMixLongTermConfig,
    GenoMixInputEmbeddingConfig,
    GenoMixMamba2InitializerConfig,
    GenoMixMamba2BiDirectionalConfig,
    GenoMixDwonstreamingTaskConfig,
)
from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from transformers import (
    HfArgumentParser,
    EvalPrediction,
    set_seed,
)
import copy
from torch.utils.data.distributed import DistributedSampler
from typing import Any, Dict, List, Union
from transformers import DataCollatorForLanguageModeling
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union, Any

import pysam
from Bio import SeqIO

parser = HfArgumentParser((
        GenoMixTrainingConfig,
    ))

training_args, = parser.parse_args_into_dataclasses()
logger = logging.getLogger(__name__)
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

with training_args.main_process_first(desc="dataset map tokenization"):
        tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = training_args.model_input_max_len,
        add_bos_token = False,
        add_eos_token = False,
    ))       
tokenizer = tokenization.tokenizer       
logger.info(f"vocab size load by tokenizer: {tokenizer.vocab_size}")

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
# ---------------------------
# Basic alphabet helpers
# ---------------------------
BASES = ['A', 'C', 'G', 'T']
BASE_TO_IDX = {b: i for i, b in enumerate(BASES)}

def rc_base(b: str) -> str:
    rc_map = {'A':'T','T':'A','C':'G','G':'C'}
    return rc_map[b]

def reverse_complement(seq: str) -> str:
    return ''.join(rc_base(b) for b in seq[::-1])

class VariableLengthMotifEvaluator:
    def __init__(self, background_freq: np.ndarray = None):
        """
        初始化可变长度motif评估器
        
        参数:
        background_freq: 背景频率 [A, C, G, T]
        """
        self.nucleotides = ['A', 'C', 'G', 'T']
        
        # 设置背景频率
        if background_freq is None:
            self.background_freq = np.array([0.25, 0.25, 0.25, 0.25])
        else:
            self.background_freq = np.array(background_freq)
    
    def _safe_to_numpy(self, data: Any) -> np.ndarray:
        """安全转换为numpy数组"""
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        elif isinstance(data, list):
            return np.array(data)
        return data
    
    def _process_variable_length_ppm(self, ppw_motif_list: List[np.ndarray]) -> List[np.ndarray]:
        """处理可变长度的PPM矩阵"""
        processed_ppw = []
        for ppw in ppw_motif_list:
            if isinstance(ppw, torch.Tensor):
                ppw = ppw.detach().cpu().numpy()
            if isinstance(ppw, list):
                ppw = np.array(ppw)
            # 确保形状为 [4, length]
            if ppw.ndim == 2 and ppw.shape[0] == 4:
                processed_ppw.append(ppw)
            elif ppw.ndim == 2 and ppw.shape[1] == 4:
                processed_ppw.append(ppw.T)  # 转置
            else:
                raise ValueError(f"无法处理的PPM形状: {ppw.shape}")
        
        return processed_ppw
    
    def evaluate_motif_performance(self,
                                 ppm_model: Union[torch.Tensor, np.ndarray],
                                 ppw_motif_list: List[Union[torch.Tensor, np.ndarray]],
                                 labels: Union[torch.Tensor, np.ndarray],
                                 motif_names: Optional[List[str]] = None,
                                 chr = None,
                                 start_pos = None,
                                 end_pos = None) -> Dict[str, float]:
        """
        评估可变长度motif识别性能
        
        参数:
        ppm_model: 模型预测的PPM, shape [B, 1024, 4]
        ppw_motif_list: 真实motif的PPM列表, 每个元素shape [4, length_i]
        labels: motif位置标签, shape [B, 1024]
        motif_names: motif名称列表
        """
        # 转换数据
        ppm_np = self._safe_to_numpy(ppm_model)
        labels_np = self._safe_to_numpy(labels)
        
        # 处理可变长度的PPM
        true_ppw_list = self._process_variable_length_ppm(ppw_motif_list)
        
        batch_size, seq_len, _ = ppm_np.shape
        
        if len(true_ppw_list) != batch_size:
            raise ValueError(f"PPM数量({len(true_ppw_list)})与批次大小({batch_size})不匹配")
        
        results = {
            'per_motif_results': [],
            'overall_metrics': {}
        }
        
        # 对每个序列单独评估
        for i in range(batch_size):
            motif_result = self._evaluate_single_sequence(
                ppm_np[i],  # [1024, 4]
                true_ppw_list[i],  # [4, length_i]
                labels_np[i],  # [1024]
                motif_name=motif_names[i] if motif_names else f"motif_{i}",
                chr = chr[i],
                start_pos = start_pos[i],
                end_pos = end_pos[i]
            )
            results['per_motif_results'].append(motif_result)
        
        # 计算总体指标
        results['overall_metrics'] = self._compute_overall_metrics(results['per_motif_results'])
        
        return results
    
    def _evaluate_single_sequence(self,
                                 pred_ppm: np.ndarray,
                                 true_ppw: np.ndarray,
                                 labels: np.ndarray,
                                 motif_name: str,
                                 chr = None,
                                 start_pos = None,
                                 end_pos = None) -> Dict[str, float]:
        """评估单个序列的motif识别性能"""
        motif_len = true_ppw.shape[1]
        seq_len = pred_ppm.shape[0]
        result_save_path = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/motif/indentify_motif_result_922.csv"
        result = {
            'motif_name': motif_name,
            'motif_length': motif_len,
            'sequence_length': seq_len,
            'chr' : chr,
            'start' : start_pos,
            'end' : end_pos,
            'pwm_ref':true_ppw
        }
        #print(f"pred_ppm shape in valuate_single_sequence 1024x4 is :{pred_ppm.shape}")
        # 1. 滑动窗口相似度评估
        similarity_metrics = self._evaluate_sliding_similarity(pred_ppm, true_ppw, labels)
        result.update(similarity_metrics)
        
        # 2. 最佳匹配评估
        #best_match_metrics = self._evaluate_best_match(pred_ppm, true_ppw, labels)
        #result.update(best_match_metrics)
        
        # 3. 检测性能评估
        #detection_metrics = self._evaluate_detection_performance(pred_ppm, true_ppw, labels)
        #result.update(detection_metrics)
        
        # 4. 信息内容评估
        #ic_metrics = self._evaluate_information_content(pred_ppm, true_ppw, labels)
        #result.update(ic_metrics)
        
        try:
            #pd.DataFrame.from_dict(result, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)
            pd.DataFrame([result]).to_csv(result_save_path, mode='a+', header=False, index=False)
        except:
            logger.info(f" pred_results['ref'] lenth is: {len(result['motif_name'])}")
        return result
    
    def _evaluate_sliding_similarity(self,
                                   pred_ppm: np.ndarray,
                                   true_ppw: np.ndarray,
                                   labels: np.ndarray) -> Dict[str, float]:
        """评估滑动窗口相似度"""
        motif_len = true_ppw.shape[1]
        seq_len = pred_ppm.shape[0]
        
        similarities = []
        motif_region_sims = []
        background_sims = []
        
        # 找到真实motif位置
        true_positions = np.where(labels == 1)[0]
        true_start = true_positions[0] if len(true_positions) > 0 else -1
        true_end = true_positions[-1] + 1 if len(true_positions) > 0 else -1

        best_similarity = -1
        best_start = -1

        position_scores = np.zeros(seq_len)

        true_ic = self._calculate_information_content(true_ppw)
        pred_ic = self._calculate_information_content(pred_ppm.T)  # 转置以匹配形状
        
        ic_correlations = []
        ic_errors = []
        for start in range(seq_len - motif_len + 1):

            window = pred_ppm[start:start + motif_len, :]

            
            # 计算相似度
            similarity = self._calculate_ppm_similarity(window.T, true_ppw)  # 转置以匹配形状

            similarities.append(similarity)
            
            # 判断是否在motif区域
            if true_start != -1 and start <= true_start and start + motif_len >= true_end:
                motif_region_sims.append(similarity)
            else:
                background_sims.append(similarity)

            
            if similarity > best_similarity:
                best_similarity = similarity
                best_start = start
                pred_pwm_report = window.T
           
            # 将得分分配给窗口中心区域
            center_start = start + motif_len // 4
            center_end = min(start + 3 * motif_len // 4, seq_len)
            for pos in range(center_start, center_end):
                position_scores[pos] = max(position_scores[pos], similarity)

            window_ic = pred_ic[start:start + motif_len]
            if len(window_ic) == len(true_ic):
                try:
                    corr = pearsonr(window_ic, true_ic)[0]
                    error = np.mean(np.abs(window_ic - true_ic))
                    ic_correlations.append(corr)
                    ic_errors.append(error)
                except:
                    continue
        
        position_error = self._calculate_position_error(best_start, motif_len, true_positions)
        
        # 检查是否检测到motif
        detected = self._check_detection(best_start, motif_len, true_positions)

        # 计算AUROC和AUPRC
        try:
            auroc = roc_auc_score(labels, position_scores)
            auprc = average_precision_score(labels, position_scores)
            
            # 找到最佳F1分数
            precision, recall, thresholds = precision_recall_curve(labels, position_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
            best_f1 = np.max(f1_scores)
            
        except Exception as e:
            logger.warning(f"计算检测指标时出错: {e}")
            auroc = auprc = best_f1 = 0.0
        
        
        
        return {
            'pwm_model':pred_pwm_report,
            'max_similarity': np.max(similarities) if similarities else 0,
            'mean_similarity': np.mean(similarities) if similarities else 0,
            'motif_region_similarity': np.mean(motif_region_sims) if motif_region_sims else 0,
            'background_similarity': np.mean(background_sims) if background_sims else 0,
            'signal_to_noise_ratio': (np.mean(motif_region_sims) / (np.mean(background_sims) + 1e-10) 
                                    if motif_region_sims and background_sims else 0),
            'best_match_similarity': best_similarity,
            'best_start_position': best_start,
            'position_error': position_error,
            'detected': int(detected),
            'auroc': auroc,
            'auprc': auprc,
            'best_f1_score': best_f1,
            'ic_correlation_mean': np.mean(ic_correlations) if ic_correlations else 0,
            'ic_absolute_error_mean': np.mean(ic_errors) if ic_errors else 0
        }
    
    def _calculate_ppm_similarity(self, ppm1: np.ndarray, ppm2: np.ndarray) -> float:
        """计算两个PPM矩阵的相似度"""
        try:
            # 确保形状一致 [4, length]
            min_len = min(ppm1.shape[1], ppm2.shape[1])
            ppm1_trunc = ppm1[:, :min_len]
            ppm2_trunc = ppm2[:, :min_len]

            # 计算皮尔逊相关系数
            flat1 = ppm1_trunc.flatten()
            flat2 = ppm2_trunc.flatten()

            if len(flat1) > 1:
                corr, _ = pearsonr(flat1, flat2)
                return max(corr, 0)  # 确保非负
            return 0.0
        except:
            return 0.0
    
    def _evaluate_best_match(self,
                           pred_ppm: np.ndarray,
                           true_ppw: np.ndarray,
                           labels: np.ndarray) -> Dict[str, float]:
        """评估最佳匹配"""
        motif_len = true_ppw.shape[1]
        seq_len = pred_ppm.shape[0]
        
        best_similarity = -1
        best_start = -1
        
        # 找到最佳匹配位置
        for start in range(seq_len - motif_len + 1):
            window = pred_ppm[start:start + motif_len, :]
            similarity = self._calculate_ppm_similarity(window.T, true_ppw)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_start = start
        
        # 计算位置精度
        true_positions = np.where(labels == 1)[0]
        position_error = self._calculate_position_error(best_start, motif_len, true_positions)
        
        # 检查是否检测到motif
        detected = self._check_detection(best_start, motif_len, true_positions)
        
        return {
            'best_match_similarity': best_similarity,
            'best_start_position': best_start,
            'position_error': position_error,
            'detected': int(detected)
        }
    
    def _calculate_position_error(self, pred_start: int, motif_len: int, true_positions: np.ndarray) -> float:
        """计算位置误差"""
        if len(true_positions) == 0:
            return float('inf')
        
        true_start = true_positions[0]
        true_end = true_positions[-1] + 1
        true_center = (true_start + true_end) / 2
        
        pred_center = pred_start + motif_len / 2
        
        return abs(pred_center - true_center)
    
    def _check_detection(self, pred_start: int, motif_len: int, true_positions: np.ndarray) -> bool:
        """检查是否检测到motif"""
        if len(true_positions) == 0:
            return False
        
        true_start = true_positions[0]
        true_end = true_positions[-1] + 1
        
        # 检查重叠
        pred_end = pred_start + motif_len
        overlap = max(0, min(pred_end, true_end) - max(pred_start, true_start))
        
        # 如果重叠超过motif长度的一半，则认为检测到
        return overlap >= min(motif_len, true_end - true_start) / 2
    
    def _evaluate_detection_performance(self,
                                      pred_ppm: np.ndarray,
                                      true_ppw: np.ndarray,
                                      labels: np.ndarray) -> Dict[str, float]:
        """评估检测性能"""
        motif_len = true_ppw.shape[1]
        seq_len = pred_ppm.shape[0]
        
        # 计算每个位置的得分
        position_scores = np.zeros(seq_len)
        
        for start in range(seq_len - motif_len + 1):
            window = pred_ppm[start:start + motif_len, :]
            similarity = self._calculate_ppm_similarity(window.T, true_ppw)
            
            # 将得分分配给窗口中心区域
            center_start = start + motif_len // 4
            center_end = min(start + 3 * motif_len // 4, seq_len)
            for pos in range(center_start, center_end):
                position_scores[pos] = max(position_scores[pos], similarity)
        
        # 计算AUROC和AUPRC
        try:
            auroc = roc_auc_score(labels, position_scores)
            auprc = average_precision_score(labels, position_scores)
            
            # 找到最佳F1分数
            precision, recall, thresholds = precision_recall_curve(labels, position_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
            best_f1 = np.max(f1_scores)
            
        except Exception as e:
            logger.warning(f"计算检测指标时出错: {e}")
            auroc = auprc = best_f1 = 0.0
        
        return {
            'auroc': auroc,
            'auprc': auprc,
            'best_f1_score': best_f1
        }
    
    def _calculate_information_content(self, ppm: np.ndarray) -> np.ndarray:
        """计算信息内容"""
        ppm = np.clip(ppm, 1e-10, 1.0)
        entropy = -np.sum(ppm * np.log2(ppm), axis=0)
        return 2 - entropy  # 最大2 bits
    
    def _evaluate_information_content(self,
                                    pred_ppm: np.ndarray,
                                    true_ppw: np.ndarray,
                                    labels: np.ndarray) -> Dict[str, float]:
        """评估信息内容"""
        true_ic = self._calculate_information_content(true_ppw)
        motif_len = true_ppw.shape[1]
        seq_len = pred_ppm.shape[0]
        
        pred_ic = self._calculate_information_content(pred_ppm.T)  # 转置以匹配形状
        
        ic_correlations = []
        ic_errors = []
        
        # 滑动窗口比较IC
        for start in range(seq_len - motif_len + 1):
            window_ic = pred_ic[start:start + motif_len]
            if len(window_ic) == len(true_ic):
                try:
                    corr = pearsonr(window_ic, true_ic)[0]
                    error = np.mean(np.abs(window_ic - true_ic))
                    ic_correlations.append(corr)
                    ic_errors.append(error)
                except:
                    continue
        
        return {
            'ic_correlation_mean': np.mean(ic_correlations) if ic_correlations else 0,
            'ic_absolute_error_mean': np.mean(ic_errors) if ic_errors else 0
        }
    
    def _compute_overall_metrics(self, per_motif_results: List[Dict]) -> Dict[str, float]:
        """计算总体指标"""
        metrics = {
            'avg_max_similarity': np.mean([r['max_similarity'] for r in per_motif_results]),
            'avg_motif_region_similarity': np.mean([r['motif_region_similarity'] for r in per_motif_results]),
            'avg_signal_to_noise_ratio': np.mean([r['signal_to_noise_ratio'] for r in per_motif_results]),
            'avg_best_match_similarity': np.mean([r['best_match_similarity'] for r in per_motif_results]),
            'detection_rate': np.mean([r['detected'] for r in per_motif_results]),
            'avg_position_error': np.mean([r['position_error'] for r in per_motif_results if r['position_error'] != float('inf')]),
            'avg_auroc': np.mean([r['auroc'] for r in per_motif_results]),
            'avg_auprc': np.mean([r['auprc'] for r in per_motif_results]),
            'avg_f1_score': np.mean([r['best_f1_score'] for r in per_motif_results]),
            'avg_ic_correlation': np.mean([r['ic_correlation_mean'] for r in per_motif_results])
        }
        
        return metrics
    
    def print_detailed_report(self, results: Dict[str, Any]):
        """打印详细评估报告"""
        overall = results['overall_metrics']
        per_motif = results['per_motif_results']
        
        print(f"\n{'='*60}")
        print(f"可变长度Motif识别性能评估报告")
        print(f"{'='*60}")
        
        print(f"\n总体性能指标:")
        print(f"  平均最大相似度: {overall['avg_max_similarity']:.4f}")
        print(f"  平均motif区域相似度: {overall['avg_motif_region_similarity']:.4f}")
        print(f"  平均信噪比: {overall['avg_signal_to_noise_ratio']:.4f}")
        print(f"  平均最佳匹配相似度: {overall['avg_best_match_similarity']:.4f}")
        print(f"  检测率: {overall['detection_rate']:.4f}")
        print(f"  平均位置误差: {overall['avg_position_error']:.2f} bp")
        print(f"  平均AUROC: {overall['avg_auroc']:.4f}")
        print(f"  平均AUPRC: {overall['avg_auprc']:.4f}")
        print(f"  平均F1分数: {overall['avg_f1_score']:.4f}")
        print(f"  平均IC相关性: {overall['avg_ic_correlation']:.4f}")
        
        print(f"\n各Motif详细结果:")
        for i, motif_result in enumerate(per_motif):
            print(f"\n  {motif_result['motif_name']} (长度: {motif_result['motif_length']}):")
            print(f"    最大相似度: {motif_result['max_similarity']:.4f}")
            print(f"    检测结果: {'成功' if motif_result['detected'] else '失败'}")
            print(f"    位置误差: {motif_result['position_error']:.2f} bp")
            print(f"    AUROC: {motif_result['auroc']:.4f}")


def indentify_motif():

    ############################################################################
    # config model end
    ############################################################################
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        model_max_length = 1024,
        add_bos_token = False,
        add_eos_token = False,
    )) 
    rng = np.random.RandomState(training_args.seed)
    pwm_noise_sigma: float = 0.4,
    tokenizer = tokenization.tokenizer
    ############################################################################
    # config model start
    ############################################################################
    d_model = training_args.model_embedding_dim
    d_intermediate = d_model * 2
    # NOTE: this is the number of layers in the backbone
    lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers 
    #n_layers = training_args.model_n_layers                  # recommended a number that is divisible by 4                       
    ssm_headdim = d_model // 8 
    assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"

    attn_num_heads = 8
    attn_head_dim = d_model // attn_num_heads
    attn_rotary_emb_dim = min(attn_head_dim, 64)    # 64 is the max rotary emb dim

    # if bidirectional is True, then using MLM
    bidirectional = True

    # MOE layer config
    moe_num_experts = training_args.model_moe_num_experts
    moe_num_experts_per_tok = training_args.model_moe_num_experts_per_tok
    router_aux_loss_coef=training_args.model_router_aux_loss_coef

    input_embedding_cfg = GenoMixInputEmbeddingConfig(
        use_tabular_embedding=False,
    )
    bidirectional_cfg = GenoMixMamba2BiDirectionalConfig(
        bidirectional=bidirectional,
        bidirectional_strategy='add',
    )

    long_term_cfg = GenoMixLongTermConfig(
        # enable_long_term= True if model_max_length > 2014 * 10 else False,
        # lt_conv_sampling_rate=model_max_length // (1024 * 10),
        lt_conv_sampling_rate=training_args.model_lt_sampling_rate,   # conv1d kernel size 
        lt_init_encoder_d_intermediate=d_intermediate,
        lt_conv_groups= d_model,
        lt_conv_ds_kernel_size = training_args.model_lt_conv_ds_kernel_size,
        lt_conv_bias = False,
    )

    ssm_cfg = GenoMixMamba2SSMConfig(
        d_state=64,
        headdim=ssm_headdim,
    )
    attn_cfg = GenoMixAttnConfig(
        num_heads=attn_num_heads,
        head_dim=attn_head_dim,
        rotary_emb_dim=attn_rotary_emb_dim,
    )
    moe_cfg = GenoMixMoEConfig(
        moe_num_experts=moe_num_experts,
        moe_num_experts_per_tok=moe_num_experts_per_tok,
        moe_d_intermediate=d_intermediate,
    )
    initializer_cfg = GenoMixMamba2InitializerConfig(
        initializer_range=0.1,
        rescale_prenorm_residual=True,
    )
    downstreaming_task_cfg = GenoMixDwonstreamingTaskConfig(
        hidden_dropout_prob=0.1,
    )


    attn_layer_idx = []
    ffn_layer_idx = []
    moe_layer_idx = []

    # add attn layers 
    attn_layer_idx_interval = 4             # default 4
    ffn_idx_in_block_divisible_by = 1       # default 2, None means only attn layer has ffn layer
    moe_idx_in_block_divisible_by = 4       # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

    assert attn_layer_idx_interval >= moe_idx_in_block_divisible_by, 'MoE layer index must be less than Attn layer index'

    if attn_layer_idx_interval is not None and isinstance(attn_layer_idx_interval, int):
        idx1 = np.arange(0, n_layers, attn_layer_idx_interval)[1:]
        idx2 = np.arange(0, len(idx1))
        attn_idx = idx1 + idx2
        attn_idx = attn_idx[attn_idx<n_layers]
        attn_layer_idx = attn_idx.tolist()
        ffn_layer_idx = copy.deepcopy(attn_layer_idx)   # each attn layer must be followed by a ffn layer


    # mamba2 layer block idx
    extend_idx = np.array([-1] + attn_layer_idx + [n_layers])
    backbone_block_idx_start = extend_idx[:-1] + 1
    backbone_block_idx_end_inclusive = extend_idx[1:] - 1
    backbone_blocks_idx = tuple(zip(backbone_block_idx_start, backbone_block_idx_end_inclusive)) 
    end_1, end_2 = backbone_blocks_idx[-1]
    if end_1 > end_2:
        backbone_blocks_idx = backbone_blocks_idx[:-1]

    for layer_idx_start, layer_idx_end in backbone_blocks_idx:
        i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
        if layer_idx_start < n_layers:
            if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
                i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
                moe_layer_idx.extend(i_moe_idx.tolist())
            if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
                i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
                ffn_layer_idx.extend(i_ffn_idx.tolist())
    ffn_layer_idx = (np.array(ffn_layer_idx)[~np.in1d(np.array(ffn_layer_idx), np.array(moe_layer_idx))]).tolist()
    if len(ffn_layer_idx) > 0 and len(moe_layer_idx)>0:
        ffn_layer_idx = list(set(ffn_layer_idx)-set(moe_layer_idx))
        ffn_layer_idx = sorted(ffn_layer_idx)
        moe_layer_idx = sorted(moe_layer_idx)

    logger.info(f"number of layers: {n_layers}")
    logger.info(f"backbone_blocks_idx (end inclusive): {backbone_blocks_idx}")
    logger.info(f"attn_layer_idx: {attn_layer_idx}")
    logger.info(f"ffn_layer_idx: {ffn_layer_idx}")
    logger.info(f"moe_layer_idx: {moe_layer_idx}")

    genomix_config = GenoMixConfig(
        vocab_size=tokenization.tokenizer.vocab_size,
        d_model =d_model,
        d_intermediate=d_intermediate,
        n_layers = n_layers,

        enable_long_term= training_args.model_enable_lt_sampling,
        lt_pre_n_layers=lt_pre_n_layers,
        lt_post_n_layers=lt_post_n_layers,

        pad_token_id=tokenization.tokenizer.pad_token_id,
        bos_token_id=tokenization.tokenizer.bos_token_id,
        eos_token_id=tokenization.tokenizer.eos_token_id,

        attn_layer_idx = attn_layer_idx,
        ffn_enable_layer_idx = ffn_layer_idx,
        moe_layer_idx=moe_layer_idx,

        router_aux_loss_coef = router_aux_loss_coef,

        output_hidden_states = False,
        output_router_logits=True if len(moe_layer_idx)>0 else False,

        is_causal=not bidirectional,

        input_embedding_cfg=input_embedding_cfg.to_dict(),
        bidirectional_cfg=bidirectional_cfg.to_dict(),
        long_term_cfg=long_term_cfg.to_dict(),
        
        ssm_cfg=ssm_cfg.to_dict(),
        attn_cfg=attn_cfg.to_dict(),
        moe_cfg=moe_cfg.to_dict(),
        initializer_cfg=initializer_cfg.to_dict(),
        downstreaming_task_cfg = downstreaming_task_cfg.to_dict(),
    )

    logger.info(f"GenoMix config: \n{genomix_config.to_json_string(use_diff=True)}")  
    ####################################################################
    # Load dataset
    ####################################################################
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/Jaspar"
    logger.info(f"Start generate dataset for {tokenized_dataset_dir}")
    clm_tokenized_ds = load_from_disk(tokenized_dataset_dir)
    logger.info(f"generate finetune  dataset is {clm_tokenized_ds}")
    num_process = 4 
    test_dataset = clm_tokenized_ds["train"]

    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" #"/home/share/huadjyin/home/xiaodefu/project/genomix/model_output/combine_T2T/genomix-masked_lm-1024-sr2-ks2-downsample/checkpoint-3500"

    if model_pretraied_local_path != "":
        model = GenoMixForMaskedLM.from_pretrained(
            model_pretraied_local_path,
            config=genomix_config,
            local_files_only=True,
        )

    model.config.use_cache = False
    model.to(training_args.device)
    
    
 
    logger.info(f"finetuning model size: {sum(t.numel() for t in model.parameters())/1000**2:.1f}M parameters")
    
    class DataCollatorForMotif(DataCollatorForLanguageModeling):       
        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:  

            input_ids = [example["input_ids"] for example in examples]
            input_ids = torch.tensor(input_ids, dtype=torch.long)

            labels = torch.tensor([example["mtf_labels"] for example in examples], dtype=torch.long)
            ppm_matrix = [example["ppm_matrix"] for example in examples]
            pwm_matrix = [example["pwm_matrix"] for example in examples]
            chromosome = [example["chr"] for example in examples]
            motif_name = [example["motif_name"] for example in examples]
            start = [example["start"] for example in examples]
            end = [example["end"] for example in examples]
            batch = {
                "input_ids": input_ids,
                "labels": labels,
                "ppm_matrix":pwm_matrix,
                "chromosome": chromosome,
                "motif_name": motif_name,
                "start":start,
                "end":end
            }
            return batch 
        
    data_collator = DataCollatorForMotif(tokenization.tokenizer)
    
    sampler = DistributedSampler(
        test_dataset,
        num_replicas=torch.distributed.get_world_size(),  # GPU总数
        rank=torch.distributed.get_rank(),                # 当前GPU的rank
        shuffle=False
        )
    dataloader = DataLoader(test_dataset, batch_size=1200, shuffle=False, collate_fn=data_collator, num_workers=num_process, sampler=sampler)
    
    i=0
    all_preds = []
    all_acc = []
    all_trues = []
    all_MC = []
    all_chr = []
    all_pos = []
    all_ref = []
    all_alt = []
    model.eval()
    evaluator = VariableLengthMotifEvaluator()
    for batch in dataloader:
        labels = batch['labels']
        input_ids = batch['input_ids'].to(training_args.device)
        ppm_matrix = batch['ppm_matrix']
        motif_name = batch['motif_name']
        chromosome = batch['chromosome']
        start = batch['start']
        end = batch['end']
        with torch.no_grad():
            output = model(input_ids=input_ids,  return_dict=True)
        if isinstance(output, tuple):
            print(f"alt_out is tuple")
            output = output[0]
        logits = output.logits
        logits = logits[:, :, :4]
        logits = F.softmax(logits, dim=-1) 
        logits = logits.cpu()
        background = np.array([0.25, 0.25, 0.25, 0.25])
        background = background.reshape(1, 1, 4)
        pwd_logits = np.log2((logits + 1e-16) / background)
        # Evaluate
        i +=1


        results = evaluator.evaluate_motif_performance(
        ppm_model=pwd_logits,
        ppw_motif_list=ppm_matrix,
        labels=labels,
        motif_names=motif_name,
        chr = chromosome,
        start_pos = start,
        end_pos = end
    )
        print(f"finished total samples is :{i*1500}")
        '''
        for k,v in results.items():
            if k == 'pwm_similarity':
                print(f"  pwm_similarity.best_score: {v['best_score']:.4f}, offset: {v['best_offset']}, rc:{v['best_is_rc']}")
            else:
                print(f"  {k}: {v}")
        
        # Plot example PWMs (reference and model)
        fig, axes = plt.subplots(1, 2, figsize=(10,4))
        for ax, pwm, title in zip(axes, [pwm_ref, pwm_model], ["Reference PWM", "Model PWM"]):
            # Simple stacked bar per column to visualize probabilities
            Lp = pwm.shape[0]
            x = np.arange(Lp)
            bottom = np.zeros(Lp)
            for b_idx, base in enumerate(BASES):
                vals = pwm[:, b_idx]
                ax.bar(x, vals, bottom=bottom, label=base)
                bottom += vals
            ax.set_title(title)
            ax.set_xlabel("Position")
            ax.set_ylabel("Probability")
            ax.set_xticks(x)
        axes[0].legend(loc='upper right', bbox_to_anchor=(1.5,1))
        plt.tight_layout()
        plt.savefig(f'image/motif/6class_AUC_v41_masked.jpg')






        
        preds = F.softmax(logits, dim=-1)
        labels = labels.reshape(-1)
        preds = preds.reshape(-1, preds.shape[-1])
        preds_acc = preds.argmax(dim=-1)
        preds_acc = preds_acc.reshape(-1) 

        labels_mask = labels != -100
        labels = labels[labels_mask]
        preds =  preds[labels_mask]
        preds_acc = preds_acc[labels_mask]

        all_preds.append(preds.numpy())
        all_acc.append(preds_acc.numpy())
        all_trues.append(labels.numpy())
        all_MC.append(batch['MC'])
        all_chr.append(batch['chr'])
        all_pos.append(batch['pos'])
        all_ref.append(batch['ref'])
        all_alt.append(batch['alt'])

        metric = evaluate.load("/home/share/huadjyin/home/xiaodefu/project/genomix/training/metrics/accuracy")
        
        accuracy = metric.compute(predictions=preds_acc, references=labels)
        auc_score = roc_auc_score(labels, preds[:,1], multi_class='ovr')
        f1 = f1_score(labels, preds_acc, average='weighted') 
        recall =recall_score(labels, preds_acc, average='weighted')
        #print(f'auc = {auc} \n f1 = {f1}')
        mcc = matthews_corrcoef(labels, preds_acc)
        logger.info(f"accuracy: {accuracy['accuracy']} , auc: {auc_score} , f1:{f1} ,mcc:  {mcc}, recall_score:{recall}")
        
    total_preds = [None for _ in range(num_process)]
    total_accs = [None for _ in range(num_process)]
    total_trues = [None for _ in range(num_process)]
    total_MC = [None for _ in range(num_process)]
    total_chr = [None for _ in range(num_process)]
    total_pos = [None for _ in range(num_process)]
    total_ref = [None for _ in range(num_process)]
    total_alt = [None for _ in range(num_process)]
    torch.distributed.gather_object(
        all_preds,
        total_preds if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_acc,
        total_accs if training_args.local_rank == 0 else None,
        dst=0
    )   
    torch.distributed.gather_object(
        all_trues,
        total_trues if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_MC,
        total_MC if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_chr,
        total_chr if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_pos,
        total_pos if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_ref,
        total_ref if training_args.local_rank == 0 else None,
        dst=0
    ) 
    torch.distributed.gather_object(
        all_alt,
        total_alt if training_args.local_rank == 0 else None,
        dst=0
    ) 
    if training_args.local_rank == 0:
        # 合并结果并保持原始顺序
        combined_trues = []
        combined_accs = []
        combined_preds = []
        combined_MC  = []
        combined_chr = []
        combined_pos = []
        combined_ref = []
        combined_alt = []
        combined_trues = [pred for sublist in total_trues for pred in sublist]
        combined_accs = [pred for sublist in total_accs for pred in sublist]
        combined_preds = [pred for sublist in total_preds for pred in sublist]
        combined_MC = [pred for sublist in total_MC for pred in sublist]
        combined_chr = [pred for sublist in total_chr for pred in sublist]
        combined_pos = [pred for sublist in total_pos for pred in sublist]
        combined_ref = [pred for sublist in total_ref for pred in sublist]
        combined_alt = [pred for sublist in total_alt for pred in sublist]

    
        final_true = np.concatenate(combined_trues)
        final_pred = np.concatenate(combined_preds)
        final_acc = np.concatenate(combined_accs)
        final_MC = np.concatenate(combined_MC)
        final_chr = np.concatenate(combined_chr)
        final_pos = np.concatenate(combined_pos)
        final_ref = np.concatenate(combined_ref)
        final_alt = np.concatenate(combined_alt)
        
        total_acc = metric.compute(predictions=final_acc, references=final_true)['accuracy']
        total_auc = roc_auc_score(final_true, final_pred[:,1])
        total_f1 = f1_score(final_true, final_acc, average='weighted')
        total_mcc = matthews_corrcoef(final_true, final_acc)
        total_recall = recall_score(final_true, final_acc, average='weighted')
        logger.info(f"vals datasets totale metrics is below:")
        logger.info(f"整体准确率:{total_acc}")
        logger.info(f"整体AUC: {total_auc}")
        logger.info(f"整体f1: {total_f1}")
        logger.info(f"整体recall: {total_recall}")
        logger.info(f"整体mcc: {total_mcc }")
        
        with open('finetune_output/v4_clnsig_unmask_minus_815/output_prediction_vali_825.csv', 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['chr', 'pos', 'ref', 'alt', 'prediction', 'probability', 'MC'])
            for i in range(len(final_true)):
        '''  
        '''
                num_chrom = final_chrom[i][3:]
                if num_chrom == 'M':
                    num_chrom = 'MT'
                
                try:
                    MC = ''
                    for record in vcf_reader.fetch(num_chrom , final_pos[i]-1, final_pos[i]):  # pysam的pos是0-based
                        #if record.pos == final_pos[i]:
                        #    if 'MC' in record.info.keys():
                        #        MC = record.info['MC'][0].split('|')[1]
                        #    else:
                        #        MC = ''
                        if record.info['CLNVC'] == 'single_nucleotide_variant' and 'MC' in record.info.keys():
                            MC = record.info['MC'][0].split('|')[1]
                    if MC =='':
                        logger.info(f"{num_chrom}号染色体的{final_pos[i]-1} MC 没有查到")
                except ValueError:
                    print(f"Warning: 染色体 {num_chrom} 不存在于VCF文件中")
                except KeyError:
                    print(f"Warning: 位置 {num_chrom}:{final_pos[i]} 未找到匹配变异")
        '''
        '''    
                writer.writerow([final_chr[i], final_pos[i], final_ref[i], final_alt[i], 'Benign' if final_acc[i] == 0 else 'Pathogenic', final_pred[i], final_MC[i]])

        
        cm = confusion_matrix(final_true, final_acc, normalize='true')
        print("Confusion Matrix:\n", cm)
        
        # 绘制混淆矩阵
        disp = ConfusionMatrixDisplay(confusion_matrix=cm*100, display_labels=['benign', 'pathogenic'])
        fig, ax = plt.subplots(figsize=(8, 6))
        disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='.2f')
        #disp.plot(cmap=plt.cm.Blues)
        for text in disp.text_.ravel():
            text.set_text(text.get_text() + "%")
        plt.title('Confusion Matrix  For Identifying CLNSIG ')
        #plt.show()
        plt.savefig(f'finetune_output/v4_clnsig_unmask_minus_815/confusion_matrix_merge_vali_825.jpg')

        n_classes = final_pred.shape[1]
        fpr, tpr, _ = roc_curve(final_true, final_pred[:,1])
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label='ROC curve (AUC = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') 
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        #plt.show()
        plt.savefig(f'finetune_output/v4_clnsig_unmask_minus_815/auc_merge_vali_825.jpg')
        '''  

def get_ppm_bymotifpos(key):
    ############################################################################
    # config model start
    ############################################################################
    d_model = training_args.model_embedding_dim
    d_intermediate = d_model * 2
    # NOTE: this is the number of layers in the backbone
    lt_pre_n_layers, n_layers, lt_post_n_layers = training_args.model_n_layers 
    #n_layers = training_args.model_n_layers                  # recommended a number that is divisible by 4                       
    ssm_headdim = d_model // 8 
    assert d_model / ssm_headdim % 8 == 0, "d_model / ssm_headdim % 8 != 0"

    attn_num_heads = 8
    attn_head_dim = d_model // attn_num_heads
    attn_rotary_emb_dim = min(attn_head_dim, 64)    # 64 is the max rotary emb dim

    # if bidirectional is True, then using MLM
    bidirectional = True

    # MOE layer config
    moe_num_experts = training_args.model_moe_num_experts
    moe_num_experts_per_tok = training_args.model_moe_num_experts_per_tok
    router_aux_loss_coef=training_args.model_router_aux_loss_coef

    input_embedding_cfg = GenoMixInputEmbeddingConfig(
        use_tabular_embedding=False,
    )
    bidirectional_cfg = GenoMixMamba2BiDirectionalConfig(
        bidirectional=bidirectional,
        bidirectional_strategy='add',
    )

    long_term_cfg = GenoMixLongTermConfig(
        # enable_long_term= True if model_max_length > 2014 * 10 else False,
        # lt_conv_sampling_rate=model_max_length // (1024 * 10),
        lt_conv_sampling_rate=training_args.model_lt_sampling_rate,   # conv1d kernel size 
        lt_init_encoder_d_intermediate=d_intermediate,
        lt_conv_groups= d_model,
        lt_conv_ds_kernel_size = training_args.model_lt_conv_ds_kernel_size,
        lt_conv_bias = False,
    )

    ssm_cfg = GenoMixMamba2SSMConfig(
        d_state=64,
        headdim=ssm_headdim,
    )
    attn_cfg = GenoMixAttnConfig(
        num_heads=attn_num_heads,
        head_dim=attn_head_dim,
        rotary_emb_dim=attn_rotary_emb_dim,
    )
    moe_cfg = GenoMixMoEConfig(
        moe_num_experts=moe_num_experts,
        moe_num_experts_per_tok=moe_num_experts_per_tok,
        moe_d_intermediate=d_intermediate,
    )
    initializer_cfg = GenoMixMamba2InitializerConfig(
        initializer_range=0.1,
        rescale_prenorm_residual=True,
    )
    downstreaming_task_cfg = GenoMixDwonstreamingTaskConfig(
        hidden_dropout_prob=0.1,
    )


    attn_layer_idx = []
    ffn_layer_idx = []
    moe_layer_idx = []

    # add attn layers 
    attn_layer_idx_interval = 4             # default 4
    ffn_idx_in_block_divisible_by = 1       # default 2, None means only attn layer has ffn layer
    moe_idx_in_block_divisible_by = 4       # default 4, if ffn_idx_in_block ==  moe_idx_in_block, we will just use moe_in_block_idx

    assert attn_layer_idx_interval >= moe_idx_in_block_divisible_by, 'MoE layer index must be less than Attn layer index'

    if attn_layer_idx_interval is not None and isinstance(attn_layer_idx_interval, int):
        idx1 = np.arange(0, n_layers, attn_layer_idx_interval)[1:]
        idx2 = np.arange(0, len(idx1))
        attn_idx = idx1 + idx2
        attn_idx = attn_idx[attn_idx<n_layers]
        attn_layer_idx = attn_idx.tolist()
        ffn_layer_idx = copy.deepcopy(attn_layer_idx)   # each attn layer must be followed by a ffn layer


    # mamba2 layer block idx
    extend_idx = np.array([-1] + attn_layer_idx + [n_layers])
    backbone_block_idx_start = extend_idx[:-1] + 1
    backbone_block_idx_end_inclusive = extend_idx[1:] - 1
    backbone_blocks_idx = tuple(zip(backbone_block_idx_start, backbone_block_idx_end_inclusive)) 
    end_1, end_2 = backbone_blocks_idx[-1]
    if end_1 > end_2:
        backbone_blocks_idx = backbone_blocks_idx[:-1]

    for layer_idx_start, layer_idx_end in backbone_blocks_idx:
        i_range = np.arange(0, layer_idx_end+1-layer_idx_start) + 1
        if layer_idx_start < n_layers:
            if moe_idx_in_block_divisible_by is not None and isinstance(moe_idx_in_block_divisible_by, int):
                i_moe_idx = i_range[i_range % moe_idx_in_block_divisible_by == 0]-1+layer_idx_start
                moe_layer_idx.extend(i_moe_idx.tolist())
            if ffn_idx_in_block_divisible_by is not None and isinstance(ffn_idx_in_block_divisible_by, int):
                i_ffn_idx = i_range[i_range % ffn_idx_in_block_divisible_by == 0]-1+layer_idx_start
                ffn_layer_idx.extend(i_ffn_idx.tolist())
    ffn_layer_idx = (np.array(ffn_layer_idx)[~np.in1d(np.array(ffn_layer_idx), np.array(moe_layer_idx))]).tolist()
    if len(ffn_layer_idx) > 0 and len(moe_layer_idx)>0:
        ffn_layer_idx = list(set(ffn_layer_idx)-set(moe_layer_idx))
        ffn_layer_idx = sorted(ffn_layer_idx)
        moe_layer_idx = sorted(moe_layer_idx)

    logger.info(f"number of layers: {n_layers}")
    logger.info(f"backbone_blocks_idx (end inclusive): {backbone_blocks_idx}")
    logger.info(f"attn_layer_idx: {attn_layer_idx}")
    logger.info(f"ffn_layer_idx: {ffn_layer_idx}")
    logger.info(f"moe_layer_idx: {moe_layer_idx}")

    genomix_config = GenoMixConfig(
        vocab_size=tokenization.tokenizer.vocab_size,
        d_model =d_model,
        d_intermediate=d_intermediate,
        n_layers = n_layers,

        enable_long_term= training_args.model_enable_lt_sampling,
        lt_pre_n_layers=lt_pre_n_layers,
        lt_post_n_layers=lt_post_n_layers,

        pad_token_id=tokenization.tokenizer.pad_token_id,
        bos_token_id=tokenization.tokenizer.bos_token_id,
        eos_token_id=tokenization.tokenizer.eos_token_id,

        attn_layer_idx = attn_layer_idx,
        ffn_enable_layer_idx = ffn_layer_idx,
        moe_layer_idx=moe_layer_idx,

        router_aux_loss_coef = router_aux_loss_coef,

        output_hidden_states = False,
        output_router_logits=True if len(moe_layer_idx)>0 else False,

        is_causal=not bidirectional,

        input_embedding_cfg=input_embedding_cfg.to_dict(),
        bidirectional_cfg=bidirectional_cfg.to_dict(),
        long_term_cfg=long_term_cfg.to_dict(),
        
        ssm_cfg=ssm_cfg.to_dict(),
        attn_cfg=attn_cfg.to_dict(),
        moe_cfg=moe_cfg.to_dict(),
        initializer_cfg=initializer_cfg.to_dict(),
        downstreaming_task_cfg = downstreaming_task_cfg.to_dict(),
    )

    scope_variant = 50
    length_fragment=1*1024
    chr_i = key.split(':')[0]
    pos_i = int(key.split(':')[1])
    strand =  key.split(':')[2]
    reader = pysam.VariantFile('/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz',index_filename = '/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/data/annovar/v4_clinvar.hg38_multianno.vcf.gz.tbi') 
    input_ids = []
    input_ref = [] 
    input_variant = []
    input_alt = []
    input_pos = []
    input_location = []
    input_CLNSIG_id = []
    input_chromosome = []
    with open('/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/data/HG38/hg38.fa', 'rt') as f:
        fasta_sequences =  SeqIO.to_dict(SeqIO.parse(f, 'fasta') )
    str_chrom = 'chr'+ chr_i
    ref_seq = fasta_sequences[str_chrom].seq  
    train_list = [512]
    for sub_location in train_list:
        get_seq = f"{ref_seq[pos_i-1-sub_location : pos_i-1+length_fragment-sub_location]}"
        #print(len(get_seq))
        #print(get_seq[508:518])
        print(get_seq[512])
        get_seq = get_seq[:(512)] + 'C' + get_seq[(513):] 
        print(f"hg38 refrence sequence is :{get_seq[511-scope_variant:512+scope_variant]}")
        get_seq = clean_sequence(get_seq)
        if strand == '-':
            print("cureent motif sits -")
            get_seq = reverse_complement(get_seq)
        print(f"finally sequence[510:520] is : {get_seq[512-scope_variant:512+scope_variant]}")
        seq_tokenized = tokenization.tokenizer(get_seq)['input_ids']
    for mask_pos in range(512-scope_variant,512+scope_variant):
        seq_masked = copy.deepcopy(seq_tokenized)                              
        seq_masked[mask_pos] = tokenizer.mask_token_id    
        input_ids.append(seq_masked)
        input_ref.append(get_seq[mask_pos])

        '''
        if not list(reader.fetch(chr_i , pos_i-1-(512-mask_pos), pos_i-(512-mask_pos))):
            input_variant.append([])
            input_alt.append([])
            input_CLNSIG_id.append([])
            input_chromosome.append(chr_i)
            input_pos.append(pos_i-(512-mask_pos))
            input_location.append(mask_pos-512+scope_variant)
        else:
            variant_location = []
            alt_location =[]
            clnsig_location = []
            for record in reader.fetch(chr_i , pos_i-1-(512-mask_pos), pos_i-(512-mask_pos)):
                print(record.alts)
                if 'CLNSIG' in record.info.keys() and record.alts != [] and str_chrom in chroms and record.info['CLNVC'] == 'single_nucleotide_variant' and record.alts is not None :
                    variant_location.append(1)
                    alt_location.append(record.alts[0]) 
                    clnsig_location.append(CLNSIG[record.info['CLNSIG'][0]])
            input_variant.append(variant_location)
            input_alt.append(alt_location)
            input_CLNSIG_id.append(clnsig_location)
            input_chromosome.append(chr_i)
            input_pos.append(pos_i-(512-mask_pos))
            input_location.append(mask_pos-512+scope_variant)
        '''            
    model_pretraied_local_path = "/home/share/huadjyin/home/baiyong01/repo/genomix/model/mlm/integrated/checkpoint-16000" 
    print(f"model_pretraied_local_path:{model_pretraied_local_path}") 
    genomix_masked_model = GenoMixForMaskedLM.from_pretrained(
        model_pretraied_local_path,
        config=genomix_config,
        local_files_only=True,
    )
    logger.info(f"num params: {genomix_masked_model.num_parameters()}")
    logger.info(f"num trainable params: {genomix_masked_model.num_parameters(only_trainable=True)}")
    logger.info(f"^^^^^^^^tf32 is set: {torch.backends.cuda.matmul.allow_tf32}")
    logger.info(f"^^^^^^^^fp16 = {training_args.fp16}")
    logger.info(f"^^^^^^^^Learning rate: {training_args.learning_rate}")
    logger.info(f"^^^^^^^^LR scheduler type : {training_args.lr_scheduler_type}")

    genomix_masked_model.to(training_args.device)  
    genomix_masked_model.eval()
    pred_results = {'pwm_A':[],  'pwm_C':[],  'pwm_G':[],  'pwm_T':[]}  # 'chr':[],'pos':[], 'ref':[], 'location':[],  
    result_save_path = f"/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/variant_effect/ve_summary/vescore_alelle_C_rs1421085_{key}_100.csv" 
    
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_ids = input_ids.to(training_args.device)
    
    with torch.no_grad():
        alt_out = genomix_masked_model(input_ids=input_ids,  return_dict=True)
        
    print(alt_out.logits.shape)
    if isinstance(alt_out, tuple):
        print(f"alt_out is tuple")
        alt_out = alt_out[0]

    alt_logits = alt_out.logits.cpu()
    batch_idx = torch.arange(alt_logits.size(0))
    location = torch.arange(512-scope_variant,512+scope_variant)
    alt_logits = alt_logits[batch_idx, location, :4] #mlm: location
    

    logger.info(f"shape of alt_logits is : {alt_logits.shape}")
    alt_probs = F.softmax(alt_logits, dim=-1) 
    ref_ids = torch.tensor([tokenizer.get_vocab()[ac] for ac in input_ref], dtype=torch.long)
    ref_probs = alt_probs[batch_idx, ref_ids]
    predicted_id = alt_probs.argmax(dim=-1)
    print(f"predicted_id is :{predicted_id}")
    predicted_seq = [tokenizer._convert_id_to_token(n.item()) for n in predicted_id]
    print(f"predicted_seq is: {predicted_seq}")
    log_likelihood = []
    for i in  range(alt_probs.shape[-1]):    
        log_likelihood_fwd = torch.log(alt_probs[:, i]) - torch.log(ref_probs)
        log_likelihood.append(log_likelihood_fwd.tolist())
    '''
    background = np.array([0.25, 0.25, 0.25, 0.25])
    #background = background.reshape(1, 1, 4)
    #pwd_logits = np.log2((alt_probs + 1e-16) / background)
    alt_probs = alt_probs.reshape(-1, 4)
    pwd_logits = []    
    for pos_freq in alt_probs:
        info_bits = []
        for freq, bg in zip(pos_freq, background):
            if freq > 0 and bg > 0:
                # 核心公式: R_i = f_i × log2(f_i / b_i)
                information = freq * np.log2(freq / bg)
                info_bits.append(information.item())
            else:
                information = 0
                info_bits.append(information)
            #info_bits.append(max(0.01, information.item()))  # 信息含量不能为负
                    
        pwd_logits.append(info_bits)
    print(f"file write to :{result_save_path}")    
    print(pwd_logits)
    '''
    #pred_results['ref'].extend([get_seq[512]])
    #pred_results['chr'].extend([str_chrom])
    #pred_results['pos'].extend([key.split(':')[1]])
    #pred_results['location'].extend([512])
    pred_results['pwm_A'].extend(log_likelihood[0])
    pred_results['pwm_C'].extend(log_likelihood[1])
    pred_results['pwm_G'].extend(log_likelihood[2])
    pred_results['pwm_T'].extend(log_likelihood[3])
    pd.DataFrame.from_dict(pred_results, orient='columns').to_csv(result_save_path, mode='a+', header=False, index=False)

# ---------------------------
# If run as script, execute demo
# ---------------------------
if __name__ == "__main__":
    print("Running synthetic demo to evaluate PWM recognition...")
    #synthetic_demo()
    #indentify_motif()
    get_ppm_bymotifpos('16:53767042:+')

