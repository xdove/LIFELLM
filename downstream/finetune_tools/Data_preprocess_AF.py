import numpy as np
from sklearn.preprocessing import QuantileTransformer
from datasets import Dataset

class FrequencyTransformer:
    def __init__(self, dataset, freq_column: str, n_samples: int = 1_000_000, n_quantiles: int = 1000, output_distribution: str = 'normal'):
                # 步骤1：随机采样计算分位数
        if len(dataset) > n_samples:
            sample = dataset.select(range(n_samples)) #.shuffle()
        else:
            sample = dataset
            
        # 步骤2：对数变换处理小值（避免log(0)）
        sample_freqs = np.log10(np.array(sample[freq_column]) + 1e-10)
        
        frequencies = np.asarray(sample[freq_column], dtype=np.float64)
        self.min_freq = np.min(frequencies[frequencies > 0])
        #print(self.min_freq)
        # 步骤3：训练分位数转换器
        self.qt = QuantileTransformer(
            n_quantiles=min(n_quantiles, len(sample)),
            output_distribution=output_distribution,
            subsample=len(sample)  # 使用全部采样数据
        )
        self.qt.fit(sample_freqs.reshape(-1, 1))
        #self.qt = QuantileTransformer(output_distribution='normal')
        self.fitted = True
    
    def fit_transform(self, frequencies):
        """对数变换+分位数归一化"""
        # 转换为numpy数组并确保是float类型
        frequencies = np.asarray(frequencies, dtype=np.float64)
        
        # 检查并处理无效值
        if np.any(frequencies < 0):
            raise ValueError("Frequency values cannot be negative")
            
        # 计算最小非零频率
        self.min_freq = np.min(frequencies[frequencies > 0])
        
        # 添加平滑项 - 使用最小值的1%而不是10%来保留更多原始分布信息
        smoothing = self.min_freq * 0.01
        self.log_freq = np.log10(frequencies + smoothing)
        
        # 检查无限值
        if np.any(~np.isfinite(self.log_freq)):
            raise ValueError("Log transformation produced infinite values")
            
        self.normalized = self.qt.fit_transform(self.log_freq.reshape(-1, 1)).flatten()
        self.fitted = True
        return self.normalized
    
    def transform(self, frequencies):
        if not self.fitted:
            raise ValueError("Transformer not fitted yet")
            
        frequencies = np.asarray(frequencies, dtype=np.float64)
        smoothing = self.min_freq * 0.01
        log_freq = np.log10(frequencies + smoothing)
        
        if np.any(~np.isfinite(log_freq)):
            raise ValueError("Log transformation produced infinite values")
            
        return self.qt.transform(log_freq.reshape(-1, 1)).flatten()
    
    def inverse_transform(self, normalized):
        if not self.fitted:
            raise ValueError("Transformer not fitted yet")
            
        log_freq = self.qt.inverse_transform(normalized.reshape(-1, 1)).flatten()
        smoothing = self.min_freq * 0.001
        return 10**log_freq   #- smoothing
    
    def calculate_weights(self, freq, n_bins=50):
        """基于频率分布计算样本权重"""
        freq = np.asarray(freq, dtype=np.float64)
        smoothing = self.min_freq * 0.01
        log_freq = np.log10(freq + smoothing)
        #n_bins = max(3, min(10, int(np.sqrt(len(log_freq)))))
        # 确保所有值都是有限的
        if np.any(~np.isfinite(log_freq)):
            raise ValueError("Log transformation produced infinite values")
            
        hist, bins = np.histogram(log_freq, bins=n_bins)
        bin_indices = np.digitize(log_freq, bins)
        safe_indices = np.minimum(bin_indices-1, len(hist)-1)
        weights = 1.0 / (hist[safe_indices] + 1e-10)  # 低频样本获得更高权重
        return weights / weights.mean()  


    def quantile_normalize_large_dataset(self, dataset: Dataset, freq_column: str) -> Dataset:

        # 步骤4：分批处理整个数据集
        def process_batch(batch):
            log_freq = np.log10(np.array(batch[freq_column]) + 1e-10)  #
            normalized = self.qt.transform(log_freq.reshape(-1, 1)).flatten()
            weight = self.calculate_weights(batch[freq_column])
            return {f"normalized_{freq_column}": normalized, "weight" : weight}
        
        # 使用map分批处理（自动内存管理）
        return dataset.map(
            process_batch,
            batched=True,
            batch_size=10000,  # 根据内存调整
            desc="Applying quantile normalization"
        )