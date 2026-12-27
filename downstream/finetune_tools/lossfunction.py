import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import optimize
from scipy import special

class FocalLoss(nn.Module):
        def __init__(self, alpha=None, gamma=2, reduction='mean'):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.reduction = reduction

        def forward(self, inputs, targets):
            if self.alpha is not None:               
                alpha = self.alpha.to(inputs.device) #[targets]
            else:
                alpha = 1.0

            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-ce_loss)

            focal_loss = alpha * (1 - pt) ** self.gamma * ce_loss
            if self.reduction == 'mean':
                return focal_loss.mean()
            elif self.reduction == 'sum':
                return focal_loss.sum()
            else:
                return focal_loss


# 1. 动态加权MSE
class DynamicMSELoss(nn.Module):
    def __init__(self, alpha=0.3):
        super().__init__()
        self.alpha = alpha  # 困难样本权重系数
    
    def forward(self, inputs, targets):
        errors = (inputs - targets).abs()
        weights = 1.0 + self.alpha * errors.detach()  # 误差越大权重越高
        return (weights * (inputs - targets)**2).mean()

class FocalMSELoss(nn.Module):
    def __init__(self, gamma=1.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input, target):
        #mse = (input - target).pow(2)
        mse = nn.CrossEntropyLoss()(input, target)
        loss = mse * (1 + mse.detach()).pow(self.gamma)  # 误差越大权重越高
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
    
class PearsonCorrelationLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true):
        """
        y_pred: 预测值 (batch_size, 1)
        y_true: 真实值 (batch_size, 1)
        返回: 1 - Pearson相关系数（最小化损失等价于最大化Pearson相关性）
        """
        # 中心化
        y_pred_centered = y_pred - torch.mean(y_pred)
        y_true_centered = y_true - torch.mean(y_true)
        
        # 计算协方差和标准差
        covariance = torch.sum(y_pred_centered * y_true_centered)
        pred_std = torch.sqrt(torch.sum(y_pred_centered ** 2))
        true_std = torch.sqrt(torch.sum(y_true_centered ** 2))
        
        # Pearson系数（避免除零）
        pearson = covariance / (pred_std * true_std + 1e-8)
        
        # 损失 = 1 - Pearson（使其最小化）
        return 1 - pearson

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=0.8):
        super().__init__()
        self.margin = margin

    def forward(self, z1, z2, label):
        dist = F.pairwise_distance(z1, z2)
        loss = label * dist**2 + (1 - label) * torch.clamp(self.margin - dist, min=0.0)**2
        return loss.mean()
        '''
        distance = F.pairwise_distance(x1, x2, p=2) 
        loss = torch.mean(
            (label) * torch.pow(distance, 2) +          # 正样本对损失
            (1 - label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)  # 负样本对损失
        )
        return loss
        '''

class WeightedHuberLoss(nn.Module):
    def __init__(self, delta=0.1):
        super(WeightedHuberLoss, self).__init__()
        self.delta = delta
    
    def forward(self, predictions, targets, weights):
        residual = torch.abs(predictions - targets)
        condition = residual < self.delta
        loss = torch.where(
            condition,
            0.5 * residual ** 2,
            self.delta * residual - 0.5 * self.delta ** 2
        )
        weighted_loss = loss * weights
        return weighted_loss.mean()

def weighted_huber_loss(input, target, weights, delta=0.1):
    """
    计算加权Huber损失。

    参数:
    input (Tensor): 模型的预测值。
    target (Tensor): 真实的目标值。
    weights (Tensor): 与input相同形状的权重张量。
    delta (float): Huber损失的超参数δ。

    返回:
    Tensor: 加权后的平均损失（一个标量值）。
    """
    # 1. 计算基础的Huber损失，但不进行缩减（得到每个样本的损失）
    base_loss = nn.HuberLoss(delta=delta, reduction='none')(input, target)
    
    # 2. 将基础损失与权重相乘
    weighted_loss = base_loss * weights
    
    # 3. 对加权后的损失求平均（或其他缩减方式）
    return weighted_loss.sum()  # 也可以使用 .sum()