#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		loss.py
@Time    :   	2025/09/04 09:34:35
@Author  :   	Yong Bai
@Contact :   	baiyong at genomics.cn
@License :   	(C)Copyright 2023-2025, Yong Bai

    Licensed under the Apache License, Version 2.0 (the 'License');
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an 'AS IS' BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

@Desc    :   	 loss functions

"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
import random

GENOMIX_LOSS = {
    'CrossEntropyLoss': nn.CrossEntropyLoss,
}


# InfoNCE Loss (in-batch, with pooled positives and optional negative sampling)
def info_nce_loss(queries: torch.Tensor, keys_pos: torch.Tensor, negatives: torch.Tensor, temperature=0.5, neg_sample_size=None):
    # queries: [batch, d], keys_pos: [batch, P, d] (P = num positives per query), negatives: [V, d]
    # Normalize for cosine similarity
    queries = F.normalize(queries, p=2, dim=1)    # queries = anchors
    keys_pos = F.normalize(keys_pos, p=2, dim=2)
    negatives = F.normalize(negatives, p=2, dim=1)
    
    # Sample negatives if specified
    if neg_sample_size is not None and neg_sample_size < negatives.size(0):
        indices = torch.randperm(negatives.size(0), device=negatives.device)[:neg_sample_size]
        negatives = negatives[indices]
    
    # Similarities
    sim_pos = torch.bmm(queries.unsqueeze(1), keys_pos.transpose(1, 2)) / temperature  # [batch, 1, P]
    sim_neg = torch.matmul(queries, negatives.T) / temperature  # [batch, sampled_V]
    
    numerator = torch.logsumexp(sim_pos, dim=2).squeeze(1)  # [batch]
    denominator = torch.logsumexp(torch.cat([sim_pos.squeeze(1), sim_neg], dim=1), dim=1)  # [batch]
    return - (numerator - denominator).mean()


# MoCo Loss (adapted for pooled positives; optional negative sampling)
def moco_loss(queries: torch.Tensor, keys_pos: torch.Tensor, queue: torch.Tensor, temperature=0.5, neg_sample_size=None):
    # queries: [batch, d], keys_pos: [batch, P, d] (P = num positives per query), queue: [queue_size, d]
    # Normalize
    queries = F.normalize(queries, p=2, dim=1)
    keys_pos = F.normalize(keys_pos, p=2, dim=2)
    queue = F.normalize(queue, p=2, dim=1)
    
    # Sample negatives if specified
    if neg_sample_size is not None and neg_sample_size < queue.size(0):
        indices = torch.randperm(queue.size(0))[:neg_sample_size]
        queue = queue[indices]
    
    # Similarities
    sim_pos = torch.bmm(queries.unsqueeze(1), keys_pos.transpose(1, 2)) / temperature  # [batch, 1, P]
    sim_neg = torch.matmul(queries, queue.T) / temperature  # [batch, queue_size or sample_size]
    
    numerator = torch.logsumexp(sim_pos, dim=2).squeeze(1)  # [batch]
    denominator = torch.logsumexp(torch.cat([sim_pos.squeeze(1), sim_neg], dim=1), dim=1)  # [batch]
    return - (numerator - denominator).mean()


def corrupt_dna(input_ids: torch.Tensor, tokenizer, mask_prob: float = 0.0, mutate_prob: float = 1.0, enable_masking: bool = True):
    """
    Generate a corrupted/augmented view of the DNA sequence for contrastive positives.
    
    Args:
        input_ids: Tensor of token IDs [seq_len].
        tokenizer: The model's tokenizer (for mask_token_id).
        mask_prob: Probability of masking each token (default 0.0 to disable).
        mutate_prob: Probability of mutating a token (default 1.0 for always mutating one).
        enable_masking: Flag to toggle masking on/off (default True).
    
    Returns:
        Augmented token IDs [seq_len].
    """
    tokens = input_ids.clone()
    seq_len = tokens.size(0)
    
    # Optional Masking (like MLM pretraining): Introduces contextual noise for diversity
    if enable_masking:
        for i in range(1, seq_len - 1):  # Avoid CLS/SEP tokens
            if random.random() < mask_prob:
                tokens[i] = tokenizer.mask_token_id  # Replace with [MASK]
    
    # Mutation: Flip a random token to create a synthetic SNP (core augmentation)
    if random.random() < mutate_prob:
        # mutate_idx = random.randint(1, seq_len - 2)  # Avoid CLS/SEP
        mutate_idx = random.randint(0, seq_len)  # not need to Avoid CLS/SEP
        nucleotides_ids = [tokenizer.convert_tokens_to_ids(n) for n in ['A', 'C', 'G', 'T']]
        current_id = tokens[mutate_idx].item()
        # Choose a different nucleotide to simulate mutation
        new_id = random.choice([nid for nid in nucleotides_ids if nid != current_id])
        tokens[mutate_idx] = new_id
    
    return tokens


class DIMLoss(nn.Module):
    def __init__(
        self,
        hidden_dim,
        num_local_samples=20,
    ):
        """a global-local mutual information (MI) term inspired by Deep InfoMax (DIM)

        For SNP recognization

        Parameters
        ----------
        hidden_dim : _type_
            _description_
        num_local_samples : int, optional
            _description_, by default 20
        """
    
        super().__init__()
        self.discriminator = nn.Bilinear(hidden_dim, hidden_dim, 1)  # T(G, L) = G^T W L
        self.num_local_samples = num_local_samples  # Sub-sample locals for efficiency
    
    def forward(
        self,
        global_rep,
        local_reps,
        corrupted_local_reps
    ):
        batch_size, seq_len, hidden_dim = local_reps.shape
        loss = 0.0

        for b in range(batch_size):
            indices = torch.randint(0, seq_len, (self.num_local_samples,))

            pos_scores = self.discriminator(global_rep[b].unsqueeze(0).repeat(self.num_local_samples, 1),
                                           local_reps[b, indices, :]).squeeze()
            
            neg_scores = self.discriminator(global_rep[b].unsqueeze(0).repeat(self.num_local_samples, 1),
                                           corrupted_local_reps[b, indices, :]).squeeze()
            
            pos_loss = F.binary_cross_entropy_with_logits(pos_scores, torch.ones_like(pos_scores))
            neg_loss = F.binary_cross_entropy_with_logits(neg_scores, torch.zeros_like(neg_scores))
            loss += (pos_loss + neg_loss) / 2
        
        return loss / batch_size 


class InfoNCELoss(nn.Module):
    """
    InfoNCE loss with in-batch negatives (symmetric, SimCLR-style). 
    Assumes concatenated features: [batch_size anchors + batch_size positives].

    Note: this is squence-level

    """
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        - features: [2 * batch_size, hidden_dim] (anchors + positives concatenated)
        """
        batch_size = features.size(0) // 2

        # Normalize features for cosine similarity
        features = F.normalize(features, dim=1)

        # Compute similarity matrix
        similarity_matrix = torch.matmul(features, features.t()) / self.temperature  # [2B, 2B]
        #
        #============================================
        # Implementation ONE
        #============================================
        # # Create labels matrix 
        # # Creates a tensor like [0,1,2,...,B-1, 0,1,2,...,B-1] (where B = batch_size), representing indices 
        # # for anchors (first half) and positives (second half). 
        # indices = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0).to(features.device)

        # labels = (indices.unsqueeze(0) == indices.unsqueeze(1)).float()  # [2B, 2B] binary mask for positives
        # # Expands it to a [2B, 2B] binary matrix where labels[i, j] = 1.0 if the index of row i matches the index of column j (i.e., they are paired positives), and 0 otherwise. For example:
        # #     For anchor 0 (row 0), it will have 1 at column B (the positive for 0).
        # #     For positive 0 (row B), it will have 1 at column 0 (the anchor for 0).
        # # This is symmetric, marking cross-view positives: (B=4), B is batch_size
        # # labels = tensor([
        #       [1., 0., 0., 0., 1., 0., 0., 0.],
        #       [0., 1., 0., 0., 0., 1., 0., 0.],
        #       [0., 0., 1., 0., 0., 0., 1., 0.],
        #       [0., 0., 0., 1., 0., 0., 0., 1.],
        #       [1., 0., 0., 0., 1., 0., 0., 0.],
        #       [0., 1., 0., 0., 0., 1., 0., 0.],
        #       [0., 0., 1., 0., 0., 0., 1., 0.],
        #       [0., 0., 0., 1., 0., 0., 0., 1.]])

        # # Mask self-similarities (set to large negative to ignore in extraction)
        # mask = torch.eye(2 * batch_size, dtype=torch.bool, device=features.device)
        # similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)

        # # Flatten off-diagonal for extraction (more efficient than original ~mask.view)
        # off_diag_mask = ~mask
        # flat_sim = similarity_matrix[off_diag_mask]  # [2B*(2B-1)]
        # flat_labels = labels[off_diag_mask]  # [2B*(2B-1)]

        # # Extract positives and negatives
        # positives = flat_sim[flat_labels > 0]  # [2B] (one per row, since symmetric)
        # negatives = flat_sim[flat_labels == 0]  # [2B * (2B - 2)]

        # # Build logits [2B, 1 + (2B-2)] = [2B, (2B-1)]
        # logits = torch.cat([positives.unsqueeze(1), negatives.view(2 * batch_size, -1)], dim=1)

        # # Cross-entropy (target 0 for positive column)
        # target = torch.zeros(2 * batch_size, dtype=torch.long, device=features.device)
        # loss = F.cross_entropy(logits, target)

        #============================================
        # Implementation TWO
        #============================================
        # Mask self-similarities with large negative (ignored in softmax)
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=features.device)
        similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)

        # Labels: each anchor i matches positive (i + B), and vice versa
        labels = torch.arange(batch_size, device=features.device)
        labels = torch.cat([labels + batch_size, labels])  # [2B] targets the positive index

        # Cross-entropy loss (equivalent to InfoNCE)
        loss = F.cross_entropy(similarity_matrix, labels)

        return loss


class BinaryFocalLoss(nn.Module):
    """
    Implements the Focal Loss for binary or multi-Label binary classification.
    
    Args:
        alpha (float or torch.Tensor, optional): Weighting factor for the classes. 
            If a float, it is applied to the positive class (1). 
            If a Tensor, it should have one entry per class. Default: None.
        gamma (float, optional): The focusing parameter. Default: 2.0.
        reduction (str, optional): Specifies the reduction to apply to the output: 
            'none' | 'mean' | 'sum'. 'mean': the sum of the output will be divided by 
            the number of elements in the output. Default: 'mean'.
    
    Practice recommendation:
    gamma: A great starting point is 2.0.
    alpha: This is the class weighting. For example, for the 1024-bp sequence with 1 SNP, 
        the frequencies are 1/1024 for the positive class and 1023/1024 for the negative class. 
        A common way to set alpha is the `inverse` of the frequency.
        
        alpha_positive = 1023 / 1024 (~0.999)
        alpha_negative = 1 / 1024 (~0.001)
        
        You can pass this as a tensor:

        ```
        # Define alpha weights based on your imbalance
        # Class 0 (non-SNP), Class 1 (SNP)
        alpha_weights = torch.tensor([1/1024, 1023/1024], device=device)
        focal_loss_fn = FocalLoss(alpha=alpha_weights, gamma=2.0)
        ```

    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        if alpha is not None and not isinstance(alpha, (float, torch.Tensor)):
            raise TypeError('alpha must be a float or a torch.Tensor')
        
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, logits, targets):
        """
        Binary focal loss for multi-label classification.

        Args:  
            logits (torch.Tensor): The model's raw logits of shape (N, C).  
            targets (torch.Tensor): The ground truth labels of shape (N, C).   
                                     Can contain {0, 1}, {-1, 1}, or other binary representations.  
        
        Returns:  
            torch.Tensor: The calculated focal loss.  
        """

        # Ensure targets are in a binary {0, 1} format.  
        # This prevents issues if the negative class is represented by -1 or another value.  
        # We assume the positive class is always labeled as 1.  
        targets_binary = (targets == 1).float()  

        ce_loss = F.binary_cross_entropy_with_logits(logits, targets_binary, reduction='none')

        # Get the probability of the ground truth class for each example  
        p = torch.sigmoid(logits)  
        p_t = p * targets_binary + (1 - p) * (1 - targets_binary)  

        # Calculate the focal loss term  
        focal_term = (1 - p_t) ** self.gamma  
        focal_loss = focal_term * ce_loss

        # Apply the alpha weighting  
        if self.alpha is not None:  
            # FIX 2: Correctly apply alpha weights using broadcasting.  
            # This logic works for both a single float alpha and a tensor of per-class alphas.  
            # Move alpha to the correct device.  
            if isinstance(self.alpha, torch.Tensor):  
                alpha_t = self.alpha.to(logits.device).view(1, -1)  
            else:  
                alpha_t = self.alpha  

            # `alpha_t` applies to the positive class (where targets_binary is 1)  
            # `1 - alpha_t` applies to the negative class (where targets_binary is 0)  
            alpha_weight = alpha_t * targets_binary + (1 - alpha_t) * (1 - targets_binary)  
            
            focal_loss = alpha_weight * focal_loss 
        
        if self.reduction == 'mean':
            return focal_loss.mean()

        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class FocalLoss(nn.Module):
    """
    Implements the Focal Loss for binary or multi-class classification.
    
    Args:
        alpha (float or torch.Tensor, optional): Weighting factor for the classes. 
            If a float, it is applied to the positive class (1). 
            If a Tensor, it should have one entry per class. Default: None.
        gamma (float, optional): The focusing parameter. Default: 2.0.
        reduction (str, optional): Specifies the reduction to apply to the output: 
            'none' | 'mean' | 'sum'. 'mean': the sum of the output will be divided by 
            the number of elements in the output. Default: 'mean'.
    
    Practice recommendation:
    gamma: A great starting point is 2.0.
    alpha: This is the class weighting. For example, for the 1024-bp sequence with 1 SNP, 
        the frequencies are 1/1024 for the positive class and 1023/1024 for the negative class. 
        A common way to set alpha is the `inverse` of the frequency.
        
        alpha_positive = 1023 / 1024 (~0.999)
        alpha_negative = 1 / 1024 (~0.001)


        Common Calculation for multi-class: A typical way to set alphas is inversely proportional to class frequency:
            If class frequencies are [50%, 30%, 20%], 
            alphas could be [1/0.5, 1/0.3, 1/0.2] = [2, ~3.33, 5], 
            then normalize by dividing by their sum (10.33) to get [0.19, 0.32, 0.48].
        
        You can pass this as a tensor:

        ```
        # Define alpha weights based on your imbalance
        # Class 0 (non-SNP), Class 1 (SNP)
        alpha_weights = torch.tensor([1/1024, 1023/1024], device=device)
        focal_loss_fn = FocalLoss(alpha=alpha_weights, gamma=2.0)
        ```

    """
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean', ignore_index=-100):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # Can be float or tensor of shape [num_classes]
        self.gamma = gamma
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        # Input validation to prevent index out-of-bounds on CUDA
        num_classes = inputs.size(1)
        if torch.any((targets < 0) & (targets != self.ignore_index)) or torch.any((targets >= num_classes) & (targets != self.ignore_index)):
            warnings.warn("Targets contain invalid class indices (out of [0, num_classes-1]). Clamping to prevent CUDA assert.")
            targets = torch.clamp(targets, min=0, max=num_classes - 1)
        
        # Compute cross-entropy loss (positive values, per sample)
        ce_loss = F.cross_entropy(
            inputs, 
            targets, 
            reduction='none', 
            ignore_index=self.ignore_index
        )
        
        # Compute p_t = exp(-ce_loss)
        pt = torch.exp(-ce_loss)
        
        # Apply alpha (handle if alpha is a tensor for per-class weighting)
        if isinstance(self.alpha, torch.Tensor):
            # Ensure alpha is on the same device and gather for targets
            alpha = self.alpha.to(inputs.device)[targets]
        else:
            alpha = self.alpha
        
        # Focal loss: alpha * (1 - pt)^gamma * ce_loss
        focal_loss = alpha * (1 - pt) ** self.gamma * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            # Mean over non-ignored elements
            mask = (targets != self.ignore_index)
            return focal_loss[mask].mean() if mask.any() else torch.tensor(0.0, device=inputs.device)
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss

# class FocalLoss(nn.Module):
#     """
#     Implements the Focal Loss for binary or multi-class classification.
    
#     Args:
#         alpha (float, list, or torch.Tensor, optional): Weighting factor for the classes. 
#             - If a float, it is treated as the weight for the positive class (class 1) in a binary setting.
#             - If a list or Tensor, it should have one entry per class. 
#             Default: None (no alpha weighting).
#         gamma (float, optional): The focusing parameter. Default: 2.0.
#         reduction (str, optional): Specifies the reduction to apply to the output: 
#             'none' | 'mean' | 'sum'. Default: 'mean'.
    
#     Practice recommendation:
#     gamma: A great starting point is 2.0.
#     alpha: This is the class weighting. For example, for the 1024-bp sequence with 1 SNP, 
#         the frequencies are 1/1024 for the positive class and 1023/1024 for the negative class. 
#         A common way to set alpha is the `inverse` of the frequency.
        
#         alpha_positive = 1023 / 1024 (~0.999)
#         alpha_negative = 1 / 1024 (~0.001)

#         You can pass this as a tensor for binary classification:
#         ```
#         # Define alpha weights based on your imbalance
#         # Class 0 (non-SNP), Class 1 (SNP)
#         alpha_weights = torch.tensor([0.001, 0.999], device=device)
#         focal_loss_fn = FocalLoss(alpha=alpha_weights, gamma=2.0)
#         ```
#         Or for binary classification, you can just pass the positive class weight:
#         ```
#         focal_loss_fn = FocalLoss(alpha=0.999, gamma=2.0)
#         ```
#     """
#     def __init__(self, alpha=0.25, gamma=2.0, reduction='mean', ignore_index=-100):
#         super().__init__()
#         if alpha is not None and not isinstance(alpha, (float, torch.Tensor)):
#             raise TypeError('alpha must be a float, a list of floats, or a torch.Tensor.')
        
#         # if isinstance(alpha, list):
#         #     alpha = torch.tensor(alpha)
        
#         # # Register alpha as a buffer if it's a tensor, so it's moved to the correct device
#         # if isinstance(alpha, torch.Tensor):
#         #     self.register_buffer('alpha', alpha)
#         # else:
#         #     self.alpha = alpha # float or None

#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction

#         self.ignore_index = ignore_index
        
#     def forward(self, logits, targets):
#         """
#         focal loss for multi-classification.

#         Args:  
#             logits (torch.Tensor): The model's raw logits of shape (N, C) for C classes
#             targets (torch.Tensor): The ground truth labels of shape (N). class indices (0 to C-1) 
        
#         Returns:  
#             torch.Tensor: The calculated focal loss.  
#         """ 
#         num_classes = logits.shape[1]
#         if torch.any((targets < 0) & (targets != self.ignore_index)) or torch.any((targets >= num_classes) & (targets != self.ignore_index)):
#             warnings.warn("Targets contain invalid class indices (out of [0, num_classes-1]). Clamping to prevent CUDA assert.")
#             targets = torch.clamp(targets, min=0, max=num_classes - 1)

#         # Get the probability of the ground truth class for each example  
#         p = F.softmax(logits, dim=1)
        
#         # Gather the probabilities for the target classes
#         p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)

#         # Compute the focal loss modulating factor: (1 - p_t)^gamma 
#         focal_term = (1 - p_t) ** self.gamma 

#         # Compute the cross-entropy loss (equivalent to -log(p_t))
#         ce_loss = F.cross_entropy(logits, targets, reduction='none', ignore_index=self.ignore_index)

#         # Apply focal weight
#         focal_loss = focal_term * ce_loss

#         # Apply alpha weight balancing if provided
#         if self.alpha is not None:
#             alpha_weights = self.alpha
            
#             if isinstance(alpha_weights, float):
#                 # If alpha is a float, assume it's for binary classification as per the docstring.
#                 if num_classes != 2:
#                     raise ValueError("alpha as a float is only supported for binary classification (C=2). For multi-class, provide a list or tensor of weights.")
#                 # alpha is weight of positive class (1), so (1-alpha) for negative class (0)
#                 alpha_weights = torch.tensor([1.0 - alpha_weights, alpha_weights], device=logits.device)
            
#             else:  # Tensor
#                 # Ensure alpha_weights is a tensor and on the correct device.
#                 # This is redundant if it's registered as a buffer, but good for safety.
#                 alpha_weights = alpha_weights.to(device=logits.device)

#             if alpha_weights.shape[0] != num_classes:
#                 raise ValueError(f"The number of weights in alpha ({alpha_weights.shape[0]}) must equal the number of classes ({num_classes}).")

#             # Gather the alpha weights for each target
#             alpha_t = alpha_weights.gather(0, targets)
#             focal_loss = alpha_t * focal_loss
        
#         if self.reduction == 'mean':
#             return focal_loss.mean()
#         elif self.reduction == 'sum':
#             return focal_loss.sum()
#         else:
#             return focal_loss


