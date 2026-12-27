#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		trainer.py
@Time    :   	2024/12/17 14:36:41
@Author  :   	Yong Bai
@Contact :   	baiyong at genomics.cn
@License :   	(C)Copyright 2023-2024, Yong Bai

    Licensed under the Apache License, Version 2.0 (the 'License');
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an 'AS IS' BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

@Desc    :   	 trainer for training model

"""
import time
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F
import datasets
from transformers import Trainer, TrainerCallback, is_torch_xla_available, is_apex_available
from transformers.optimization import get_scheduler
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_utils import SaveStrategy
from transformers.modeling_utils import unwrap_model

import copy
import random

from .loss import InfoNCELoss, FocalLoss, info_nce_loss, moco_loss, corrupt_dna

if is_apex_available():
    from apex import amp

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met

class GenoMixTrainer(Trainer):

    def __init__(
        self,
        *args,
        loss_fn=None,
        **kwargs
    ):
        super(GenoMixTrainer, self).__init__(*args, **kwargs)
        self.loss_fn = (
            loss_fn
            if loss_fn is not None 
            else torch.nn.CrossEntropyLoss(label_smoothing=self.args.label_smoothing_factor)
        )

    # override the compute_loss function
    # https://github.com/huggingface/transformers/blob/052e652d6d53c2b26ffde87e039b723949a53493/src/transformers/trainer.py#L3618
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Compute the loss for the given inputs.

        Args:
            model (:obj:`torch.nn.Module`):
                The model to evaluate.
            inputs (:obj:`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.
                - for the causal language model, the inputs are the `input_ids`.

        Returns:
            :obj:`torch.FloatTensor`:
                The loss.

        """
        # t_start = time.time()
        inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
        input_ids = inputs.pop('input_ids')
        labels = inputs.pop('labels')

        # if self.args.fp16:
        #     with torch.autocast(self.args.device.type):
        #         # outputs = model(**inputs)
        #         outputs = model(input_ids=input_ids)
        #         shift_logits = outputs["logits"][:, :-1, :].contiguous()
        #         shift_labels = labels[:, 1:].contiguous()
        #         loss = self.loss_fn(
        #             shift_logits.view(-1, shift_logits.size(-1)), 
        #             shift_labels.view(-1))
        #         ## NOTE: The following code will introduce issue of 
        #         ## "RuntimeError: view size is not compatible with input tensor's size and stride"
        #         # shift_logits = outputs["logits"][:, :-1, :]
        #         # shift_labels = labels[:, 1:]
        #         # loss = self.loss_fn(
        #         #     shift_logits.view(-1, shift_logits.size(-1)).contiguous(), 
        #         #     shift_labels.view(-1).contiguous())
        # else:
        #     # outputs = model(**inputs)
        #     outputs = model(input_ids=input_ids)
        #     shift_logits = outputs["logits"][:, :-1, :].contiguous()
        #     shift_labels = labels[:, 1:].contiguous()
        #     loss = self.loss_fn(
        #         shift_logits.view(-1, shift_logits.size(-1)), 
        #         shift_labels.view(-1))

        ##### make sure the model returns dict
        outputs = model(input_ids=input_ids, labels=labels)
        
        # if "loss" in outputs and outputs["loss"] is not None:
        loss = outputs["loss"]
        return (loss, outputs) if return_outputs else loss

        # #---------------------
        # # the following code is deprecated, as its loss is not correct when MOE is enabled.
        # shift_logits = outputs["logits"][:, :-1, :].contiguous()
        # shift_labels = labels[:, 1:].contiguous()

        # loss = self.loss_fn(
        #     shift_logits.view(-1, shift_logits.size(-1)), 
        #     shift_labels.view(-1))
        
        # # torch.cuda.current_stream().synchronize()  
        # # t_seq_emd_end = time.time()
        # # print(f"LOSS time: {t_seq_emd_end - t_start}")
        # #---------------------
            
        # return (loss, outputs) if return_outputs else loss

    # Overried the `create_scheduler` function.
    # def create_scheduler(
    #     self, 
    #     num_training_steps: int, 
    #     optimizer: torch.optim.Optimizer = None
    # ):
    #     if self.lr_scheduler is None:
    #         n_warm_steps = self.args.get_warmup_steps(num_training_steps)
    #         self.lr_scheduler = _reset_lr_scheduler(
    #             self.args.lr_scheduler_type,
    #             num_training_steps,
    #             n_warm_steps,
    #             optimizer
    #         )
    #         # _no_warm_steps = num_training_steps - n_warm_steps
    #         # if self.args.lr_scheduler_type == "cosine_with_restarts":
    #         #     _scheduler_specific_kwargs = {
    #         #         "num_cycles": max(10, _no_warm_steps//self.args.num_steps_per_cycle)}
    #         #         # "num_cycles": 2}
    #         # else: 
    #         #     _scheduler_specific_kwargs = {}

    #         # self.lr_scheduler = get_scheduler(
    #         #     self.args.lr_scheduler_type,
    #         #     optimizer=self.optimizer if optimizer is None else optimizer,
    #         #     num_warmup_steps=n_warm_steps,
    #         #     num_training_steps=num_training_steps,
    #         #     scheduler_specific_kwargs=_scheduler_specific_kwargs,
    #         # )
    #         self._created_lr_scheduler = True

    #     return self.lr_scheduler
    
    @property
    def tokenizer(self) -> Optional[PreTrainedTokenizerBase]:
        # logger.warning("Trainer.tokenizer is now deprecated. You should use Trainer.processing_class instead.")
        return self.processing_class
    
    # To solve the issue:
    # RuntimeError: Some tensors share memory, this will lead to duplicate memory on disk and potential 
    # differences when loading them again: [{'lm_head.weight', 'backbone.embedding.weight'}].
    # A potential way to correctly save your model is to use `save_model`.
    # More information at https://huggingface.co/docs/safetensors/torch_shared_tensors
    def save_model(self, output_dir, _internal_call:bool = False, safe_serialization:bool = False):

        # save model weights
        self.model.save_pretrained(output_dir, safe_serialization=safe_serialization) 
        # is_main_process=False: not save model config file
        if hasattr(self.model, 'backbone'):
            self.model.backbone.save_pretrained(output_dir, variant='backbone', safe_serialization=safe_serialization, is_main_process=False)

        # save tokenizer
        self.tokenizer.save_pretrained(output_dir)


# adapted from https://github.com/naba89/custom_hf_trainer/blob/main/custom_hf_trainer/custom_trainer.py
class ExtraLossTrainerCallback(TrainerCallback):
    def __init__(self, exta_loss_keys: List[str]):
        self.exta_loss_keys = exta_loss_keys
    def on_train_begin(self, args, state, control, **kwargs):
        control.extra_losses = {k: torch.tensor(0.0).to(args.device) for k in self.exta_loss_keys}
        return control
    

class GenoMixContrastiveTrainer(Trainer):

    def __init__(
        self,
        *args,
        **kwargs
    ):
        super(GenoMixContrastiveTrainer, self).__init__(*args, **kwargs)

        loss_cfg = self.args.loss_cfg
        # self.info_nce_loss = InfoNCELoss(temperature=loss_cfg.get('contrastive_temperature', 0.5))

        # classifier loss type
        # Supervised loss (focal or BCE on originals)
        self.supervised_loss_cfg = loss_cfg.get('supervised_loss')
        loss_type = self.supervised_loss_cfg.get('loss_type', 'focal_loss')
        class_weights = self.supervised_loss_cfg['class_weights']
        if loss_type == 'focal_loss':
            fl_alpha_snp_classifier = torch.tensor(class_weights['snp_classifier'])
            self.snp_classifier_loss_fn = FocalLoss(
                alpha=fl_alpha_snp_classifier, 
                gamma=self.supervised_loss_cfg.get('fl_gamma', 2.0),
                reduction=self.supervised_loss_cfg.get('fl_reduction', 'mean')
            )
            if 'pathogenic_classifier' in class_weights.keys():
                fl_alpha_pathogenic_classifier = torch.tensor(class_weights['pathogenic_classifier'])
                self.pathogenic_classifier_loss_fn = FocalLoss(
                    alpha=fl_alpha_pathogenic_classifier, 
                    gamma=self.supervised_loss_cfg.get('fl_gamma', 2.0),
                    reduction=self.supervised_loss_cfg.get('fl_reduction', 'mean')
                )
        else: # loss_type == 'bce_loss' 
            class_weights_snp_classifier = torch.tensor(class_weights['snp_classifier'])
            self.snp_classifier_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_snp_classifier)
            if 'pathogenic_classifier' in class_weights.keys():
                class_weights_pathogenic_classifier = torch.tensor(class_weights['pathogenic_classifier'])
                self.pathogenic_classifier_loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_pathogenic_classifier)
        
        # add extra loss during training to log
        self.add_callback(ExtraLossTrainerCallback(['snp_classifier_loss', 'pathogenic_classifier_loss', 'contrastive_loss']))
        
        # contrastive loss config
        self.contrastive_loss_cfg = loss_cfg.get('contrastive_loss')
        if self.contrastive_loss_cfg.get('loss_type', 'info_nce_loss') == 'moco_loss':
            # Initialize queue (will be filled during training, for moco loss)
            self.queue_size = self.contrastive_loss_cfg.get('moco_queue_size', 4096)
            self.queue = torch.randn(self.queue_size, self.model.config.d_model).to(self.args.device)
            self.queue = F.normalize(self.queue, p=2, dim=1)  # Initialize normalized
            self.queue_ptr = 0  # Pointer for enqueuing

            # Create key encoder as deep copy of model, set to eval, no grad (for moco loss)
            self.key_encoder = copy.deepcopy(self.model)
            self.key_encoder.eval()
            for param in self.key_encoder.parameters():
                param.requires_grad = False
        
    def _update_key_encoder(self):
        """Momentum update of key encoder, for moco loss"""
        for q_param, k_param in zip(self.model.parameters(), self.key_encoder.parameters()):
            k_param.data = (
                k_param.data * self.contrastive_loss_cfg.get('moco_momentum', 0.999) + 
                q_param.data * (1. - self.contrastive_loss_cfg.get('moco_momentum', 0.999))
            )

    def _enqueue(self, keys: torch.Tensor):
        """Enqueue new keys (non-SNP projected embeddings) into the queue."""
        num_keys = keys.size(0)
        if num_keys == 0:
            return  # Nothing to enqueue
        
        # Cap if more keys than queue size (rare, but prevents overflow)
        if num_keys > self.queue_size:
            keys = keys[:self.queue_size]
            num_keys = self.queue_size
        
        ptr = self.queue_ptr
        # Calculate space until end of queue
        space_to_end = self.queue_size - ptr
        
        if num_keys <= space_to_end:
            # No wrap-around needed: assign directly
            self.queue[ptr:ptr + num_keys] = keys
        else:
            # Wrap-around: Split into end-of-queue and start-of-queue
            # First part: from ptr to end
            self.queue[ptr:] = keys[:space_to_end]
            # Second part: from 0 to remaining
            remaining = num_keys - space_to_end
            self.queue[:remaining] = keys[space_to_end:]
        
        # Update pointer
        self.queue_ptr = (ptr + num_keys) % self.queue_size


    # overide compute_loss
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):

        # Extract original inputs that comes from data collator
        inputs = self._prepare_inputs(inputs) # Assuming this handles device placement
        input_ids = inputs.pop('input_ids')  # [B, seq_len]
        labels = inputs.pop('labels')  # [B, seq_len, 2] (assuming per-token labels)

        snp_labels = labels[..., 0]
        pathogenic_labels = labels[..., 1]

        outputs = model(input_ids=input_ids, labels=labels)
        logits = outputs.logits
        query_emb = outputs.hidden_state   # [batch, seq_len, d], anchors

        # Supervised loss
        supervised_loss = 0
        snp_logits = logits[0]
        snp_loss = self.snp_classifier_loss_fn(snp_logits.view(-1, snp_logits.shape[-1]), snp_labels.view(-1))
        supervised_loss += snp_loss
        if 'pathogenic_classifier' in self.supervised_loss_cfg['class_weights'].keys():
            pathogenic_logits = logits[1]     # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['pathogenic_classifier']]
            pathogenic_num_labels = pathogenic_logits.shape[-1]
            pathogenic_loss = self.pathogenic_classifier_loss_fn(
                pathogenic_logits.view(-1, pathogenic_num_labels), 
                pathogenic_labels.view(-1)
            )
            supervised_loss += pathogenic_loss

        # Contrastive loss
        batch_size, seq_len, d = query_emb.shape

        # generate anchor, positive and negative sample for contrastive learning
        if self.contrastive_loss_cfg.get('sample_mode', 'in_batch') == 'in_batch':  # 'in_batch' or 'corruption'
            # Collect all SNP positions and non-SNP mask
            # snp_indices = [torch.argmax(snp_labels[b, :]) for b in range(batch_size)]  # List of SNP idx per seq
            snp_mask = snp_labels == 1  # [batch, seq_len], true for SNP positions

            # Positives: Pool all SNP embeddings from batch (query encoder)
            # Anchor
            all_snp_queries = query_emb[snp_mask].view(-1, d)  # [batch, d] (since 1 per seq)

            # For each query, positives are all other SNPs in batch
            queries = all_snp_queries  # [batch, d]: queries torch.Size([16, 256])
            keys_pos_list = []  # Positives from key encoder
            for b in range(batch_size):
                # Exclude self, take others as positives
                other_indices = [i for i in range(batch_size) if i != b]
                if other_indices:
                    keys_pos = all_snp_queries[other_indices]  # [(batch-1), d]
                else:
                    keys_pos = torch.empty((0, d), device=self.args.device)  # No positives if batch=1
                keys_pos_list.append(keys_pos.unsqueeze(0))  # For stacking
            
            keys_pos = torch.cat(keys_pos_list, dim=0)  # [batch, (batch-1), d] or similar:  keys_pos torch.Size([16, 15, 256])
        
        else: # 'corruption'
            queries = []  # Anchors from query
            keys_pos_list = []  # Positives from key encoder
            for b in range(batch_size):
                snp_idx = snp_labels[b, :] == 1  # Single SNP position
                query = query_emb[b, snp_idx]  # [d]
                queries.append(query)
            
                positives = []
                with torch.no_grad():  # Key encoder for positives
                    for _ in range(self.contrastive_loss_cfg.get('corruption_num_augments', 2)):
                        aug_ids = corrupt_dna(
                            input_ids[b], 
                            self.processing_class, # self.tokenizer,
                            mask_prob=self.contrastive_loss_cfg.get('corruption_masking_prob', 0.15), 
                            mutate_prob=self.contrastive_loss_cfg.get('corruption_flip_prob', 0.1), 
                            enable_masking=self.contrastive_loss_cfg.get('corruption_enable_masking', True),
                        ).unsqueeze(0).to(self.args.device)

                        # aug_mask = inputs['attention_mask'][b].unsqueeze(0).to(self.args.device)
                        aug_outputs = self.key_encoder(input_ids=aug_ids, attention_mask=None, labels=labels)
                        aug_emb = aug_outputs.hidden_state[0]  # [seq_len, d]
                        # synth_idx = random.randint(1, seq_len - 2)
                        synth_idx = random.randint(0, seq_len)
                        positives.append(aug_emb[synth_idx])
                keys_pos_list.append(torch.stack(positives))  # [M, d] per batch item 

            queries = torch.stack(queries).view(-1, d)  # [batch, d] (since 1 per seq)
            keys_pos = torch.stack(keys_pos_list)  # [batch, M, d] （M = corruption_num_augments: keys_pos torch.Size([16, 2, 256])

        # Contrastuve loss
        if self.contrastive_loss_cfg.get('loss_type', 'info_nce_loss')=='info_nce_loss':
            # snp_indices = [torch.argmax(labels[b, :, 0]) for b in range(batch_size)]  # List of SNP idx per seq
            snp_mask = snp_labels == 1  # [batch, seq_len]
            non_snp_mask = ~snp_mask
            
            # Negatives: All (or sampled) non-SNP embeddings in batch
            negatives = query_emb[non_snp_mask].view(-1, d)  # [num_non_snp, d]

            # Compute InfoNCE loss (handles cases with few positives)
            if keys_pos.numel() > 0 and negatives.size(0) > 0:  # Only if there are positives and negatives
                contrast_loss = info_nce_loss(
                    queries, 
                    keys_pos, 
                    negatives, 
                    self.contrastive_loss_cfg.get('temperature', 0.5), 
                    self.contrastive_loss_cfg.get('info_nce_neg_sample_size', 512),
                )
            else:
                contrast_loss = torch.tensor(0.0, device=query_emb.device)  # Skip if insufficient samples (rare)

        else: # moco_loss
            # Collect non-SNP keys from key encoder (for enqueuing)
            with torch.no_grad():
                key_outputs = self.key_encoder(input_ids=input_ids, labels=labels)
                key_proj_emb = key_outputs.hidden_state  # [batch, seq_len, d]
                non_snp_mask = snp_labels == 0  # [batch, seq_len]
                enqueue_keys = key_proj_emb[non_snp_mask].view(-1, d)  # Flatten non-SNPs [num_non_snp, d]
                # Sample if too many (to fit queue dynamics; optional)
                if enqueue_keys.size(0) > self.queue_size // 10:  # Arbitrary limit
                    indices = torch.randperm(enqueue_keys.size(0))[:self.queue_size // 10]
                    enqueue_keys = enqueue_keys[indices]

            contrast_loss = moco_loss(
                queries, 
                keys_pos, 
                self.queue.clone().detach(), 
                self.contrastive_loss_cfg.get('temperature', 0.5),
            )

            # Enqueue and update key encoder after loss computation
            if enqueue_keys.size(0) > 0:
                self._enqueue(enqueue_keys)
            self._update_key_encoder()

        if hasattr(self.control, 'extra_losses') and self.control.extra_losses is not None and model.training:
            if snp_loss is not None:
                if self.args.n_gpu > 1:
                    snp_loss = snp_loss.mean()
                self.control.extra_losses['snp_classifier_loss'] += snp_loss.detach()/ self.args.gradient_accumulation_steps
            
            if pathogenic_loss is not None:
                if self.args.n_gpu > 1:
                    pathogenic_loss = pathogenic_loss.mean()
                self.control.extra_losses['pathogenic_classifier_loss'] += pathogenic_loss.detach()/ self.args.gradient_accumulation_steps
            
            if contrast_loss is not None:
                if self.args.n_gpu > 1:
                    contrast_loss = contrast_loss.mean()
                self.control.extra_losses['contrastive_loss'] += contrast_loss.detach()/ self.args.gradient_accumulation_steps

        total_loss = supervised_loss + self.contrastive_loss_cfg.get('lambda_contrast', 0.1) * contrast_loss
        return (total_loss, outputs.logits) if return_outputs else total_loss


    # # overide compute_loss
    # # This old version for sequence level contrastive loss
    # def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):

    #     # Extract original inputs that comes from data collator
    #     inputs = self._prepare_inputs(inputs) # Assuming this handles device placement
    #     orig_input_ids = inputs.pop('input_ids')  # [B, seq_len]
    #     labels = inputs.pop('labels')  # [B, seq_len, 2] (assuming per-token labels)

    #     snp_labels = labels[..., 0]
    #     pathogenic_labels = labels[..., 1]

    #     num_labels_cfg = self.args.downstreaming_task_cfg['num_labels']

    #     if self.args.model_train_mode == 'hybrid':

    #         pos_input_ids = inputs.pop('positive_input_ids', None)  # [B, seq_len] (augmented positives)
    #         # Stack originals + positives for single forward pass [2B, seq_len]
    #         combined_input_ids = torch.cat([orig_input_ids, pos_input_ids], dim=0)

    #         # Single forward call with hybrid mode
    #         hybrid_outputs = model(
    #             input_ids=combined_input_ids,
    #             attention_mask=None,  # Add if needed for combined
    #             mode='hybrid',
    #             labels=None,  # We'll compute losses here
    #         )

    #         # Slice outputs: First B for originals/anchor, next B for positives
    #         B = orig_input_ids.size(0)

    #         anchor_hidden = hybrid_outputs.contrastive_hidden_embeddings[:B]    # z_anchor [B, hidden]
    #         pos_hidden = hybrid_outputs.contrastive_hidden_embeddings[B:]       # z_pos [B, hidden]

    #         supervised_loss = 0
    #         # SNP classifier
    #         snp_logits = hybrid_outputs.logits[0][:B].contiguous()
    #         snp_num_labels = snp_logits.shape[-1]                              # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['snp_classifier']]
    #         # Supervised loss (focal or BCE on originals)
    #         snp_loss = self.snp_classifier_loss_fn(snp_logits.view(-1, snp_num_labels), snp_labels.view(-1))
    #         supervised_loss += snp_loss

    #         if 'pathogenic_classifier' in num_labels_cfg.keys():
    #             pathogenic_logits = hybrid_outputs.logits[1][:B].contiguous()                   # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['pathogenic_classifier']]
    #             pathogenic_num_labels = pathogenic_logits.shape[-1]

    #             pathogenic_loss = self.pathogenic_classifier_loss_fn(pathogenic_logits.view(-1, pathogenic_num_labels), pathogenic_labels.view(-1))
    #             supervised_loss += pathogenic_loss
            
    #         # Contrastive loss (InfoNCE)
    #         features = torch.cat([anchor_hidden, pos_hidden], dim=0)  # [2B, hidden]
    #         nce_loss = self.info_nce_loss(features)

    #         # Combined loss
    #         lambda_contrastive = self.args.loss_cfg.get('contrastive_lambda', 0.1) 
    #         total_loss = supervised_loss + lambda_contrastive * nce_loss

    #         # # Log individual losses
    #         # self.log({
    #         #     "train_loss_sup": loss_sup.item(),    # Focal loss (supervised)
    #         #     "train_loss_nce": loss_nce.item(),    # InfoNCE loss (contrastive)
    #         #     "train_total_loss": total_loss.item() # Combined
    #         # })
    #         if hasattr(self.control, 'extra_losses') and self.control.extra_losses is not None and model.training:
    #             if snp_loss is not None:
    #                 if self.args.n_gpu > 1:
    #                     snp_loss = snp_loss.mean()
    #                 self.control.extra_losses['snp_classifier_loss'] += snp_loss.detach()/ self.args.gradient_accumulation_steps
                
    #             if pathogenic_loss is not None:
    #                 if self.args.n_gpu > 1:
    #                     pathogenic_loss = pathogenic_loss.mean()
    #                 self.control.extra_losses['pathogenic_classifier_loss'] += pathogenic_loss.detach()/ self.args.gradient_accumulation_steps
                
    #             if nce_loss is not None:
    #                 if self.args.n_gpu > 1:
    #                     nce_loss = nce_loss.mean()
    #                 self.control.extra_losses['infonce_loss'] += nce_loss.detach()/ self.args.gradient_accumulation_steps

    #         return (total_loss, hybrid_outputs.logits) if return_outputs else total_loss
        
    #     else: # supervised
    #         sup_outputs = model(
    #             input_ids=orig_input_ids,
    #             attention_mask=None,  # Add if needed for combined
    #             mode='supervised',
    #             labels=None,  # We'll compute losses here
    #         )

    #         supervised_loss = 0
    #         # SNP classifier
    #         snp_logits = sup_outputs.logits[0]
    #         snp_num_labels = snp_logits.shape[-1]                              # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['snp_classifier']]
    #         # Supervised loss (focal or BCE on originals)
    #         snp_loss = self.snp_classifier_loss_fn(snp_logits.view(-1, snp_num_labels), snp_labels.view(-1))
    #         supervised_loss += snp_loss

    #         if 'pathogenic_classifier' in num_labels_cfg.keys():
    #             pathogenic_logits = sup_outputs.logits[1]                  # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['pathogenic_classifier']]
    #             pathogenic_num_labels = pathogenic_logits.shape[-1]
    #             pathogenic_loss = self.pathogenic_classifier_loss_fn(pathogenic_logits.view(-1, pathogenic_num_labels), pathogenic_labels.view(-1))
    #             supervised_loss += pathogenic_loss
            
    #         if hasattr(self.control, 'extra_losses') and self.control.extra_losses is not None and model.training:
    #             if snp_loss is not None:
    #                 if self.args.n_gpu > 1:
    #                     snp_loss = snp_loss.mean()
    #                 self.control.extra_losses['snp_classifier_loss'] += snp_loss.detach()/ self.args.gradient_accumulation_steps
                
    #             if pathogenic_loss is not None:
    #                 if self.args.n_gpu > 1:
    #                     pathogenic_loss = pathogenic_loss.mean()
    #                 self.control.extra_losses['pathogenic_classifier_loss'] += pathogenic_loss.detach()/ self.args.gradient_accumulation_steps

    #         return (supervised_loss, sup_outputs.logits) if return_outputs else total_loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):

        has_labels = all(inputs.get(k) is not None for k in self.label_names)
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            orig_input_ids = inputs['input_ids']
            orig_attention_mask = inputs.get('attention_mask', None)
            labels = inputs.get('labels', None)

            snp_labels = labels[..., 0].clone()
            pathogenic_labels = labels[..., 1].clone()

            outputs = model(input_ids=orig_input_ids, attention_mask=orig_attention_mask, labels=None)

            if has_labels:

                supervised_loss = 0
                # SNP classifier
                snp_logits = outputs.logits[0]
                
                snp_num_labels = snp_logits.shape[-1]                              # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['snp_classifier']]
                # Supervised loss (focal or BCE on originals)
                snp_loss = self.snp_classifier_loss_fn(snp_logits.view(-1, snp_num_labels), snp_labels.view(-1))
                supervised_loss += snp_loss

                if 'pathogenic_classifier' in self.args.downstreaming_task_cfg['num_labels'].keys():
                    pathogenic_logits = outputs.logits[1]                   # Supervised logits for originals SNP [B, seq_len, self.args.num_labels['pathogenic_classifier']]
                    pathogenic_num_labels = pathogenic_logits.shape[-1]
                    pathogenic_loss = self.pathogenic_classifier_loss_fn(pathogenic_logits.view(-1, pathogenic_num_labels), pathogenic_labels.view(-1))
                    supervised_loss += pathogenic_loss

                loss = supervised_loss.mean()  # From BinaryFocalLoss during eval

                if prediction_loss_only:
                    return (loss, None, None)
                
                return (loss, outputs.logits, labels)
            else:
                return (None, outputs.logits, None)
    

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval, start_time):
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            if is_torch_xla_available():
                xm.mark_step()

            logs: Dict[str, float] = {}

            # all_gather + mean() to get average loss over all processes
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()

            # reset tr_loss to zero
            tr_loss -= tr_loss

            logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            if grad_norm is not None:
                logs["grad_norm"] = grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            logs["learning_rate"] = self._get_learning_rate()

            if hasattr(self.control, 'extra_losses'):
                for k, v in self.control.extra_losses.items():
                    if v is not None:
                        logs[k] = self._nested_gather(v).mean().item()
                        # reset the loss
                        self.control.extra_losses[k] -= self.control.extra_losses[k]

                        logs[k] = round(logs[k] / (self.state.global_step - self._globalstep_last_logged), 4)

            logs.update(unwrap_model(model).get_extra_logging_dict()
                        if hasattr(unwrap_model(model), 'get_extra_logging_dict') else {})

            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()

            self.log(logs, start_time)

        metrics = None
        if self.control.should_evaluate:
            metrics = self._evaluate(trial, ignore_keys_for_eval)
            is_new_best_metric = self._determine_best_metric(metrics=metrics, trial=trial)

            if self.args.save_strategy == SaveStrategy.BEST:
                self.control.should_save = is_new_best_metric

        if self.control.should_save:
            self._save_checkpoint(model, trial)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)
    
    @property
    def tokenizer(self) -> Optional[PreTrainedTokenizerBase]:
        # logger.warning("Trainer.tokenizer is now deprecated. You should use Trainer.processing_class instead.")
        return self.processing_class
    
    def save_model(self, output_dir, _internal_call:bool = False, safe_serialization:bool = False):

        # save model weights
        self.model.save_pretrained(output_dir, safe_serialization=safe_serialization) 
        # is_main_process=False: not save model config file
        # if hasattr(self.model, 'backbone'):
        #     self.model.backbone.save_pretrained(output_dir, variant='backbone', safe_serialization=safe_serialization, is_main_process=False)

        # save tokenizer
        self.tokenizer.save_pretrained(output_dir)


# def token_cls_compute_metrics(eval_pred: EvalPrediction):
#     logits, labels = eval_pred.predictions, eval_pred.label_ids
#     # logits: [total_tokens, 2], labels: [total_tokens, 2] (flattened by Trainer)

#     # Apply sigmoid and threshold for binary predictions
#     probs = torch.sigmoid(torch.tensor(logits))  # [total_tokens, 2]
#     predictions = (probs > 0.5).int().numpy()  # [total_tokens, 2]

#     # Flatten labels (ensure same shape)
#     labels = labels.reshape(-1, 2) if labels.ndim > 2 else labels  # [total_tokens, 2]

#     # Compute per-label macro F1 (handles imbalance by averaging classes equally)
#     f1_snp = f1_score(labels[:, 0], predictions[:, 0], average='macro', zero_division=0)
#     f1_pathogenic = f1_score(labels[:, 1], predictions[:, 1], average='macro', zero_division=0)

#     # Additional metrics (e.g., precision/recall for insight)
#     precision_snp = precision_score(labels[:, 0], predictions[:, 0], average='macro', zero_division=0)
#     recall_snp = recall_score(labels[:, 0], predictions[:, 0], average='macro', zero_division=0)

#     # Overall average F1
#     avg_f1 = (f1_snp + f1_pathogenic) / 2

#     return {
#         'f1_snp': f1_snp,
#         'f1_pathogenic': f1_pathogenic,
#         'avg_f1': avg_f1,
#         'precision_snp': precision_snp,
#         'recall_snp': recall_snp,
#         # Add more as needed, e.g., for pathogenic
#     }


class ResumeLrCallback(TrainerCallback):  
    """Adjusts learning rate when resuming from checkpoint  
    
    Features:  
    - Applies new LR only when resuming training  
    - Works with multiple optimizer parameter groups  
    - Compatible with both single and distributed training  
    - Safe type checking for optimizer existence  
    
    Args:  
        resume_lr: Learning rate to apply when resuming  
        verbose: Whether to print confirmation message  
    """  
    
    def __init__(self, resume_lr: float=6e-4):  
        self.resume_lr = resume_lr  

    def on_train_begin(self, args, state, control, **kwargs):  
        """Detect resume scenario and update learning rates"""  
        if state.global_step == 0:  
            return  # Not a resume scenario  
        
        optimizer = kwargs.get('optimizer')  
        if not optimizer:  
            raise RuntimeError("Optimizer not available when trying to update learning rate")  
            
        # Update all parameter groups  
        for group in optimizer.param_groups:  
            group['lr'] = self.resume_lr  
            
        # if args.should_log:  
        #     print(f"\nResumed training detected (step {state.global_step}). "  
        #           f"Learning rate set to {self.resume_lr:.2e}")  

def _reset_lr_scheduler(
        lr_scheduler_type,
        num_training_steps, 
        num_warmup_steps, 
        optimizer):
    
    _n_no_warm_steps = num_training_steps - num_warmup_steps

    if lr_scheduler_type == "cosine_with_restarts":
        _scheduler_specific_kwargs = {
            "num_cycles": max(10, _n_no_warm_steps//1000)}
    else: 
        _scheduler_specific_kwargs = {}

    lr_scheduler = get_scheduler(
        lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        scheduler_specific_kwargs=_scheduler_specific_kwargs,
    )
    return lr_scheduler
        

