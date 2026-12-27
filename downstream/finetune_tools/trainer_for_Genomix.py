import os
import math
import logging
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
logger = logging.getLogger(__name__)
from transformers import Trainer
from transformers.optimization import get_scheduler
from downstream.finetune_tools.lossfunction import FocalLoss,DynamicMSELoss,PearsonCorrelationLoss, ContrastiveLoss, FocalMSELoss, WeightedHuberLoss ,weighted_huber_loss
import random
from hyperopt import hp
'''
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, z1, z2, label):
        dist = F.pairwise_distance(z1, z2)
        print(dist)
        loss = (1 - label) * dist**2 + label * torch.clamp(self.margin - dist, min=0.0)**2
        return loss.mean()
'''
####################################################################
# # AF
####################################################################
class GenomixMaskAFTrainerClass(Trainer):

        def __init__(self, weight = None, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.weight = weight
            self.best_auc = 0.0
            self.best_model_path = None

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            refseq_ids = inputs.pop('refseq_id')
            labels_af = inputs.pop("labels")
            #print(f'labels_af is : {labels_af}')
            logits = model(input_ids=input_ids, refseq_ids=refseq_ids, labels=labels_af)
            #loss_mse = nn.MSELoss()
            #print(f"logits of compute_loss is {logits.shape}, dtype: {logits.dtype}")
            '''
            if self.weight is None:
                loss_fct = nn.CrossEntropyLoss()
            else:
                loss_fct = nn.CrossEntropyLoss(weight = self.weight)
            
            #fl_alpha = hp.uniform('fl_alpha', 0.1, 0.75),
            #fl_gamma = hp.uniform('fl_gamma', 0.5, 5)
            #loss_fct = FocalLoss(fl_alpha, fl_gamma)

            loss = loss_fct(logits.view(-1,2), labels.view(-1)) #.lgb_obj
            #print(f"loss is : {loss}")
            '''
            #alpha_af = torch.where(labels_af == 4, torch.full_like(labels_af, 0.25, dtype=torch.float32), torch.full_like(labels_af, 0.75, dtype=torch.float32))
            alpha_af = torch.where(labels_af == 0, torch.full_like(labels_af, 0.75, dtype=torch.float32),
            torch.where(labels_af == 1, torch.full_like(labels_af, 0.8, dtype=torch.float32),
            torch.where(labels_af == 2, torch.full_like(labels_af, 0.85, dtype=torch.float32),
            torch.where(labels_af == 3, torch.full_like(labels_af, 0.85, dtype=torch.float32),
            torch.where(labels_af == 4, torch.full_like(labels_af, 0.3, dtype=torch.float32),torch.full_like(labels_af, 0.85, dtype=torch.float32))))))

            alpha_af = alpha_af.view(-1)
            
            loss_fct = FocalLoss(alpha=alpha_af, gamma=3, reduction='sum')
            #loss_fct = nn.CrossEntropyLoss()
            #loss_af_fct = FocalMSELoss(gamma=1, reduction='sum')
            loss = loss_fct(logits.view(-1,6), labels_af.view(-1))
            #print(f'loss is :{loss}')
        
            return (loss, {"logits":logits,"labels":labels_af}) if return_outputs else loss 
        
        
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            
            
            auc = output.get('eval_auc')  # 假设compute_metrics返回了'mcc'作为评估指标之一
            
            if auc is not None and auc > self.best_auc:
                self.best_auc = auc
                
                # 创建一个独特的文件夹来保存最好的模型，可以根据时间戳或者随机字符串来命名以避免冲突
                
                
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                
                logger.info(f"New best model saved with MCC: {self.best_auc:.4f} at {self.best_model_path}")

            return output

class GenomixMaskLMAFTrainer(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_mse = 10.0
            self.best_model_path = None
            

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            refseq_ids = inputs.pop('refseq_ids')
            labels = inputs.pop("labels")
            weights = inputs.pop("weights").cuda()
           

            logits = model(input_ids=input_ids, refseq_ids=refseq_ids, labels=labels)
            loss_mse = nn.SmoothL1Loss(reduction='none') 
            #loss_mse = nn.MSELoss()
            #loss_mse = nn.BCEWithLogitsLoss()
            #loss_pr = PearsonCorrelationLoss()
            #loss_mse = DynamicMSELoss(alpha=0.3)
            #print(f"nonzero is {torch.nonzero(labels)}")
            #print(labels[labels != 0])
            #logits = F.sigmoid(logits.float())
            #print(f"logits3 softmax is :{logits3}")

            valid_mask = labels != -100
            label_af = labels[valid_mask]
            logits_af = logits[valid_mask]
            #loss_fct = WeightedHuberLoss(delta=0.1)

            #logits_af = torch.log1p(logits)
            #loss_af = (loss_af - loss_af.min()) / (loss_af.max() - loss_af.min())
            #print(label_afs[label_afs != -100])
            loss_per_sample = loss_mse(logits_af.view(-1), label_af.view(-1))
            loss_per_sample_squeezed = loss_per_sample.squeeze() # Shape: [batch_size]

            # 3. 手动加权并求平均（最常用）
            loss = (loss_per_sample_squeezed * weights).mean()
            #loss = weighted_huber_loss(logits_af.view(-1), label_af.view(-1), weights, delta=1.5)

            return (loss, {"logits":logits,"labels":labels}) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
        
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_mse, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)  
            mse = output.get('eval_mse')             
            if mse is not None and mse < self.best_mse:
                self.best_mse = mse               
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model") 
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                logger.info(f"New best model saved with MCC: {self.best_mse:.4f} at {self.best_model_path}")

            return output




class GenomixMaskLMAFTrainerCon(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            
        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids1 = inputs.pop('input_ids1')
            input_ids2 = inputs.pop('input_ids2')
            labels = inputs.pop("labels")
            print(f"input_ids1 lenth is : {input_ids1.shape}")
            print(f"input_ids2 lenth is : {input_ids2.shape}")
            print(f"labels lenth is : {labels.shape}")
            logits1 = model(input_ids=input_ids1)
            logits2 = model(input_ids=input_ids2)
            loss_mse = ContrastiveLoss
            #loss_mse = nn.BCEWithLogitsLoss()
            #loss_pr = PearsonCorrelationLoss()
            #loss_mse = DynamicMSELoss(alpha=0.3)
            #print(f"nonzero is {torch.nonzero(labels)}")
            #print(labels[labels != 0])
            #logits = F.sigmoid(logits.float())
            #print(f"logits3 softmax is :{logits3}")
            #valid_mask = labels != -100
            #label_af = labels[valid_mask]
            #logits_af = logits[valid_mask]
            label_af = torch.log1p(labels)
            logits1 = torch.log1p(logits1)
            logits2 = torch.log1p(logits2)
            #loss_af = (loss_af - loss_af.min()) / (loss_af.max() - loss_af.min())
            #print(label_afs[label_afs != -100])
            #loss = loss_mse(loss_af.view(-1).float(), label_af.view(-1).float())
            loss = loss_mse(logits1.view(-1), logits2.view(-1), label_af.view(-1))
            #loss2 = loss_pr(logits_af.view(-1), label_af.view(-1))
            #loss = loss1+loss2

            return loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
####################################################################
# # CLNSIG
####################################################################
class GenomixMaskLMCLNSIGTrainerTwo(Trainer):

        def __init__(self, weight = None,*args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.weight = weight
            self.best_auc = 0.0
            self.best_model_path = None


        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            refseq_ids = inputs.pop('refseq_id')           
            labels = inputs.pop("labels")           
            logits = model(input_ids=input_ids, refseq_ids=refseq_ids, labels=labels)

            #if self.weight is None:
            #    loss_fct = nn.CrossEntropyLoss()
            #else:
            #    loss_fct = nn.CrossEntropyLoss(weight = self.weight)

            #loss = loss_fct(logits.view(-1,2), labels.view(-1))
            alpha = torch.where(labels == 1, torch.full_like(labels, 0.85, dtype=torch.float32), torch.full_like(labels, 0.15, dtype=torch.float32))
            alpha = alpha.view(-1)
            #print(f"alpha.shape is : {alpha.shape}")
            loss_fct = FocalLoss(alpha=alpha, gamma=3, reduction='sum')
            loss = loss_fct(logits.view(-1,2),labels.view(-1))
            return (loss, {"logits": logits, "labels":labels }) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):

            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            #merge_path = os.path.join(output_dir, 'merge/')
            #if not os.path.exists(merge_path):
            #   os.makedirs(merge_path, exist_ok=True)
            #merged_model = self.model.merge_and_unload()
            #merged_model.save_pretrained(merge_path, safe_serialization=False)
            #torch.save(merged_model.state_dict(), os.path.join(merge_path, "pytorch_model.bin"))

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            
            
            auc = output.get('eval_auc')  # 假设compute_metrics返回了'mcc'作为评估指标之一
            
            if auc is not None and auc > self.best_auc:
                self.best_auc = auc
                
                # 创建一个独特的文件夹来保存最好的模型，可以根据时间戳或者随机字符串来命名以避免冲突
                
                
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                
                logger.info(f"New best model saved with MCC: {self.best_auc:.4f} at {self.best_model_path}")

            return output

class GenomixMaskLMCLNSIGFOCUSTrainer(Trainer):

        def __init__(self, alpha=None, gamma=2, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_mcc = 0.0
            self.best_model_path = None
            self.alpha = alpha
            self.gamma = gamma
                   

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            labels = inputs.pop("labels")

            logits = model(input_ids=input_ids,labels=labels)

            tran_logits = logits[0].view(-1, logits.shape[-1])
            tran_labels = labels.view(-1)

            labels_mask = tran_labels != -100

            valid_labels = tran_labels[labels_mask]

            valid_logits =tran_logits[labels_mask]
            loss_fct = FocalLoss(alpha=self.alpha, gamma=self.gamma)
            loss = loss_fct(valid_logits, valid_labels)
            
            return (loss, {"logits":logits,"labels": labels}) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)


class GenomixMaskLMCLNSIGTrainer(Trainer):

        def __init__(self, weight = None,*args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.weight = weight

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            labels = inputs.pop("labels")
            
            logits = model(input_ids=input_ids,labels=labels)

            if self.weight is None:
                loss_fct = nn.CrossEntropyLoss()
            else:
                loss_fct = nn.CrossEntropyLoss(weight = self.weight)

            loss = loss_fct(logits.view(-1,3), labels.view(-1))
            
            return (loss, {"logits": logits}) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            #merge_path = os.path.join(output_dir, 'merge/')
            #if not os.path.exists(merge_path):
            #   os.makedirs(merge_path, exist_ok=True)
            #merged_model = self.model.merge_and_unload()
            #merged_model.save_pretrained(merge_path, safe_serialization=False)
            #torch.save(merged_model.state_dict(), os.path.join(merge_path, "pytorch_model.bin"))



        

####################################################################
# # COMBINE
####################################################################

class TrainerMLMCombine(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_auc = 0.0
            self.best_model_path = None
            
        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            #masked_input_ids = inputs.pop('masked_input_ids')
            input_ids1 = inputs.pop('input_ids1')
            input_ids2 = inputs.pop('input_ids2')
            labels_ner1 = inputs.pop('location_ner1')
            labels_ner2 = inputs.pop('location_ner2')
            labels_pair = inputs.pop("location_pair")

            #print(f"input_ids1 lenghth is :{input_ids1.shape}")
            #print(f"input_ids2 lenghth is :{input_ids2.shape}")
            #print(f"labels_pair lenghth is :{len(labels_pair)}")

            labels_ner = inputs.pop("labels_ner")
            labels_clnsig = inputs.pop("labels_clnsig")
            labels_af = inputs.pop("labels_af")
            output = model(input_ids=input_ids, input_ids1=input_ids1, input_ids2=input_ids2)
            lhs1 = output.hidden_state_1
            lhs2 = output.hidden_state_2
            gathered1 = torch.stack([lhs1[i, idx] for i, idx in enumerate(labels_ner1)])
            gathered2 = torch.stack([lhs2[i, idx] for i, idx in enumerate(labels_ner2)])
            #print(f"gathered1 shape is :{gathered1.shape}")
            #print(f"gathered2 shape is :{gathered2.shape}")
            #output =  model(input_ids=input_ids)
            logtis_ner = output.logits_ner
            loss_fct = ContrastiveLoss()
            loss_fct2 = nn.CrossEntropyLoss()
            alpha = torch.where(labels_ner == 1, torch.full_like(labels_ner, 0.95, dtype=torch.float32), torch.full_like(labels_ner, 0.05, dtype=torch.float32))
            alpha = alpha.view(-1)
            loss_fct3 = FocalLoss(alpha=alpha,gamma=3, reduction='sum')
            loss_con = loss_fct(gathered1, gathered2 , labels_pair)
            #loss2 = loss_fct2(logits.view(-1,2),labels.view(-1))
            loss_fol = loss_fct3(logtis_ner.view(-1,2),labels_ner.view(-1))
            #print(f"loss is :{loss}")
            loss_ner =loss_con + loss_fol

            logtis_clnsig = output.logits_clnsig
            alpha_clnsig = torch.where(labels_clnsig == 1, torch.full_like(labels_clnsig, 0.85, dtype=torch.float32), torch.full_like(labels_clnsig, 0.15, dtype=torch.float32))
            alpha_clnsig = alpha_clnsig.view(-1)
            loss_clnsig_fct = FocalLoss(alpha=alpha_clnsig, gamma=3, reduction='sum')
            loss_clnsig = loss_clnsig_fct(logtis_clnsig.view(-1,3),labels_clnsig.view(-1))

            #print(f"fine loss is :{loss}")
            logtis_af = output.logits_af
            alpha_af = torch.where(labels_af == 0, torch.full_like(labels_af, 0.75, dtype=torch.float32),torch.where(labels_af == 1, torch.full_like(labels_af, 0.8),torch.where(labels_af == 2, torch.full_like(labels_af, 0.85),torch.where(labels_af == 3, torch.full_like(labels_af, 0.85),torch.where(labels_af == 4, torch.full_like(labels_af, 0.2),torch.where(labels_af == 5, torch.full_like(labels_af, 0.8),torch.full_like(labels_af, 0.9)))))))
            alpha_af = alpha_af.view(-1)
            #loss_af_fct = FocalMSELoss(gamma=1, reduction='sum')
            loss_af_fct = FocalLoss(alpha=alpha_af, gamma=3, reduction='sum')
            loss_af = loss_af_fct(logtis_af.view(-1,7),labels_af.view(-1))
            loss = loss_ner + loss_clnsig + loss_af

            return (loss, {"logits": (logtis_ner, logtis_clnsig, logtis_af),"labels":(labels_ner, labels_clnsig, labels_af)}) if return_outputs else loss

    
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):           
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            ignore_keys = ["hidden_state_1","hidden_state_2"]
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            

            auc = output.get('eval_ner_auc')  # 假设compute_metrics返回了'mcc'作为评估指标之一
            
            if auc is not None and auc > self.best_auc:
                self.best_auc = auc               
                # 创建一个独特的文件夹来保存最好的模型，可以根据时间戳或者随机字符串来命名以避免冲突                              
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                
                logger.info(f"New best model saved with MCC: {self.best_auc:.4f} at {self.best_model_path}")

            return output
        '''
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            # 确保返回所有需要的输出
            with torch.no_grad(): 
                
                outputs = model(**inputs)
                
                loss = outputs.logits_dict["loss"]
                logits = (outputs.logits_dict["logits1"],outputs.logits_dict["logits2"],outputs.logits_dict["logits3"])
                labels = {"labels1":inputs.get("labels1"),"labels2":inputs.get("labels2"),"labels3":inputs.get("labels3")}
                
                return (loss,logits,labels)
        '''    

class TrainerMLMCombine2(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_auc = 0.0
            self.best_model_path = None
            
        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            input_ids1 = inputs.pop('input_ids1')
            input_ids2 = inputs.pop('input_ids2')
            labels_ner1 = inputs.pop('location_ner1')
            labels_ner2 = inputs.pop('location_ner2')
            labels_pair = inputs.pop("location_pair")
            labels_ner = inputs.pop("labels_ner")
            labels_clnsig = inputs.pop("labels_clnsig")
            output = model(input_ids=input_ids, input_ids1=input_ids1, input_ids2=input_ids2)
            lhs1 = output.hidden_state_1
            lhs2 = output.hidden_state_2
            gathered1 = torch.stack([lhs1[i, idx] for i, idx in enumerate(labels_ner1)])
            gathered2 = torch.stack([lhs2[i, idx] for i, idx in enumerate(labels_ner2)])

            logtis_ner = output.logits_ner
            loss_fct = ContrastiveLoss()
            loss_fct2 = nn.CrossEntropyLoss()
            alpha = torch.where(labels_ner == 1, torch.full_like(labels_ner, 0.75, dtype=torch.float32), torch.full_like(labels_ner, 0.25, dtype=torch.float32))
            alpha = alpha.view(-1)
            loss_fct3 = FocalLoss(alpha=alpha,gamma=3, reduction='sum')
            loss_con = loss_fct(gathered1, gathered2 , labels_pair)
            #loss2 = loss_fct2(logits.view(-1,2),labels.view(-1))
            loss_fol = loss_fct3(logtis_ner.view(-1,2),labels_ner.view(-1))
            loss_ner =loss_con + loss_fol

            logtis_clnsig = output.logits_clnsig
            alpha_clnsig = torch.where(labels_clnsig == 1, torch.full_like(labels_clnsig, 0.75, dtype=torch.float32), torch.full_like(labels_clnsig, 0.25, dtype=torch.float32))
            alpha_clnsig = alpha_clnsig.view(-1)
            loss_clnsig_fct = FocalLoss(alpha=alpha_clnsig, gamma=3, reduction='sum')
            loss_clnsig = loss_clnsig_fct(logtis_clnsig.view(-1,2),labels_clnsig.view(-1))

            loss = loss_ner + loss_clnsig

            return (loss, {"logits": (logtis_ner, logtis_clnsig),"labels":(labels_ner, labels_clnsig)}) if return_outputs else loss

    
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):           
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            ignore_keys = ["hidden_state_1","hidden_state_2"]
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            

            auc = output.get('eval_ner_auc')  # 假设compute_metrics返回了'mcc'作为评估指标之一
            
            if auc is not None and auc > self.best_auc:
                self.best_auc = auc               
                # 创建一个独特的文件夹来保存最好的模型，可以根据时间戳或者随机字符串来命名以避免冲突                              
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                
                logger.info(f"New best model saved with MCC: {self.best_auc:.4f} at {self.best_model_path}")

            return output
        
class TrainerMLMCombine3(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_auc = 0
            self.best_model_path = None
            
        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            input_ids1 = inputs.pop('input_ids1')
            input_ids2 = inputs.pop('input_ids2')
            labels_ner1 = inputs.pop('location_ner1')
            labels_ner2 = inputs.pop('location_ner2')
            labels_pair = inputs.pop("location_pair")
            labels_ner = inputs.pop("labels_ner")
            labels_clnsig = inputs.pop("labels_clnsig")
            output = model(input_ids=input_ids)
            lhs = output.hidden_state
            gathered1 = lhs[input_ids1,labels_ner1,:]
            gathered2 = lhs[input_ids2,labels_ner2,:]
            #print(f"gathered1 shape is :{gathered1.shape}")
            #print(f"gathered2 shape is :{gathered2.shape}")
            logtis_ner = output.logits_ner
            loss_fct = ContrastiveLoss()
            loss_fct2 = nn.CrossEntropyLoss()
            alpha = torch.where(labels_ner == 1, torch.full_like(labels_ner, 0.98, dtype=torch.float32), torch.full_like(labels_ner, 0.02, dtype=torch.float32))
            alpha = alpha.view(-1)
            loss_fct3 = FocalLoss(alpha=alpha, gamma=3, reduction='sum')
            loss_con = loss_fct(gathered1, gathered2 , labels_pair)
            #loss2 = loss_fct2(logits.view(-1,2),labels.view(-1))
            loss_fol = loss_fct3(logtis_ner.view(-1,2),labels_ner.view(-1))
            loss_ner =loss_con + loss_fol

            logtis_clnsig = output.logits_clnsig
            #alpha_clnsig = torch.where(labels_clnsig == 1, torch.full_like(labels_clnsig, 0.75, dtype=torch.float32), torch.full_like(labels_clnsig, 0.25, dtype=torch.float32))
            alpha_clnsig = torch.where(labels_clnsig == 0, 
                                    torch.full_like(labels_clnsig, 0.15, dtype=torch.float32),
                                    torch.where(labels_clnsig == 2,
                                            torch.full_like(labels_clnsig, 0.15, dtype=torch.float32),
                                            torch.full_like(labels_clnsig, 0.7, dtype=torch.float32)))
            alpha_clnsig = alpha_clnsig.view(-1)
            loss_clnsig_fct = FocalLoss(alpha=alpha_clnsig, gamma=3, reduction='sum')
            loss_clnsig = loss_clnsig_fct(logtis_clnsig.view(-1,3),labels_clnsig.view(-1))

            ########
            # add KL
            ########
            #mutation_probs = F.softmax(logtis_ner, dim = -1)[..., 1]  # 变异概率
            #predicted_ratio = mutation_probs.mean()
            #self.target_ratio =0.001
            # KL散度约束预测比例
            #ratio_loss = F.kl_div(
            #    F.log_softmax(torch.tensor([predicted_ratio, 1-predicted_ratio]), dim=0),
            #    F.softmax(torch.tensor([self.target_ratio, 1-self.target_ratio]), dim=0),
            #    reduction='mean'
            #)
            #probs = F.softmax(logtis_ner, dim=-1)
            #mutation_probs = probs[..., 1]
            #predicted_ratio = mutation_probs.mean()          
            # 方法1: MSE损失约束比例
            #ratio_loss = F.mse_loss(predicted_ratio, torch.tensor(self.target_ratio, device=logtis_ner.device))

            loss = loss_ner + loss_clnsig    #+ ratio_loss

            return (loss, {"logits": (logtis_ner, logtis_clnsig),"labels":(labels_ner, labels_clnsig)}) if return_outputs else loss

    
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):           
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            ignore_keys = ["hidden_state_1","hidden_state_2"]
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            

            auc = output.get('eval_ner_auc')  # 假设compute_metrics返回了'mcc'作为评估指标之一
            
            if auc is not None and auc > self.best_auc:
                self.best_auc = auc               
                # 创建一个独特的文件夹来保存最好的模型，可以根据时间戳或者随机字符串来命名以避免冲突                              
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                
                logger.info(f"New best model saved with MCC: {self.best_auc:.4f} at {self.best_model_path}")

            return output

####################################################################
# # ner
####################################################################

class GenomixNerTrainerConft(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_mcc = 0.0
            self.best_model_path = None

        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            labels = inputs.pop('labels')
            input_ids1 = inputs.pop('input_ids1')
            input_ids2 = inputs.pop('input_ids2')
            labels_ner1 = inputs.pop('labels_ner1')
            labels_ner2 = inputs.pop('labels_ner2')
            refseq_id = inputs.pop("refseq_id")
            #print(f"labels_ner1 lenght is : {len(labels_ner1)}")
            #print(f"labels_ner2 lenght is : {len(labels_ner2)}")
            labels_pair = inputs.pop("labels_pair")
            #print(f"labels shap is : {labels}")
            #output1 = model(input_ids=input_ids1)
            output1, output2 = model(input_ids1=input_ids1, input_ids2=input_ids2)
            lhs1 = output1
            lhs2 = output2
            gathered1 = torch.stack([lhs1[i, idx] for i, idx in enumerate(labels_ner1)])
            gathered2 = torch.stack([lhs2[i, idx] for i, idx in enumerate(labels_ner2)])
            #print(f"gathered1 shape is :{gathered1.shape}")
            #print(f"gathered2 shape is :{gathered2.shape}")
            logits =  model(input_ids = input_ids ,labels = labels) #,refseq_id = refseq_id
            print(logits.shape)
            print(logits)
            loss_fct = ContrastiveLoss()
            loss_fct2 = nn.CrossEntropyLoss()
            alpha = torch.where(labels == 1, torch.full_like(labels, 0.65, dtype=torch.float32), torch.full_like(labels, 0.35, dtype=torch.float32))
            alpha = alpha.view(-1)
            loss_fct3 = FocalLoss(alpha=alpha,gamma=3, reduction='sum')
            loss = loss_fct(gathered1, gathered2 , labels_pair)
            #loss2 = loss_fct2(logits.view(-1,2),labels.view(-1))
            loss3 = loss_fct3(logits.view(-1,2),labels.view(-1))
            #print(f"loss is :{loss}")
            loss =loss + loss3
            #print(f"fine loss is :{loss}")
            return (loss, {"logits": logits,"labels":labels.view(-1)}) if return_outputs else loss 

    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):

            self.model.save_pretrained(output_dir)

            #self.model.backbone.save_pretrained(output_dir, variant='backbone', safe_serialization=False, is_main_process=False)

            self.tokenizer.save_pretrained(output_dir)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)           
            mcc = output.get('eval_mcc') 
            
            if mcc is not None and mcc > self.best_mcc:
                self.best_mcc = mcc                
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)               
                logger.info(f"New best model saved with MCC: {self.best_mcc:.4f} at {self.best_model_path}")

            return output    

class GenomixMaskLMNerTrainer(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            
        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            labels = inputs.pop("labels")
            #print(labels.dtype)
            #print(torch.unique(labels))
            #print(f"labels.shape is:{labels.shape}")
            logits = model(input_ids=input_ids,labels=labels)
            #loss_fct = nn.CrossEntropyLoss()
            alpha = torch.where(labels == 1, torch.full_like(labels, 0.9, dtype=torch.float32), torch.full_like(labels, 0.1, dtype=torch.float32))
            alpha = alpha.view(-1)
            #print(f"alpha.shape is : {alpha.shape}")
            loss_fct = FocalLoss(alpha=alpha,gamma=2, reduction='sum')
            loss = loss_fct(logits.view(-1,2),labels.view(-1))
            
            return (loss, {"logits": logits}) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

class GenomixMaskLMNerTrainerCon(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            
        

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids1 = inputs.pop('input_ids1')
            input_ids2 = inputs.pop('input_ids2')
            labels_ner1 = inputs.pop('labels_ner1')
            labels_ner2 = inputs.pop('labels_ner2')
            #print(f"labels_ner1 lenght is : {len(labels_ner1)}")
            #print(f"labels_ner2 lenght is : {len(labels_ner2)}")
            labels = inputs.pop("labels")
            #print(f"labels shap is : {labels.shape}")
            #output1 = model(input_ids=input_ids1)
            output1, output2 = model(input_ids1=input_ids1, input_ids2=input_ids2, token_index1 = labels_ner1,token_index2 = labels_ner2)
            #lhs1 = output1.last_hidden_state
            #lhs2 = output2.last_hidden_state
            #gathered1 = torch.stack([lhs1[i, idx] for i, idx in enumerate(labels_ner1)])
            #gathered2 = torch.stack([lhs2[i, idx] for i, idx in enumerate(labels_ner2)])
            #print(f"gathered1 shape is :{gathered1.shape}")
            #print(f"gathered2 shape is :{gathered2.shape}")
            loss_fct = ContrastiveLoss()
            loss = loss_fct(output1, output2 , labels)
            print(loss)
            return loss
            #print(logits)
            #logits = logits
            #print(logits.shape)
            '''
            if isinstance(logits, tuple):
                # Depending on the model and config, logits may contain extra tensors,
                # like past_key_values, but logits always come first
                logits = logits[0]
            #print(logits.shape)
            valid_logits1 = logits1.view(-1,logits.shape[-1])
            valid_lables = labels.view(-1)
            #print(f"valid_logits.shape after view is : {valid_logits.shape}")
            labels_mask = valid_lables != 0
            valid_logits = valid_logits[labels_mask]
            z1,z2 =torch.split(valid_logits, [valid_logits.shape[0]//2, valid_logits.shape[0] - valid_logits.shape[0]//2], dim=0)
            
            neg_mask = labels != 1
            neg_logits =logits[neg_mask]
            indices = torch.randperm(neg_logits.shape[0])[:(valid_logits.shape[0])*2].to(neg_logits.device)
            selected_tensor = neg_logits[indices] 
            n1,n2 =torch.split(selected_tensor, [selected_tensor.shape[0]//2, selected_tensor.shape[0] - selected_tensor.shape[0]//2], dim=0)
            n11,n12 = torch.split(n1, [n1.shape[0]//2, n1.shape[0] - n1.shape[0]//2], dim=0)
            n21,n22 = torch.split(n2, [n2.shape[0]//2, n2.shape[0] - n2.shape[0]//2], dim=0)

            loss_fct = ContrastiveLoss()
            m = valid_logits.shape[0]//2
            pos_lable = torch.tensor([1] * m).to(neg_logits.device)
            neg_lable = torch.tensor([0] * m).to(neg_logits.device)
            loss1 = loss_fct(z1, z2, pos_lable)
            loss2 = loss_fct(z1, n11, neg_lable)
            loss3 = loss_fct(z1, n12, neg_lable)
            loss4 = loss_fct(z2, n21, neg_lable)
            loss5 = loss_fct(z2, n22, neg_lable)
            loss = loss1+loss2+loss3+loss4+loss5
            
            return (loss, {"logits": logits}) if return_outputs else loss 
            '''
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            self.model.save_pretrained(output_dir, safe_serialization = False)

            self.model.backbone.save_pretrained(output_dir, variant='backbone', safe_serialization=False, is_main_process=False)

            self.tokenizer.save_pretrained(output_dir)


####################################################################
#  GETx
####################################################################
class GenomixMaskGTEx(Trainer):

        def __init__(self, weight = None,*args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.weight = weight
            self.best_auc = 0.0
            self.best_model_path = None


        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            refseq_ids = inputs.pop('refseq_id')           
            labels = inputs.pop("labels")           
            logits = model(input_ids=input_ids, refseq_ids=refseq_ids, labels=labels)

            if self.weight is None:
                loss_fct = nn.CrossEntropyLoss()
            else:
                loss_fct = nn.CrossEntropyLoss(weight = self.weight)

            loss = loss_fct(logits.view(-1,2), labels.view(-1))
            return (loss, {"logits": logits, "labels":labels }) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):

            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            #merge_path = os.path.join(output_dir, 'merge/')
            #if not os.path.exists(merge_path):
            #   os.makedirs(merge_path, exist_ok=True)
            #merged_model = self.model.merge_and_unload()
            #merged_model.save_pretrained(merge_path, safe_serialization=False)
            #torch.save(merged_model.state_dict(), os.path.join(merge_path, "pytorch_model.bin"))

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_auc, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
            
            
            auc = output.get('eval_auc')  # 假设compute_metrics返回了'mcc'作为评估指标之一
            
            if auc is not None and auc > self.best_auc:
                self.best_auc = auc
                
                # 创建一个独特的文件夹来保存最好的模型，可以根据时间戳或者随机字符串来命名以避免冲突
                
                
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model")
                
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                
                logger.info(f"New best model saved with MCC: {self.best_auc:.4f} at {self.best_model_path}")

            return output


####################################################################
#  Effect Size
####################################################################
class GenomixMaskESTrainer(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_mse = 10.0
            self.best_model_path = None
            

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            refseq_ids = inputs.pop('refseq_ids')
            labels = inputs.pop("labels")
           

            logits = model(input_ids=input_ids, refseq_ids=refseq_ids, labels=labels)
            #loss_mse = nn.SmoothL1Loss() 
            loss_mse = nn.MSELoss()
            #loss_mse = nn.BCEWithLogitsLoss()
            #loss_pr = PearsonCorrelationLoss()
            #loss_mse = DynamicMSELoss(alpha=0.3)
            #print(f"nonzero is {torch.nonzero(labels)}")
            #print(labels[labels != 0])
            #logits = F.sigmoid(logits.float())
            #print(f"logits3 softmax is :{logits3}")

            valid_mask = labels != -100
            label_af = labels[valid_mask]
            logits_af = logits[valid_mask]
            #loss_fct = WeightedHuberLoss(delta=0.1)

            #logits_af = torch.log1p(logits)
            #loss_af = (loss_af - loss_af.min()) / (loss_af.max() - loss_af.min())
            #print(label_afs[label_afs != -100])
            loss = loss_mse(logits_af.view(-1), label_af.view(-1))
            return (loss, {"logits":logits,"labels":labels}) if return_outputs else loss 
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
        
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_mse, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)  
            mse = output.get('eval_mse')             
            if mse is not None and mse < self.best_mse:
                self.best_mse = mse               
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model") 
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                logger.info(f"New best model saved with MCC: {self.best_mse:.4f} at {self.best_model_path}")

            return output


####################################################################
#  CRF
####################################################################
class TrainerMLMCRF(Trainer):

        def __init__(self, *args, your_custom_arg=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.remove_unused_columns = False
            self.best_mcc = 0
            self.best_model_path = None
            

        def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
            #print(inputs)
            inputs = self._prepare_inputs(inputs) # inputs is a dict with keys: ['input_ids']
            input_ids = inputs.pop('input_ids')
            labels_ner = inputs.pop("labels_ner")
            labels_clnsig = inputs.pop("labels_clnsig")
            output = model(input_ids=input_ids, labels_ner=labels_ner, labels_clnsig = labels_clnsig)
            loss = output.loss
            logits_ner = output.logits_ner
            logits_clnsig = output.logits_clnsig
            if loss.dim() > 0:
                loss = loss.mean()
            return (loss, {"logits": (logits_ner, logits_clnsig), "labels":(labels_ner, labels_clnsig)}) if return_outputs else loss
    
        def create_scheduler(
            self,
            num_training_steps: int,
            optimizer: torch.optim.Optimizer = None
        ):
            # 保留原有的调度器创建逻辑
            if self.lr_scheduler is None:
                n_warm_steps = self.args.get_warmup_steps(num_training_steps)
                _no_warm_steps = num_training_steps - n_warm_steps
                if self.args.lr_scheduler_type == "cosine_with_restarts":
                    _scheduler_specific_kwargs = {
                        "num_cycles": max(10, _no_warm_steps // self.args.num_steps_per_cycle)}
                else:
                    _scheduler_specific_kwargs = self.args.lr_scheduler_kwargs
                self.lr_scheduler = get_scheduler(
                    self.args.lr_scheduler_type,
                    optimizer=self.optimizer if optimizer is None else optimizer,
                    num_warmup_steps=n_warm_steps,
                    num_training_steps=num_training_steps,
                    scheduler_specific_kwargs=_scheduler_specific_kwargs,
                )
                self._created_lr_scheduler = True
            return self.lr_scheduler

        def save_model(self, output_dir, _internal_call: bool = False):
            
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)
        
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
            global best_mcc, best_model_path
            
            output = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)  
            mcc = output.get('eval_ner_mcc')             
            if mcc is not None and mcc > self.best_mcc:
                self.best_mcc = mcc               
                self.best_model_path = os.path.join(self.args.output_dir, f"best_model") 
                self.model.save_pretrained(self.best_model_path)
                self.tokenizer.save_pretrained(self.best_model_path)
                logger.info(f"New best model saved with MCC: {self.best_mcc:.4f} at {self.best_model_path}")
            return output
