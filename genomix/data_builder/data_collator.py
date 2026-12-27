#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		data_collator.py
@Time    :   	2024/12/17 12:59:20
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

@Desc    :   	 data collator for training model

"""

from dataclasses import dataclass
from typing import Any, List, Mapping, NewType
import copy
import torch

from transformers import DataCollatorWithPadding # DataCollatorForTokenClassification # DataCollatorForLanguageModeling

from ..utils.constants import SPECIAL_TOKENS

InputDataClass = NewType("InputDataClass", Any)


@dataclass
class GenoMixDataCollatorForCausalLM:
    """
    Data collator for GenoMix model.

    Take a list of samples from a Dataset and collate them into a batch.

    ##
    # NOTE: GenoMixDataCollatorForCausalLM will do the following:
    # labels = batch['input_ids'].clone()
    # labels[labels == self.pad_token_id] = -100

    """
    def __init__(self, tokenizer, add_bos_token=False, add_eos_token=False):
        
        self.tokenizer = tokenizer

        self.add_bos_token = self.tokenizer.add_bos_token or add_bos_token
        self.add_eos_token = self.tokenizer.add_eos_token or add_eos_token


    def __call__(self, examples: List[InputDataClass]):
        """
        Collate the list of samples into a batch.

        """
        # Handle example is None
        examples = [example for example in examples if example is not None]

        if not isinstance(examples[0], Mapping):
            examples = [vars(example) for example in examples]

        # debug: print out the result
        # print(len(examples))
        # for example in examples:
        #     print(f"length: {len(example['input_ids'])}, {example['input_ids'][:10]}")

        first = examples[0] 
        batch = {}
        # for k, v in first.items():
        #     if isinstance(v, torch.Tensor):
        #         batch[k] = torch.stack([example[k] for example in examples])
        #     elif isinstance(v, list):
        #         batch[k] = torch.tensor([example[k] for example in examples], dtype=torch.long)
        #     elif isinstance(v, str):
        #         batch[k] = torch.tensor([
        #             list((map(int, example[k].split(',')))) for example in examples
        #         ], dtype=torch.long) 
        #     else:
        #         raise ValueError(f"Unsupported type: {type(v)}")

        for k, v in first.items():
            batch_example = []
            for example in examples:
                if isinstance(v, torch.Tensor):
                    k_example = example[k].tolist()
                elif isinstance(v, list):
                    k_example = example[k]
                elif isinstance(v, str):
                    k_example = list((map(int, example[k].split(','))))
                else:
                    raise ValueError(f"Unsupported type: {type(v)}")
                
                if self.add_bos_token:
                    if k == "input_ids":
                        k_example = [self.tokenizer.bos_token_id] + k_example
                    elif k == "attention_mask":
                        k_example = [1] + k_example
                    elif k == "special_tokens_mask":
                        k_example = [0] + k_example
                if self.add_eos_token:
                    if k == "input_ids":
                        k_example = k_example + [self.tokenizer.eos_token_id]
                    elif k == "attention_mask":
                        k_example = k_example + [1]
                    elif k == "special_tokens_mask":
                        k_example = k_example + [0]

                batch_example.append(k_example)

            batch[k] = torch.tensor(batch_example, dtype=torch.long)

        labels = batch["input_ids"].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        batch['labels'] = labels
        
        return batch
    

@dataclass
class GenoMixDataCollatorForMaskedLM:
    """
    Data collator for GenoMix model.

    Take a list of samples from a Dataset and collate them into a batch.

    """
    def __init__(self, tokenizer=None, mlm_probability=0.15, add_bos_token=False, add_eos_token=False):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability

        self.add_bos_token = self.tokenizer.add_bos_token or add_bos_token
        self.add_eos_token = self.tokenizer.add_eos_token or add_eos_token
    
    # Adapted from transformers.DataCollatorForLanguageModeling
    def torch_mask_tokens(self, inputs, special_tokens_mask=None):

        labels = inputs.clone()
        # We sample a few tokens in each sequence for MLM training (with probability `self.mlm_probability`)
        probability_matrix = torch.full(labels.shape, self.mlm_probability)

        if special_tokens_mask is None:
            special_tokens_mask = [
                self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
            ]
            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        else:
            special_tokens_mask = special_tokens_mask.bool()

        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # We only compute loss on masked tokens

        # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        # 10% of the time, we replace masked input tokens with random word
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]

        # The rest of the time (10% of the time) we keep the masked input tokens unchanged
        return inputs, labels

    def __call__(self, examples: List[InputDataClass]):
        """
        Collate the list of samples into a batch.

        """
        # Handle example is None
        examples = [example for example in examples if example is not None]

        if not isinstance(examples[0], Mapping):
            examples = [vars(example) for example in examples]

        # # debug: print out the result
        # print(f"totel example: {len(examples)}")
        # for example in examples:
        #     print(f"length: {len(example['input_ids'])}, {example['input_ids'][:10]}")

        first = examples[0] 
        batch = {}

        # for k, v in first.items():
        #     if isinstance(v, torch.Tensor):
        #         batch[k] = torch.stack([example[k] for example in examples])
        #     elif isinstance(v, list):
        #         batch[k] = torch.tensor([example[k] for example in examples])
        #     elif isinstance(v, str):
        #         batch[k] = torch.tensor([
        #             list((map(int, example[k].split(',')))) for example in examples
        #         ], dtype=torch.long)
        #     else:
        #         raise ValueError(f"Unsupported type: {type(v)}")
        
        for k, v in first.items():
            batch_example = []
            for example in examples:
                if isinstance(v, torch.Tensor):
                    k_example = example[k].tolist()
                elif isinstance(v, list):
                    k_example = example[k]
                elif isinstance(v, str):
                    k_example = list((map(int, example[k].split(','))))
                else:
                    raise ValueError(f"Unsupported type: {type(v)}")
                
                if self.add_bos_token:
                    if k == "input_ids":
                        k_example = [self.tokenizer.bos_token_id] + k_example
                    elif k == "attention_mask":
                        k_example = [1] + k_example
                    elif k == "special_tokens_mask":
                        k_example = [0] + k_example
                if self.add_eos_token:
                    if k == "input_ids":
                        k_example = k_example + [self.tokenizer.eos_token_id]
                    elif k == "attention_mask":
                        k_example = k_example + [1]
                    elif k == "special_tokens_mask":
                        k_example = k_example + [0]

                batch_example.append(k_example)

            batch[k] = torch.tensor(batch_example, dtype=torch.long)

        special_tokens_mask = batch.pop("special_tokens_mask", None)
        batch["input_ids"], batch["labels"] = self.torch_mask_tokens(
                batch["input_ids"], special_tokens_mask=special_tokens_mask
            )
        return batch    


@dataclass
class GenoMixDataCollatorForTokenClassification:
    """This data collator is used for SNP recognization and pathogenicity in a sequence.
    """

    def __init__(
        self, 
        # corrupted_flip_prob=0.15, 
        # corruption_type='random_flip', 
        # tokenizer=None, 
        add_bos_token=False, 
        add_eos_token=False
    ):
        self.add_bos_token = add_bos_token
        self.add_eos_token = add_eos_token

        # Sequence corruption for Contrastive learning and DIMLoss
        # self.corrupted_flip_prob = corrupted_flip_prob
        # self.corruption_type = corruption_type
        # self.tokenizer = tokenizer

    def __call__(self, examples: List[InputDataClass]):

        # Handle example is None
        examples = [example for example in examples if example is not None]

        if not isinstance(examples[0], Mapping):
            examples = [vars(example) for example in examples]
        
        # A example in examples at least has:
        # input_ids: list, e.g., length = 1024
        # input_ner: list, whether SNP or not, 0: not, 1: SNP (for training)
        # CLNSIG_id: int, 0: benign, 1: pathogenic  (for training)

        # NOTE
        # 1. we do not handle padding becuase we suppose the length is fixed-length during training
        # 2. always add_bos_token=False, add_eos_token=False 
        # 3. no special token added, therefore, attention mask always = 1
        # print(examples[0].keys())

        orig_input_ids = []
        snp_labels = [] # 2 x seq_len, 
        # positive_input_ids = []

        batch = {}

        for example in examples:  # batch_size 
            # input sequence
            input_ids = example['input_ids']  # original sequence

            labels_snp = example['input_ner']
            snp_loc = example['location']
            labels_clisigs = copy.deepcopy(labels_snp)
            labels_clisigs[snp_loc] = example['CLNSIG_id']
            snp_labels.append(torch.tensor([labels_snp, labels_clisigs], dtype=torch.long).T) 

            orig_seq = torch.tensor(input_ids, dtype=torch.long)
            # pos_seq = self._corrupt_sequence(
            #     orig_seq, 
            #     snp_loc, 
            #     is_positive=True, 
            #     corruption_type=self.corruption_type,
            #     flip_prob=self.corrupted_flip_prob)
            # NOTE: (No negative corruption needed anymore)
            # treat the batch as negatives (also known as "in-batch negatives")
            # neg_seq = self._corrupt_sequence(
            #     orig_seq, 
            #     snp_loc, 
            #     is_positive=False, 
            #     corruption_type=self.corruption_type,
            #     flip_prob=self.corrupted_flip_prob)
            
            orig_input_ids.append(orig_seq)
            # positive_input_ids.append(pos_seq)

        batch['labels'] = torch.stack(snp_labels, dim=0) # [batch_size, seq_len, 2]
        batch['input_ids'] = torch.stack(orig_input_ids, dim=0)
        # batch['positive_input_ids'] = torch.stack(positive_input_ids, dim=0)
    
        return batch
  
    # def _corrupt_sequence(
    #     self, 
    #     sequence, # tokenized DNA sequence
    #     true_snp_pos, 
    #     is_positive=True, 
    #     corruption_type='random_flip',
    #     flip_prob=0.15
    # ):
    #     corrupted = sequence.clone()
    #     flip_mask = torch.rand_like(sequence.float()) < flip_prob

    #     if is_positive:
    #         # Positive: Corrupt only non-SNP positions
    #         flip_mask[true_snp_pos] = False  # Preserve SNP
    #     else: # corruption_type == 'negative':
    #         # Negative: Always corrupt SNP, and possibly others
    #         flip_mask[true_snp_pos] = True  # Ensure SNP is flipped
        
    #     for pos in torch.where(flip_mask)[0]:
    #         if corruption_type == 'random_flip':
    #             current_nuc_id = corrupted[pos].item()
    #             new_nuc = torch.randint(0, 4, (1,)).item() # vocab (token): {"A": 0, "C": 1, "G": 2, "T": 3}
    #             while new_nuc == current_nuc_id:
    #                 new_nuc = torch.randint(0, 4, (1,)).item()
    #             corrupted[pos] = new_nuc

    #         elif corruption_type == 'complementary_flip':
    #             # complementary = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    #             complementary = {0: 3, 1: 2, 2: 1, 3: 0}

    #             current_nuc = corrupted[pos].item()
    #             new_nuc = complementary.get(current_nuc, current_nuc)
    #             corrupted[pos] = new_nuc
    #         elif corruption_type == 'mask':
    #             corrupted[pos] = self.tokenizer.mask_token_id

    #     return corrupted
        