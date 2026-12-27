import os
import math
import logging
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, List, Mapping, NewType, Dict, Union
from downstream.finetune_tools.Data_preprocess_AF import FrequencyTransformer
import random
logger = logging.getLogger(__name__)

####################################################################
# # AF
####################################################################
class DataCollatorForMaskedAFClass:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]
            batch = {}
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                )
            batch["refseq_id"] = batch["input_ids"].clone()

            for x,exa in enumerate(examples):
                batch["refseq_id"][x,exa["location"]]=self.tokenizer(exa["ref"])['input_ids'][0]

            d1, d2 = batch["input_ids"].shape[:2]
            #AF_mask = torch.full((len(examples), len(examples[0]['input_ids'])), -100, dtype=torch.float32)
            AF_lable = torch.full((d1, d2), -100, dtype=torch.long)
            for x,exa in enumerate(examples):
                AF_lable[x,exa['location']] =  exa['AF_id']

            batch["labels"] = AF_lable  #torch.tensor([example["AF"] for example in examples], dtype=torch.long)
            batch["MC"] = [example["MC"] for example in examples]
            batch["chr"] = [example["chr"] for example in examples]
            batch["pos"] = [example["pos"] for example in examples]           
            batch["ref"] = [example["ref"] for example in examples]
            batch["alt"] = [example["alt"] for example in examples] 
            return batch


class DataCollatorForMaskedLMAF:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {}
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                )
            batch["refseq_ids"] = batch["input_ids"].clone()
            for x,exa in enumerate(examples):
                batch["refseq_ids"][x,exa["location"]]=self.tokenizer(exa["ref"])['input_ids'][0] 

            batch["AF"] =  torch.tensor([float(example["AF"]) for example in examples], dtype=torch.float64)
            #freq_transformer = FrequencyTransformer()
            #normalized_freq = freq_transformer.fit_transform(batch["AF"])
            #weights = freq_transformer.calculate_weights(batch["AF"])

            d1, d2 = batch["input_ids"].shape[:2]
            AF_mask = torch.full((d1, d2), -100, dtype=torch.float32)
            for x,exa in enumerate(examples): 
                if 'AF' in exa and exa['AF'] != None:
                    AF_mask[x,exa['location']] =  exa["normalized_AF"] 
            batch["weights"] =  torch.tensor([example["weight"] for example in examples] , dtype=torch.float32)    
            batch["labels"] = AF_mask #torch.tensor([example["AF"] for example in examples], dtype=torch.long)
            batch["MC"] = [example["MC"] for example in examples]
            #print(batch)  
            return batch
        


        
####################################################################
# # CLNSIG
####################################################################
        
class DataCollatorForMaskedLMCLNSIG:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {}

            '''
            for k, v in first.items():
                batch_example = []
                for example in examples:
                    if isinstance(v, torch.Tensor):
                        k_example = example[k].tolist()
                    elif isinstance(v, list):
                        k_example = example[k]
                    elif isinstance(v, str):
                        k_example = list((map(int, example[k].split(','))))
                    elif isinstance(v, int):
                        k_example = example[k]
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

                batch[k] = batch_example #torch.tensor(batch_example, dtype=torch.long)
            ''' 

            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                ) 
            batch["refseq_id"] = batch["input_ids"].clone()
            for x,exa in enumerate(examples):
                batch["refseq_id"][x,exa["location"]]=self.tokenizer(exa["ref"])['input_ids'][0]  

            CLNSIG_mask = torch.full((len(examples), len(examples[0]['input_ids'])), -100, dtype=torch.long)
            for x,exa in enumerate(examples):
                
                CLNSIG_mask[x,exa['location']] = exa['CLNSIG_id']
            batch["labels"] = CLNSIG_mask #torch.tensor([example["AF"] for example in examples], dtype=torch.long)          
            batch["MC"] = [example["MC"] for example in examples]
            batch["chr"] = [example["chr"] for example in examples]
            batch["pos"] = [example["pos"] for example in examples]           
            batch["ref"] = [example["ref"] for example in examples]
            batch["alt"] = [example["alt"] for example in examples]
            return batch

####################################################################
# # COMBINE
####################################################################

class DataCollatorMLMCombine:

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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            batch = {} 
            
            input_ids_pos1 = []
            input_ids_pos2 = []
            location_pos1 = []
            location_pos2 = []
            input_ids_neg1 = []
            input_ids_neg2 = []
            location_neg1 = []
            location_neg2 = []
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            #batch["labels"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                )
            
            for i in range(len(examples)):
                ids_i = examples[i]["input_ids"]
                labels_i = examples[i]["input_ner"]
                #location_i = examples[i]["location"]
                for j in range(len(examples)):
                    if i >= j: continue   
                    ids_j = examples[j]["input_ids"]
                    labels_j = examples[j]["input_ner"]
                    #location_j = examples[j]["location"]
                    for idx_i, lbl_i in enumerate(labels_i):
                        if lbl_i != 1: continue
                        for idx_j, lbl_j in enumerate(labels_j):
                            if lbl_j == 1 :
                                input_ids_pos1.append(ids_i)
                                input_ids_pos2.append(ids_j)
                                location_pos1.append(idx_i)
                                location_pos2.append(idx_j)
                            elif lbl_j == 0:
                                if random.random() < 0.03:
                                    input_ids_neg1.append(ids_i)
                                    input_ids_neg2.append(ids_j)
                                    location_neg1.append(idx_i)
                                    location_neg2.append(idx_j)
            input_id_neg1 = random.sample(input_ids_neg1, len(input_ids_pos1)+2)
            selected_indices = [input_ids_neg1.index(x) for x in input_id_neg1]
            input_id_neg2 = [input_ids_neg2[i] for i in selected_indices]
            location_neg1 = [location_neg1[i] for i in selected_indices]
            location_neg2 = [location_neg2[i] for i in selected_indices]
            pair_labels = [1] * len(input_ids_pos1) + [0] * len(input_id_neg1)
            batch["input_ids1"] = torch.tensor((input_ids_pos1 + input_id_neg1))
            batch["input_ids2"] = torch.tensor((input_ids_pos2 + input_id_neg2))
            batch["location_ner1"] = torch.tensor((location_pos1 + location_neg1), dtype=torch.long)  
            batch["location_ner2"] = torch.tensor((location_pos2 + location_neg2), dtype=torch.long)  
            batch["location_pair"] = torch.tensor(pair_labels, dtype=torch.long)  
            
            d1, d2 = batch["input_ids"].shape[:2]
            CLNSIG_lable = torch.full((d1, d2), -100, dtype=torch.long)
            AF_lable = torch.full((d1, d2), -100, dtype=torch.long)

            for x,exa in enumerate(examples):
                CLNSIG_lable[x,exa['location']] = exa['CLNSIG_id'] 
                if 'AF' in exa and exa['AF'] != None:
                    AF_lable[x,exa['location']] =  exa['AF_id']
                else:
                    AF_lable[x,exa['location']] = 6
            batch["labels_ner"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)         
            batch["labels_clnsig"] = CLNSIG_lable
            batch["labels_af"] = AF_lable
            
            #print(batch)  
            return batch

class DataCollatorMLMCombine2:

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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            batch = {} 
            
            input_ids_pos1 = []
            input_ids_pos2 = []
            location_pos1 = []
            location_pos2 = []
            input_ids_neg1 = []
            input_ids_neg2 = []
            location_neg1 = []
            location_neg2 = []
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            
            for i in range(len(examples)):
                ids_i = examples[i]["input_ids"]
                labels_i = examples[i]["input_ner"]
                #location_i = examples[i]["location"]
                for j in range(len(examples)):
                    if i >= j: continue   
                    ids_j = examples[j]["input_ids"]
                    labels_j = examples[j]["input_ner"]
                    #location_j = examples[j]["location"]
                    for idx_i, lbl_i in enumerate(labels_i):
                        if lbl_i != 1: continue
                        for idx_j, lbl_j in enumerate(labels_j):
                            if lbl_j == 1 :
                                input_ids_pos1.append(ids_i)
                                input_ids_pos2.append(ids_j)
                                location_pos1.append(idx_i)
                                location_pos2.append(idx_j)
                            elif lbl_j == 0:
                                if random.random() < 0.03:
                                    input_ids_neg1.append(ids_i)
                                    input_ids_neg2.append(ids_j)
                                    location_neg1.append(idx_i)
                                    location_neg2.append(idx_j)
            input_id_neg1 = random.sample(input_ids_neg1, len(input_ids_pos1)+2)
            selected_indices = [input_ids_neg1.index(x) for x in input_id_neg1]
            input_id_neg2 = [input_ids_neg2[i] for i in selected_indices]
            location_neg1 = [location_neg1[i] for i in selected_indices]
            location_neg2 = [location_neg2[i] for i in selected_indices]
            pair_labels = [1] * len(input_ids_pos1) + [0] * len(input_id_neg1)
            batch["input_ids1"] = torch.tensor((input_ids_pos1 + input_id_neg1))
            batch["input_ids2"] = torch.tensor((input_ids_pos2 + input_id_neg2))
            batch["location_ner1"] = torch.tensor((location_pos1 + location_neg1), dtype=torch.long)  
            batch["location_ner2"] = torch.tensor((location_pos2 + location_neg2), dtype=torch.long)  
            batch["location_pair"] = torch.tensor(pair_labels, dtype=torch.long)  
            
            d1, d2 = batch["input_ids"].shape[:2]
            CLNSIG_lable = torch.full((d1, d2), -100, dtype=torch.long)
            for x,exa in enumerate(examples):
                CLNSIG_lable[x,exa['location']] = exa['CLNSIG_id'] 
                
            batch["labels_ner"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)         
            batch["labels_clnsig"] = CLNSIG_lable
 
            return batch

class DataCollatorMLMCombine3:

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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            batch = {} 
            
            input_ids_pos1 = []
            input_ids_pos2 = []
            location_pos1 = []
            location_pos2 = []
            input_ids_neg1 = []
            input_ids_neg2 = []
            location_neg1 = []
            location_neg2 = []
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            
            for i in range(len(examples)):
                #ids_i = examples[i]["input_ids"]
                labels_i = examples[i]["input_ner"]
                #location_i = examples[i]["location"]
                for j in range(len(examples)):
                    if i >= j: continue   
                    #ids_j = examples[j]["input_ids"]
                    labels_j = examples[j]["input_ner"]
                    #location_j = examples[j]["location"]
                    for idx_i, lbl_i in enumerate(labels_i):
                        if lbl_i != 1: continue
                        for idx_j, lbl_j in enumerate(labels_j):
                            if lbl_j == 1 :
                                input_ids_pos1.append(i)
                                input_ids_pos2.append(j)
                                location_pos1.append(idx_i)
                                location_pos2.append(idx_j)
                            elif lbl_j == 0:
                                if random.random() < 0.04:
                                    input_ids_neg1.append(i)
                                    input_ids_neg2.append(j)
                                    location_neg1.append(idx_i)
                                    location_neg2.append(idx_j)
            input_id_neg1 = random.sample(input_ids_neg1, len(input_ids_pos1)*2)
            selected_indices = [input_ids_neg1.index(x) for x in input_id_neg1]
            input_id_neg2 = [input_ids_neg2[i] for i in selected_indices]
            location_neg1 = [location_neg1[i] for i in selected_indices]
            location_neg2 = [location_neg2[i] for i in selected_indices]
            pair_labels = [1] * len(input_ids_pos1) + [0] * len(input_id_neg1)
            batch["input_ids1"] = torch.tensor((input_ids_pos1 + input_id_neg1))
            batch["input_ids2"] = torch.tensor((input_ids_pos2 + input_id_neg2))
            batch["location_ner1"] = torch.tensor((location_pos1 + location_neg1), dtype=torch.long)  
            batch["location_ner2"] = torch.tensor((location_pos2 + location_neg2), dtype=torch.long)  
            batch["location_pair"] = torch.tensor(pair_labels, dtype=torch.long)  
            
            d1, d2 = batch["input_ids"].shape[:2]
            CLNSIG_lable = torch.full((d1, d2), -100, dtype=torch.long)
            for x,exa in enumerate(examples):
                CLNSIG_lable[x,exa['location']] = exa['CLNSIG_class'] 
                
            batch["labels_ner"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)         
            batch["labels_clnsig"] = CLNSIG_lable
 
            return batch

####################################################################
# # NER
####################################################################
        
class DataCollatorForMaskedLMNerCon:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {} 
            
            input_ids_pos1 = []
            input_ids_pos2 = []
            location_pos1 = []
            location_pos2 = []
            input_ids_neg1 = []
            input_ids_neg2 = []
            location_neg1 = []
            location_neg2 = []
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            
            batch["labels"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                )
            batch["refseq_id"] = batch["input_ids"].clone()
            for x,exa in enumerate(examples):
                batch["refseq_id"][x,exa["location"]]=self.tokenizer(exa["ref"])['input_ids'][0]
                
            for i in range(len(examples)):
                ids_i = examples[i]["input_ids"]
                labels_i = examples[i]["input_ner"]
                #location_i = examples[i]["location"]
                for j in range(len(examples)):
                    if i >= j: continue   
                    ids_j = examples[j]["input_ids"]
                    labels_j = examples[j]["input_ner"]
                    #location_j = examples[j]["location"]
                    for idx_i, lbl_i in enumerate(labels_i):
                        if lbl_i != 1: continue
                        for idx_j, lbl_j in enumerate(labels_j):
                            if lbl_j == 1 :
                                input_ids_pos1.append(ids_i)
                                input_ids_pos2.append(ids_j)
                                location_pos1.append(idx_i)
                                location_pos2.append(idx_j)
                            elif lbl_j == 0:
                                if random.random() < 0.03:
                                    input_ids_neg1.append(ids_i)
                                    input_ids_neg2.append(ids_j)
                                    location_neg1.append(idx_i)
                                    location_neg2.append(idx_j)
            input_id_neg1 = random.sample(input_ids_neg1, len(input_ids_pos1))
            selected_indices = [input_ids_neg1.index(x) for x in input_id_neg1]
            input_id_neg2 = [input_ids_neg2[i] for i in selected_indices]
            location_neg1 = [location_neg1[i] for i in selected_indices]
            location_neg2 = [location_neg2[i] for i in selected_indices]
            pair_labels = [1] * len(input_ids_pos1) + [0] * len(input_id_neg1)
            batch["input_ids1"] = torch.tensor(input_ids_pos1 + input_id_neg1)
            batch["input_ids2"] = torch.tensor(input_ids_pos2 + input_id_neg2)
            batch["labels_ner1"] = location_pos1 + location_neg1
            batch["labels_ner2"] = location_pos2 + location_neg2
            batch["labels_pair"] = torch.tensor(pair_labels)
            return batch

class DataCollatorForMaskedLMNer:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {} 
            
            
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            batch["input_ids"] = self.torch_mask_tokens(
                    batch["input_ids"], special_tokens_mask=special_tokens_mask
                )
            batch["refseq_id"] = batch["input_ids"].clone()
            for index,example in enumerate(examples):       
                batch["input_ids"][index,example["location"]]=self.tokenizer.mask_token_id
                batch["refseq_id"][index,example["location"]]=self.tokenizer(example["ref"])['input_ids'][0]  

            batch["labels"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)
            #batch["chrom"] = [example["chr"] for example in examples]
            #batch["pos"] = [example["pos"] for example in examples] 
            batch["location"] = [example["location"] for example in examples] 
            batch["MC"] = [example["MC"] for example in examples]
            return batch

        
class DataCollatorForMaskedLMNerInfer:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {} 
            
        
            input_ids = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            special_tokens_mask = batch.pop("special_tokens_mask", None)
            input_ids = self.torch_mask_tokens(
                    input_ids, special_tokens_mask=special_tokens_mask
                )
            ref_ids = input_ids.clone()
            batch["input_ids"] = torch.zeros((len(examples),2048), dtype=torch.long)
            for index,example in enumerate(examples):
                #print(ref_ids[index,example["location"]])
                #print(self.tokenizer(example["ref"])['input_ids'])
                ref_ids[index,example["location"]]=self.tokenizer(example["ref"])['input_ids'][0]
                #print(index)
                #print(input_ids[index].shape)  # 应该是 [seq_len1] 或 [batch_size, seq_len1]
                #print(ref_ids[index].shape)             # 应该是 [seq_len2] 或 [batch_size, seq_len2]
                #print(torch.cat((input_ids[index], ref_ids[index]), dim=0).shape)
                batch["input_ids"][index] = torch.cat((input_ids[index], ref_ids[index]), dim=0)
            #batch["input_ids"] = sdf.type(torch.long)
            #batch["input_ids"].type_(torch.long)
            #print(batch["input_ids"].dtype)
            batch["labels"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)
            #print(batch["input_ids"].shape)
            #print(batch)  
            return batch


####################################################################
# #  GTEx
####################################################################
        
class DataCollatorMaskedGTEx:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {}

            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)

            batch["refseq_id"] = batch["input_ids"].clone()
            for x,exa in enumerate(examples):
                batch["refseq_id"][x,exa["location"]]=self.tokenizer(exa["ref"])['input_ids'][0]  

            batch["labels"] = torch.tensor([example["input_eqtl"] for example in examples], dtype=torch.long)          
            batch["chr"] = [example["chr"] for example in examples]
            batch["pos"] = [example["pos"] for example in examples]           
            batch["ref"] = [example["ref"] for example in examples]
            batch["alt"] = [example["alt"] for example in examples]
            return batch

####################################################################
# #  Effect Size
####################################################################
class DataCollatorMaskedLMES:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {}
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)

            batch["refseq_ids"] = batch["input_ids"].clone()
            for x,exa in enumerate(examples):
                batch["refseq_ids"][x,exa["location"]]=self.tokenizer(exa["ref"])['input_ids'][0] 

            batch["labels"] =  torch.tensor([example["input_slope"] for example in examples] , dtype=torch.float32)    

            return batch
        
class DataCollatorForCRF:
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
            return inputs

        def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
            """
            Collate the list of samples into a batch.

            """
            # Handle example is None
            examples = [example for example in examples if example is not None]

            if not isinstance(examples[0], Mapping):
                examples = [vars(example) for example in examples]

            first = examples[0] 
            batch = {}            
            
            batch["input_ids"] = torch.tensor([example["input_ids"] for example in examples], dtype=torch.long)
            d1, d2 = batch["input_ids"].shape[:2]
            CLNSIG_lable = torch.full((d1, d2), -100, dtype=torch.long)
            for x,exa in enumerate(examples):
                CLNSIG_lable[x,exa['location']] = exa['CLNSIG_class']              
            batch["labels_ner"] = torch.tensor([example["input_ner"] for example in examples], dtype=torch.long)         
            batch["labels_clnsig"] = CLNSIG_lable
            batch["chrom"] = [example["chr"] for example in examples]
            #batch["pos"] = [example["pos"] for example in examples] 
            batch["location"] = [example["location"] for example in examples] 
            batch["MC"] = [example["MC"] for example in examples]
            return batch