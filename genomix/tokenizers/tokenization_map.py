#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		tokenization_map.py
@Time    :   	2024/04/08 17:15:07
@Author  :   	Yong Bai 
@Contact :   	baiyong at genomics.cn
@License :   	(C)Copyright 2023-2024, Yong Bai

                Licensed under the Apache License, Version 2.0 (the "License");
                you may not use this file except in compliance with the License.
                You may obtain a copy of the License at

                    http://www.apache.org/licenses/LICENSE-2.0

                Unless required by applicable law or agreed to in writing, software
                distributed under the License is distributed on an "AS IS" BASIS,
                WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
                See the License for the specific language governing permissions and
                limitations under the License.

@Desc    :   	None

"""
from itertools import chain

from typing import List, Optional, Union
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers import PreTrainedTokenizerFast
from datasets import IterableDataset, Dataset, IterableDatasetDict, DatasetDict
from transformers.utils import logging

from ..utils.sequence import chunk_sequence, pad_int_sequence

logger = logging.get_logger(__name__)

class BioSeqTokenizerMapMinxi:
    pass
        
class BioSeqTokenizerMap(BioSeqTokenizerMapMinxi):
    """Using the tokenizer to tokenize the dataset with `map` function

        Parameters
        ----------
        tokenizer : Union[PreTrainedTokenizer, PreTrainedTokenizerFast]
            tokenizer
    """
    def __init__(
        self,
        tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
        max_length: int = 512,
        stride: int = 10,
        min_len_frac: float = 0.8,
        streaming: bool=True,
        num_proc: int = 4,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        self.streaming = streaming
        self.min_len_frac = min_len_frac
        self.need_chunking = streaming or (not tokenizer.is_fast)
        self.num_proc = num_proc
    
    def do_map(
        self,
        input_dataset: Union[IterableDatasetDict, DatasetDict, IterableDataset, Dataset],
        dataset_col_tokenize: Optional[str] = None,
        padding: Union[bool, str] = "max_length",
        truncation: Union[bool, str] = True,
        return_overflowing_tokens: bool=True, 
        load_from_cache_file: bool=True,
    ):
        if isinstance(input_dataset, (DatasetDict, IterableDatasetDict)):
            dataset_col_remove = input_dataset[list(input_dataset.keys())[0]].column_names
        else:
            dataset_col_remove = input_dataset.column_names
        dataset_col_tokenize = dataset_col_tokenize if dataset_col_tokenize is not None else dataset_col_remove[0]
        
        def tokenize_fn(untokenized_dataset):
            token_encodes = self.tokenizer(
                untokenized_dataset[dataset_col_tokenize],
                max_length=self.max_length,
                padding=False if self.need_chunking else padding,
                truncation=False if self.need_chunking else truncation,
                # return_overflowing_tokens has different behavior between slow tokenizer and fast tokenizer
                # see: https://github.com/huggingface/transformers/issues/23001
                return_overflowing_tokens=False if self.need_chunking else return_overflowing_tokens,
                stride= 0 if self.need_chunking else self.stride,
                # NOTE: we not add special tokens in steaming mode, as we will add them in the chunking step.
                add_special_tokens= False if self.need_chunking else True, # True: default value in the __call__ function
                # return_special_tokens_mask=False if self.streaming else True, # for performance improvement
            )
            # return token_encodes
            return {
                "input_ids": token_encodes["input_ids"],
                # "token_type_ids": token_type_batch,
                "attention_mask": token_encodes["attention_mask"],
            }
        
        _min_frac = 0 if self.need_chunking else self.min_len_frac
        min_tokenized_seq_len = int(self.max_length * _min_frac)

        def filter_fn(tokenized_dataset):
            return_vals = []
            for attention_mask in tokenized_dataset["attention_mask"]:
                return_vals.append(
                    sum(attention_mask) >= min_tokenized_seq_len
                )
            return return_vals

        if not self.streaming:
            # do map and filter
            _tokenized_ds = input_dataset.map(
                tokenize_fn,
                batched=True, 
                remove_columns=dataset_col_remove,
                load_from_cache_file=load_from_cache_file, 
                num_proc=self.num_proc,
                desc="Running tokenizer on raw dataset (map), no streaming",
            ).filter(
                filter_fn,
                batched=True,
                load_from_cache_file=load_from_cache_file,
                num_proc=self.num_proc,
                desc="Running filter on raw dataset (filter), no streaming",
            )
        else:
            assert isinstance(input_dataset, (IterableDatasetDict, IterableDataset)), "Only support IterableDatasetDict or IterableDataset in streaming mode."
            _tokenized_ds = input_dataset.map(
                tokenize_fn, 
                batched=True, 
                remove_columns=dataset_col_remove,
            ).filter(
                filter_fn,
                batched=True
            )
        info_msg = "seq tokenized but not chunked yet" if self.need_chunking else "seq already tokenized and chunked, ready for training model"
        logger.info(info_msg)
        if not self.streaming:
            _tokenized_ds.cleanup_cache_files()
        return _tokenized_ds

        # if streaming mode, both add_bos_token and add_eos_token should be False at begin.
        # print(f"tokenizer.add_bos_token: {self.tokenizer.add_bos_token}")
        # print(f"tokenizer.add_eos_token: {self.tokenizer.add_eos_token}")

    def get_chunked_tokenized_dataset(
        self,
        ds, # tokenized but not yet chunked dataset as input
    ):
        """Defaultly, tokenized seq are not chunked by return_overflowing_tokens
        when using stream mode. Therefore, we group the tokenized dataset and 
        then chunk it with padding.
        """
        # 
        logger.info(f"whether add BOS token: {self.tokenizer.add_bos_token}")
        logger.info(f"whether add EOS token: {self.tokenizer.add_eos_token}")
        
        bos_token_id = [self.tokenizer.bos_token_id] if self.tokenizer.add_bos_token else []
        eos_token_id = [self.tokenizer.eos_token_id] if self.tokenizer.add_eos_token else []

        bos_attn_mask = [1] if self.tokenizer.add_bos_token else []
        eos_attn_mask = [1] if self.tokenizer.add_eos_token else [] 

        _chunk_length = self.max_length - len(bos_token_id + eos_token_id) 

        # tokenized_dataset is IterableDataset
        def _iterable_dataset_group_and_chunk_fn(tokenized_dataset):    
            # print(f"tokenized_dataset.keys() in the group_and_chunk_fn: {list(tokenized_dataset.keys())}")
            # >>>['input_ids', 'attention_mask']
            # - This indicates that the tokenized_dataset is Dataset or IterableDataset 
            # from key of 'train', or 'test' in the  DatasetDict or IterableDatasetDict (here: self.clm_tokenized_ds).
            # - The key of 'train', or 'test' has been specified when 
            # calling `self.clm_tokenized_ds.map()`.
            # - Once specified, we can deal with the Dataset or IterableDataset (here: tokenized_dataset) with features that 
            # determined by `model_input_names` specified in the `tokenizer` class (either slow and fast).

            # print(f"The number of samples in tokenized_dataset['input_ids']: {len(tokenized_dataset['input_ids'])}")
            # print(f"The number of samples in tokenized_dataset['attention_mask']: {len(tokenized_dataset['attention_mask'])}")
            # >>> 500 (debug mode)
            # - These output the number of samples in the Dataset or IterableDataset (here: tokenized_dataset).
            # - The above two outputs of the number of samples in `input_ids` and the number of `attention_mask`
            # should be the same, otherwise Error will be raised.
            # - In the `streaming` mode, the length of each sample may not be the same.

            # - This is just for debug that was used to return the samples in the 
            # tokenized_dataset["input_ids"] and tokenized_dataset["attention_mask"].
            # - The output `input_ids` or `attention_mask` will have the 2d list data structure. Each sample
            # will have different length. ie, [[sample_1 with len_1], [sample_2 with len_2],..., [sample_n with len_n]]
            # return {"input_ids":tokenized_dataset["input_ids"],
            #         "attention_mask":tokenized_dataset["attention_mask"]}

            # - Originally, each sample in tokenized_dataset[k] (where `k` would be `input_ids` or `attention_mask`)
            # will be a list with different length.
            # >>>
            # - For example: the first sample in tokenized_dataset["input_ids"][0][0:6] is 
            # [0, 6, 4319, 4319, 254, 7994], and tokenized_dataset["attention_mask"][0][0:6] is
            # [1, 1, 1, 1, 1, 1].
            for k in tokenized_dataset.keys():
                if k not in ['input_ids', 'attention_mask']:
                    raise KeyError("Only support model_input_names = ['input_ids', 'attention_mask']")
            concat_token_ids = {k: list(chain(*tokenized_dataset[k])) for k in tokenized_dataset.keys()}

            # - But, after calling above, the output (ie, `concat_token_ids`) becomes: 
            # (especially when tokenized_dataset is IterableDataset)
            # >>>
            # {'input_ids': 0, 'attention_mask': 1}
            # {'input_ids': 6, 'attention_mask': 1}
            # {'input_ids': 4319, 'attention_mask': 1}
            # {'input_ids': 4319, 'attention_mask': 1}
            # {'input_ids': 254, 'attention_mask': 1}
            # {'input_ids': 7994, 'attention_mask': 1}
            #
            # - However, when call the following, the outputs are:
            # >>>
            # input_ids: [0, 6, 4319, 4319, 254, 7994, 7994, 1226, 5148, 6301, 7994, 7994, ...],
            # attention_mask: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...]
            # and its length is sum of all sample lengths in `input_ids` (concat result): 1501487.
            #
            # for k, v in concat_token_ids.items():
            #     print(f"{k}:{v}")
            # 
            
            # total sequence length after concatenation.
            # concat_token_ids_length = len(concat_token_ids[list(tokenized_dataset.keys())[0]])
            # print(f"concat_token_ids_length: {concat_token_ids_length}")
            # >>> e.g., 1501487 (all sample account)
            #
            result_chunks = {}
            for k, v in concat_token_ids.items():
                chunked_ids = []
                chunked_seq = chunk_sequence(v, chunk_size=_chunk_length, overlap_step=self.stride, n_proc=0)
                for i_seq in chunked_seq:
                    start_id = bos_token_id if k == 'input_ids' else bos_attn_mask
                    end_id = eos_token_id if k == 'input_ids' else eos_attn_mask

                    i_re = pad_int_sequence(
                        i_seq, start_id, end_id, self.max_length, self.min_len_frac, 
                        self.tokenizer.pad_token_id, self.tokenizer.padding_side
                    )
                    if i_re is not None:
                        chunked_ids.append(i_re)
                    # i_tokens = start_id + i_seq + end_id
                    # _remain_length = len(i_seq) - _min_chunk_length

                    # if _remain_length < 0:
                    #     continue
                    # elif _remain_length == 0:
                    #     i_re_seq = i_tokens
                    # else:
                    #     padding_length = self.max_length - len(i_tokens)
                    #     padding_id = [self.tokenizer.pad_token_id] if k == 'input_ids' else [0]

                    #     # padding if needed
                    #     if self.tokenizer.padding_side == 'right':
                    #         i_re_seq = i_tokens + padding_id * padding_length
                    #     else:
                    #         i_re_seq = padding_id * padding_length + i_tokens
                    # chunked_ids.append(i_re_seq)
                
                result_chunks[k] = chunked_ids
            return result_chunks

        # tokenized_dataset is Dataset
        def _dataset_group_and_chunk_fn(tokenized_dataset):    
            chunked_input_ids = []
            chunked_attn_mask = []
            for in_seq in tokenized_dataset['input_ids']:
                chunked_seq = chunk_sequence(in_seq, chunk_size=_chunk_length, overlap_step=self.stride, n_proc=0)
                for i_seq in chunked_seq:
                    i_re_seq = pad_int_sequence(
                        i_seq, bos_token_id, eos_token_id, self.max_length, self.min_len_frac, 
                        self.tokenizer.pad_token_id, self.tokenizer.padding_side
                    )
                    chunk_attn_mask = pad_int_sequence(
                        [1] * len(i_seq), bos_attn_mask, eos_attn_mask, self.max_length, self.min_len_frac, 
                        0, self.tokenizer.padding_side
                    )
                    if i_re_seq is not None:
                        chunked_input_ids.append(i_re_seq)
                        chunked_attn_mask.append(chunk_attn_mask)

                    # i_tokens = bos_token_id + [int(x) for x in i_seq] + eos_token_id
                    # _remain_length = len(i_seq) - _min_chunk_length

                    # if _remain_length < 0:
                    #     continue
                    # elif _remain_length == 0:
                    #     i_re_seq = i_tokens
                    #     chunk_attn_mask = [1] * len(i_tokens)
                    # else:
                    #     # padding if needed
                    #     if self.tokenizer.padding_side == 'right':
                    #         i_re_seq = i_tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(i_tokens))
                    #         chunk_attn_mask = [1] * len(i_tokens) + [0] * (self.max_length - len(i_tokens))
                    #     else:
                    #         i_re_seq = [self.tokenizer.pad_token_id] * (self.max_length - len(i_tokens)) + i_tokens
                    #         chunk_attn_mask = [0] * (self.max_length - len(i_tokens)) + [1] * len(i_tokens)                    
                    # chunked_input_ids.append(i_re_seq)
                    # chunked_attn_mask.append(chunk_attn_mask)
            return {'input_ids': chunked_input_ids, 'attention_mask': chunked_attn_mask}
        
        # print(f"self.clm_tokenized_ds.keys(): {list(self.clm_tokenized_ds.keys())}")
        # >>>['train', 'test']
        # self.clm_tokenized_ds is IterableDatasetDict as it was generated by `do_map` function with `streaming` mode.
        _tokenized_ds = ds.map(
            _iterable_dataset_group_and_chunk_fn if self.streaming else _dataset_group_and_chunk_fn,
            batched=True, 
        )
        if not self.streaming:
            _tokenized_ds.cleanup_cache_files()

        # To solve the `Unknown` features in the IterableDataset issue:
        # https://github.com/huggingface/datasets/issues/3888#issuecomment-1330495533
        if isinstance(ds, IterableDatasetDict):
            for k in _tokenized_ds.keys():
                _tokenized_ds[k] = _tokenized_ds[k]._resolve_features() 
        elif isinstance(ds, IterableDataset):
            _tokenized_ds = _tokenized_ds._resolve_features()
                                    
        return _tokenized_ds

        

        

        

