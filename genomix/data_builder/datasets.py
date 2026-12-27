#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		dataset_builder.py
@Time    :   	2024/12/12 08:44:15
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

@Desc    :   	 build pytorch dataset for training/evaluating model

"""

import os
from typing import Any, Dict, List, Mapping, NewType, Optional, Sequence, Union
import logging
import itertools

import torch
import torch.distributed
import torch.nn.functional as F
import torch.utils.data

import datasets
from datasets import load_dataset, Features, concatenate_datasets

logger = logging.getLogger(__name__)

InputDataClass = NewType("InputDataClass", Any)

class GenoMixDataIterableDatasetV1(torch.utils.data.IterableDataset):
    """
    IterableDataset for handling large-scale data by read txt file line by line.

    NOTE: We only handle one input text file, if you have multiple files, you need to merge them into one file.

    """
    def __init__(
        self,
        input_ids_fname: str, 
        input_mask_fname: Optional[str]=None,
        total_examples: Optional[int]=None,
    ):
        """IterableDataset by reading txt file

        Parameters
        ----------
        input_txt_fname : str
            input txt file name containing tokenized samples, with ',' separated
        """
        super().__init__()
        self.input_ids_fname = input_ids_fname
        self.input_mask_fname = input_mask_fname
        self.total_examples = total_examples

        if total_examples is None:
            logger.warning("The total number of examples is not provided (forced to 1000), please make sure the input file name contains the total number of examples.")
            # TODO: we need to implement the distributed sampler later
            # and we need to know the number of samples in our dataset!
            self.total_examples = 1000
    
    def _process(self, input_ids: str, input_mask: str=None) -> Dict[str, str]:
        if input_mask is not None:
            return dict(
                input_ids = input_ids.strip(),
                attention_mask = input_mask.strip()
            )
        else:
            return dict(
                input_ids = input_ids.strip()
            )
    
    # NOTE: The output order is not guaranteed to match the input order, depending on the order of the workers.
    # https://discuss.pytorch.org/t/iterable-pytorch-dataset-with-multiple-workers/135475/2
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        worker_total_num = worker_info.num_workers if worker_info is not None else 1

        # TODO: There could be protential issue as the file handler is not closed
        if self.input_mask_fname is not None:
            ids_itr = open(self.input_ids_fname, 'r')
            mask_itr = open(self.input_mask_fname, 'r')
            # Map each element using the self._process
            mapped_itr = map(self._process, ids_itr, mask_itr)
        else:
            ids_itr = open(self.input_ids_fname, 'r')
            # Map each element using the self._process
            mask_itr = None
            mapped_itr = map(self._process, ids_itr)
        
        mapped_itr_out = itertools.islice(mapped_itr, worker_id, None, worker_total_num)
        
        # TODO: We will implement the distributed sampler later
        # if not self.distributed_sampler:
        #     # Add multiworker functionality
        #     mapped_itr = itertools.islice(mapped_itr, worker_id, None, worker_total_num)
        # else:
        #     world_size = torch.distributed.get_world_size() # the number of GPU
        #     process_rank = torch.distributed.get_rank()     # the rank of current GPUs
        #     mapped_itr = torch.utils.data.DistributedSampler(
        #         self, 
        #         num_replicas=(worker_total_num * world_size), 
        #         rank=(process_rank * worker_total_num + worker_id), 
        #         shuffle=False
        #     )
        return mapped_itr_out
    
    def __len__(self):
        # Caveat: When using DistributedSampler, we need to know the number of samples in our dataset!
        # Hence, we need to implement `__len__`.
        # https://github.com/Lightning-AI/pytorch-lightning/issues/15734
        return self.total_examples

class GenoMixDataIterableDatasetV2(torch.utils.data.IterableDataset):
    """
    GenoMixDataIterableDatasetV2 using load_dataset() from text file with streaming=True.

    NOTE: 
    if a single text file loaded (ie., dataset.num_shards=1), 
    there would have the following warning when DataLoader is created with num_workers > 1:
        datasets.iterable_dataset - Too many dataloader workers: 4 (max is dataset.num_shards=1). Stopping 3 dataloader workers.

    """
    def __init__(
        self,
        input_ids_fname: Union[Union[str, List[str]], Dict[str, str]],
        input_mask_fname: Optional[Union[Union[str, List[str]], Dict[str, str]]]=None,
    ):
        super().__init__()
        self.input_ids_ds = load_dataset(
            'text',  
            trust_remote_code=True, 
            data_files = input_ids_fname,
            cache_dir = None,
            streaming=True,
            features=Features({'input_ids': datasets.Value("string")})
        )
        # we only allow one key in the datasetdict, eg, 'train' or 'test'
        self.dt_dict_key = list(self.input_ids_ds.keys())[0]
        if input_mask_fname is not None:
            self.input_mask_ds = load_dataset(
                'text',  
                trust_remote_code=True, 
                data_files = input_mask_fname,
                cache_dir = None,
                streaming=True,
                features=Features({'attention_mask': datasets.Value("string")})
            )
        else: 
            self.input_mask_ds = None

    def __iter__(self):
        if self.input_mask_ds is not None:
            for input_ids, attention_mask in zip(
                self.input_ids_ds[self.dt_dict_key], self.input_mask_ds[self.dt_dict_key]
                ):
                yield {
                    'input_ids': input_ids["input_ids"],
                    'attention_mask': attention_mask["attention_mask"]
                }
        else:
            for input_ids in self.input_ids_ds[self.dt_dict_key]:
                yield {
                    'input_ids': input_ids['input_ids']}


class GenoMixDataDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        input_ids_fname: Union[Union[str, List[str]], Dict[str, str]],
        input_mask_fname: Optional[Union[Union[str, List[str]], Dict[str, str]]]=None,
        num_proc: int = 24,
    ):
        super().__init__()

        self.input_ids_ds = load_dataset(
            'text',  
            trust_remote_code=True, 
            data_files = input_ids_fname,
            cache_dir = None,
            num_proc=num_proc,
            features=Features({'input_ids': datasets.Value("string")})
        )
        # we only allow one key in the datasetdict, eg, 'train' or 'test'
        self.dt_dict_key = list(self.input_ids_ds.keys())[0]
        if input_mask_fname is not None:
            self.input_mask_ds = load_dataset(
                'text',  
                trust_remote_code=True, 
                data_files = input_mask_fname,
                cache_dir = None,
                num_proc=num_proc,
                features=Features({'attention_mask': datasets.Value("string")})
            )
        else: 
            self.input_mask_ds = None

    def __getitem__(self, idx):
        if self.input_mask_ds is not None:
            return {
                'input_ids': self.input_ids_ds[self.dt_dict_key]['input_ids'][idx],
                'attention_mask': self.input_mask_ds[self.dt_dict_key]['attention_mask'][idx]
            }
        else:
            return {
                'input_ids': self.input_ids_ds[self.dt_dict_key]['input_ids'][idx]
            }    
    
    def __len__(self):
        return len(self.input_ids_ds)

def ceate_hg_dataset(
    input_ids_fname: Union[Union[str, List[str]], Dict[str, str]],
    input_mask_fname: Optional[Union[Union[str, List[str]], Dict[str, str]]]=None,
    num_proc: int = 24,
):
    input_ids_ds = load_dataset(
        'text',  
        trust_remote_code=True, 
        data_files = input_ids_fname,
        cache_dir = None,
        num_proc=num_proc,
        features=Features({'input_ids': datasets.Value("string")})
    )
    if input_mask_fname is not None:
        input_mask_ds = load_dataset(
            'text',  
            trust_remote_code=True, 
            data_files = input_mask_fname,
            cache_dir = None,
            num_proc=num_proc,
            features=Features({'attention_mask': datasets.Value("string")})
        )
        merged_ds = concatenate_datasets(
            [
                input_ids_ds[list(input_ids_ds.keys())[0]], 
                input_mask_ds[list(input_mask_ds.keys())[0]],
            ],
            axis=1)
        return merged_ds
    return input_ids_ds[list(input_ids_ds.keys())[0]]  


# read large file line by line using single node
class GenoMixTextFileDataset(torch.utils.data.IterableDataset):  
    """Set `pin_memory=True,  persistent_workers=True` to maintain worker pools
    """
    def __init__(
            self, 
            input_ids_fname, 
            input_mask_fname=None, 
            total_examples=None, 
            buffer_size=100*1024*1024):  
        self.input_ids_fname = input_ids_fname
        self.input_mask_fname = input_mask_fname  
        self.buffer_size = buffer_size  # 10MB buffer  
        self.input_ids_fsize = os.path.getsize(input_ids_fname) 
        self.input_mask_fsize = os.path.getsize(input_mask_fname) if input_mask_fname is not None else None

        if input_mask_fname is not None:
            # in our case, input_ids: 0~4 and input_mask = 1, so they should have the same size.
            assert self.input_ids_fsize == self.input_mask_fsize, "The size of input_ids file and input_mask file should be the same."
        
        self.total_examples = total_examples

        if total_examples is None:
            logger.warning("The total number of examples is not provided (forced to 1000), please make sure the input file name contains the total number of examples.")
            # TODO: we need to implement the distributed sampler later
            # and we need to know the number of samples in our dataset!
            self.total_examples = 1000

    def __iter__(self):  
        worker_info = torch.utils.data.get_worker_info() 
        # print(f"worker_info: {worker_info}")
        if worker_info is None:  # Single-process loading  
            yield from self._read_chunk(0, self.input_ids_fsize)  
        else:  # Multi-worker loading  
            # Split file into approximately equal chunks  
            per_worker = self.input_ids_fsize // worker_info.num_workers  
            worker_id = worker_info.id  
            start = worker_id * per_worker  
            end = start + per_worker if worker_id != worker_info.num_workers - 1 else self.input_ids_fsize  
            
            # Adjust start/end to align with line breaks  
            start = self._find_line_start(start)  
            end = self._find_line_end(end)  
            
            yield from self._read_chunk(start, end) 

    def __len__(self):
        return self.total_examples 

    def _find_line_start(self, position):  
        """Adjust position to beginning of next line"""  
        with open(self.input_ids_fname, 'r', encoding='utf-8') as f:  
            if position > 0:  
                f.seek(position - 1)  
                if f.read(1) != '\n':  
                    # Find next newline character  
                    while True:  
                        pos = f.tell()  
                        if pos >= self.input_ids_fsize:  
                            return self.input_ids_fsize  
                        chunk = f.read(self.buffer_size)  
                        if not chunk:  
                            return self.input_ids_fsize  
                        idx = chunk.find('\n')  
                        if idx >= 0:  
                            return pos + idx + 1  
            return position  

    def _find_line_end(self, position):  
        """Adjust position to end of previous line"""  
        with open(self.input_ids_fname, 'r', encoding='utf-8') as f:  
            f.seek(position)  
            while True:  
                pos = f.tell()  
                chunk = f.read(self.buffer_size)  
                if not chunk:  
                    return self.input_ids_fsize  
                idx = chunk.find('\n')  
                if idx >= 0:  
                    return pos + idx + 1  

    def _read_chunk(self, start, end): 
        if self.input_mask_fname is None:
            with open(self.input_ids_fname, 'r', encoding='utf-8') as f:  
                f.seek(start)  
                while f.tell() < end:  
                    line = f.readline()  
                    if not line:  
                        break 
                    yield dict(input_ids = line.strip())
        else:
            with (open(self.input_ids_fname, 'r', encoding='utf-8') as f_input_ids, 
                  open(self.input_mask_fname, 'r', encoding='utf-8') as f_input_mask):  
                f_input_ids.seek(start)
                f_input_mask.seek(start)
                while f_input_ids.tell() < end and f_input_mask.tell() < end:  
                    line_input_ids = f_input_ids.readline() 
                    line_input_mask = f_input_mask.readline() 
                    if not line_input_ids or not line_input_mask:  
                        break 
                    yield dict(
                        input_ids = line_input_ids.strip(),
                        attention_mask = line_input_mask.strip()
                    )


# 
# if __name__ == "__main__":  
#     dataset = TextFileDataset("huge_file.txt")  
    
#     # Important: Use generator for reproducibility with multiple workers  
#     generator = torch.Generator()  
#     generator.manual_seed(42)  
    
#     dataloader = torch.utils.data.DataLoader(  
#         dataset,  
#         batch_size=1024,  
#         num_workers=4,  # Number of parallel workers  
#         pin_memory=True,  
#         worker_init_fn=lambda worker_id: torch.manual_seed(42 + worker_id)  
#     )  
    
#     # Training loop example  
#     for batch in dataloader:  
#         # Process batch of text lines  
#         pass 


# class GenoMixDistributedTextDataset(torch.utils.data.IterableDataset):  
#     """Distributed version of TextFileDataset"""
#     def __init__(self, file_path, buffer_size=100*1024*1024, shuffle=False):  
#         self.file_path = file_path  
#         self.buffer_size = buffer_size  
#         self.file_size = os.path.getsize(file_path)  
#         self.shuffle = shuffle  
        
#         # Distributed training parameters  
#         self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0  
#         self.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1 
#         # print(f"rank: {self.rank}, world_size: {self.world_size}")
#         # >>> rank: GPU id in a specific cluster, world_size: the number of GPUs in the cluster
#         # >>> for example: if cluster has 2 nodes, each node has 4 GPUs, then world_size=8, rank=0~7

#     def __iter__(self):  
#         # Split file across nodes first  
#         per_node = self.file_size // self.world_size  
#         node_start = self.rank * per_node  
#         node_end = node_start + per_node if self.rank != self.world_size - 1 else self.file_size  
        
#         # Adjust to line boundaries for node shard  
#         node_start = self._find_line_start(node_start)  
#         node_end = self._find_line_end(node_end)  

#         # Split node shard across workers  
#         worker_info = torch.utils.data.get_worker_info()  
#         if worker_info is None:  # Single worker  
#             yield from self._read_chunk(node_start, node_end)  
#         else:  # Multiple workers  
#             per_worker = (node_end - node_start) // worker_info.num_workers  
#             worker_id = worker_info.id  
#             start = node_start + worker_id * per_worker  
#             end = start + per_worker if worker_id != worker_info.num_workers - 1 else node_end  
            
#             # Adjust worker boundaries  
#             start = self._find_line_start(start)  
#             end = self._find_line_end(end)  
            
#             yield from self._read_chunk(start, end)  

#     def _find_line_start(self, position):  
#         """Adjust position to beginning of next line"""  
#         with open(self.file_path, 'r', encoding='utf-8') as f:  
#             if position > 0:  
#                 f.seek(position - 1)  
#                 if f.read(1) != '\n':  
#                     # Find next newline character  
#                     while True:  
#                         pos = f.tell()  
#                         if pos >= self.file_size:  
#                             return self.file_size  
#                         chunk = f.read(self.buffer_size)  
#                         if not chunk:  
#                             return self.file_size  
#                         idx = chunk.find('\n')  
#                         if idx >= 0:  
#                             return pos + idx + 1  
#             return position  

#     def _find_line_end(self, position):  
#         """Adjust position to end of previous line"""  
#         with open(self.file_path, 'r', encoding='utf-8') as f:  
#             f.seek(position)  
#             while True:  
#                 pos = f.tell()  
#                 chunk = f.read(self.buffer_size)  
#                 if not chunk:  
#                     return self.file_size  
#                 idx = chunk.find('\n')  
#                 if idx >= 0:  
#                     return pos + idx + 1  

#     def _read_chunk(self, start, end):  
#         with open(self.file_path, 'r', encoding='utf-8') as f:  
#             f.seek(start)  
#             buffer = []  
#             while f.tell() < end:  
#                 line = f.readline()  
#                 if not line:  
#                     break  
#                 buffer.append(dict(input_ids = line.strip()))  
                
#                 # Optional in-memory shuffling  
#                 if self.shuffle and len(buffer) >= 1000:  
#                     torch.randperm(len(buffer), generator=torch.Generator().manual_seed(  
#                         self.rank * 1000 + (torch.utils.data.get_worker_info().id if torch.utils.data.get_worker_info() else 0)  
#                     )).tolist()  
#                     yield from buffer  
#                     buffer = []  
            
#             if buffer:  
#                 yield from buffer 

# def setup_distributed():  
#     dist.init_process_group(  
#         backend='nccl',  
#         init_method='env://',  
#         world_size=int(os.environ['WORLD_SIZE']),  
#         rank=int(os.environ['RANK'])  
#     )  
#  
# if __name__ == "__main__":  
#     setup_distributed()  
    
#     dataset = DistributedTextDataset("huge_file.txt", shuffle=True)  
    
#     dataloader = DataLoader(  
#         dataset,  
#         batch_size=1024,  
#         num_workers=4,  
#         pin_memory=True,  
#         persistent_workers=True,  
#         worker_init_fn=lambda worker_id: torch.manual_seed(  
#             dist.get_rank() * 1000 + worker_id  
#         )  
#     )  
    
#     for epoch in range(10):  
#         for batch in dataloader:  
#             # Training logic  
#             pass