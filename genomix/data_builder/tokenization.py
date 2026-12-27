#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		tokenization.py
@Time    :   	2024/12/11 15:13:53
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

@Desc    :   	 tokenization for seqsence when training model

"""

import os
import copy
from dataclasses import dataclass
from itertools import chain
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import json
import gc
import multiprocessing as mp
from tqdm import tqdm
from datasets import IterableDataset, Dataset, IterableDatasetDict, DatasetDict

from ..tokenizers import (
    get_tokenizer_cls, 
    PRETRAINED_MODEL_NAME_CLS_MAP,
    BioSeqTokenizerMap,
)
from ..utils.constants import SPECIAL_TOKENS, INITIAL_ALPHABETS
from ..utils.sequence import chunk_sequence, pad_int_sequence

logger = logging.getLogger(__name__)

class TokenizationConfig:

    def to_dict(self):
        return self.__dict__

    def to_json_string(self):
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, dict_obj: Dict[str, Any]):
        return cls(**dict_obj)

    @classmethod
    def from_json_string(cls, json_string: str):
        return cls.from_dict(json.loads(json_string))
    
    @classmethod
    def from_json_file(cls, json_file):
        """
        Instantiates a [`PretrainedConfig`] from the path to a JSON file of parameters.

        Args:
            json_file (`str` or `os.PathLike`):
                Path to the JSON file containing the parameters.

        Returns:
            [`PretrainedConfig`]: The configuration object instantiated from that JSON file.

        """
        config_dict = cls._dict_from_json_file(json_file)
        return cls(**config_dict)
    
    @classmethod
    def _dict_from_json_file(cls, json_file):
        with open(json_file, "r", encoding="utf-8") as reader:
            text = reader.read()
        return json.loads(text)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.to_json_string()})"

    def __str__(self):
        return self.__repr__()
    

class GenoMixTokenizationConfig(TokenizationConfig):

    def __init__(
        self,
        tokenizer_type: str = 'CHAR_TOKEN',
        tokenizer_pretrained_model_path: Optional[str] = None,
        # for char tokenization
        chars = INITIAL_ALPHABETS,

        # for tokenizer initialization
        model_max_length: Optional[int] = 1024,
        padding_side: Optional[str] = "left",       # causal: left (as GPT2), mlm: right (as BERT, https://huggingface.co/learn/llm-course/en/chapter7/2)
        truncation_side: Optional[str] = "right",
        bos_token: Optional[str] = SPECIAL_TOKENS.BOS.value,
        eos_token: Optional[str] = SPECIAL_TOKENS.EOS.value,
        unk_token: Optional[str] = SPECIAL_TOKENS.UNK.value,
        mask_token: Optional[str] = SPECIAL_TOKENS.MASK.value,
        pad_token: Optional[str] = SPECIAL_TOKENS.PAD.value,
        add_bos_token: Optional[bool] = False,
        add_eos_token: Optional[bool] = False,
        add_prefix_space: Optional[bool] = False,
        do_lower_case: Optional[bool] = False,
    ):

        super().__init__()

        assert tokenizer_type in PRETRAINED_MODEL_NAME_CLS_MAP.keys(), f"tokenizer_type must be one of {PRETRAINED_MODEL_NAME_CLS_MAP.keys()}"
        
        self.tokenizer_type = tokenizer_type
        self.tokenizer_pretrained_model_path = tokenizer_pretrained_model_path

        self.chars = chars

        self.model_max_length = model_max_length
        self.padding_side = padding_side
        self.truncation_side = truncation_side
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token
        self.mask_token = mask_token
        self.pad_token = pad_token

        self.add_bos_token = add_bos_token
        self.add_eos_token = add_eos_token
        self.add_prefix_space = add_prefix_space
        self.do_lower_case = do_lower_case


class GenoMixTokenization:

    def __init__(
        self, 
        config: GenoMixTokenizationConfig,
        pad_eos_same: Optional[bool] = False,
    ):
        """_summary_

        Parameters
        ----------
        config : GenoMixTokenizationConfig
            configuration for tokenization

        """
        self._config = config
        config_dict = copy.deepcopy(config).to_dict()
        tokenizer_type = config_dict.pop("tokenizer_type", None)
        tokenizer_pretrained_model_path = config_dict.pop("tokenizer_pretrained_model_path", None)
        chars = config_dict.pop("chars", None)

        assert tokenizer_type is not None, "tokenizer_type must be provided"
        
        if tokenizer_pretrained_model_path is not None:
            _tokenizer = get_tokenizer_cls(tokenizer_type).from_pretrained(
                pretrained_model_name_or_path = tokenizer_pretrained_model_path,
                local_files_only=True,
                **config_dict)
        elif tokenizer_type == "CHAR_TOKEN" and chars is not None:
            _tokenizer = get_tokenizer_cls(tokenizer_type)(
                characters = chars, 
                **config_dict
            )
        else:
            raise ValueError(f"If tokenizer_pretrained_model_path in {config_dict} is not provided,  " +
                            "`tokenizer_type` must be CHAR_TOKEN, and `chars` must be provided")

        # we treat the pad_token as the eos_token
        if pad_eos_same:
            _tokenizer.pad_token = _tokenizer.eos_token
        # _tokenizer.pad_token = _tokenizer.eos_token

        self._tokenizer = _tokenizer

    @property
    def tokenizer(self):
        return self._tokenizer
    
    @property
    def config(self):
        return self._config
     
    def tokenize_and_chunk_with_dataset(
        self,
        input_dataset: Union[IterableDatasetDict, DatasetDict, IterableDataset, Dataset],
        sequence_column_name: Optional[str] = None, 
        # for tokenizer.map
        padding: Optional[Union[str, bool]] = "max_length",
        truncation: Optional[bool] = True,
        stride: Optional[int] = 16, # overlap between chunks
        return_overflowing_tokens: Optional[bool] = True,
        token_min_ctx_fraction: Optional[float] = 1.0,
        use_streaming: Optional[bool] = False, # used for IterableDataset or IterableDatasetDict
        num_proc: Optional[int] = 4,
        overwrite_cache: Optional[bool] = True,
    ):
        """Tokenize a transformers.datasets in parallel.

        Parameters
        ----------
        input_dataset : Union[IterableDatasetDict, DatasetDict, IterableDataset, Dataset]
            input dataset
        sequence_column_name : Optional[str], optional
            column name for sequence to be tokenized, by default None
            - if None, the first column is used
        padding : Optional[Union[str, bool]], optional
            padding strategy, by default "max_length"
        truncation : Optional[bool], optional
            truncation strategy, by default True
        stride : Optional[int], optional
            overlap between chunks, by default 16
        token_min_ctx_fraction : Optional[float], optional
            minimum tokenized sequence length fraction, by default 1.0
        use_streaming : Optional[bool], optional
            used for IterableDataset or IterableDatasetDict, by default False
        overwrite_cache : Optional[bool], optional
            overwrite cache, by default True

        Returns
        -------
        Union[IterableDatasetDict, DatasetDict, IterableDataset, Dataset] depending on the input_dataset type
            tokenized dataset
        
        Example:
        --------

        # initialize the tokenizer
        tokenization = GenoMixTokenization(
            GenoMixTokenizationConfig(
            tokenizer_type = 'CHAR_TOKEN',
            # for tokenizer initialization
            model_max_length = 15,
            add_bos_token=True,
            add_eos_token=True,
        ))

        data_file = 'test.txt'
        # the content of the file is like (each line is a sequence):
            CACCCTAAACCCTAACCCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCCTAAACCCT
            ACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTAACCCTAACCCTAACCC
        # load_dataset
        x = load_dataset(
            'text', 
            data_files={"train": data_file, "test":data_file}, 
            streaming=False
        )
        >>> x
        DatasetDict({
            train: Dataset({
                features: ['text'],
                num_rows: 2
            })
            test: Dataset({
                features: ['text'],
                num_rows: 2
            })
        })

        # tokenize and chunk the dataset
        y = tokenization.tokenize_and_chunk_with_dataset(
            input_dataset=x,
            sequence_column_name='text',
            stride=0,
            token_min_ctx_fraction=0.0,
            num_proc=4,
            use_streaming=False
        )
        >>> y
        DatasetDict({
            train: Dataset({
                features: ['input_ids', 'attention_mask'],
                num_rows: 10
            })
            test: Dataset({
                features: ['input_ids', 'attention_mask'],
                num_rows: 10
            })
        })

        """

        tokenizer_map = BioSeqTokenizerMap(
            self.tokenizer,
            max_length=self.tokenizer.model_max_length,
            stride=stride,
            min_len_frac=token_min_ctx_fraction,
            streaming=use_streaming,
            num_proc=num_proc,
        )
        token_ds = tokenizer_map.do_map(
            input_dataset,
            dataset_col_tokenize = sequence_column_name,
            padding = padding,
            truncation=truncation,
            return_overflowing_tokens = return_overflowing_tokens,
            load_from_cache_file = not overwrite_cache,  # not used in streaming mode
        )
        if tokenizer_map.need_chunking:
            token_ds = tokenizer_map.get_chunked_tokenized_dataset(token_ds)
        return token_ds
    
    # this is only used to chunk int saved in text file (result of char to int. ie, input_ids)
    # padding is dependent on the tokenizer.padding_side and token_min_ctx_fraction
    def chunk_with_text_file(
        self,
        input_int_txt_fname: str, # a very long sequence
        stride: Optional[int] = 16, # overlap between chunks
        token_min_ctx_fraction: Optional[float] = 1.0,
        save_path: Optional[str] = None,
        save_file_prefix: Optional[str] = None,
        remove_existing_output_files: Optional[bool] = True,
        save_attn_mask: Optional[bool] = False,
        **kwargs
    ):
        """Chunk a text file with integer sequences, and save the chunked sequences to text files.

        NOTE: this function guarantee the order of the output lines the corresponding to the input lines.

        Parameters
        ----------
        input_int_txt_fname : str
            input text file name
        
        stride : Optional[int], optional
            overlap between chunks, by default 16

        token_min_ctx_fraction : Optional[float], optional
            minimum tokenized sequence length fraction, by default 1.0

        save_path : Optional[str], optional
            save path for tokenized output files, by default None
        save_file_prefix : Optional[str], optional
            save file prefix, by default None
        remove_existing_output_files : Optional[bool], optional
            remove existing output files, by default True
        save_attn_mask : Optional[bool], optional
            save attention mask, by default False

            
        Example:
        --------

        # raw text file, which is the result of calling `genomix.utils.extract_sequence.extract_seq_from_fasta()`: 
        extract_seq_from_fasta(
            input_fa, 
            output_path, 
            output_file_base_name=OUTPUT_FILE_BASE_NAME,
            num_proc = 16,
            min_seq_len = 1024, # minimum sequence length
            # re_partten_str = r"NC_\d*.\d* Homo sapiens isolate \w*\d* chromosome (\d*|\w), alternate assembly T2T-CHM13v2.0",
            re_partten_str=r"chr(\d*|\w)",
            test_chr=['22']
        )
        # the content of the file is like (each line is a sequence):
            CACCCTAAACCCTAACCCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCCTAAACCCT
            ACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTAACCCTAACCCTAACCC

        # char to int by calling `genomix.utils.ctoi.convert_to_int()`, the result is saved in `data/seqs.txt.int`
        convert_to_int(extract_seq_fname, num_proc=2)
        # the content of the file is like (each line is a sequence):
           1,0,1,1,1,3,0,0,0,1,1,1,3,0,0,1,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,1,3,0,0,0,1,1,1,3
           0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1

        # initialize the tokenizer
        from genomix.tokenization import GenoMixTokenization, GenoMixTokenizationConfig
        tokenization = GenoMixTokenization(
            GenoMixTokenizationConfig(
            tokenizer_type = 'CHAR_TOKEN',
            # for tokenizer initialization
            model_max_length = 15,
            add_bos_token=True,
            add_eos_token=True,
        ))

        # chunk the int file
        tokenization.chunk_with_text_file(
            'data/seqs.txt.int',
            stride=2, # overlap between chunks
            token_min_ctx_fraction = 1.0,
            save_path='path/to/save',
            save_file_prefix = None,
            remove_existing_output_files = True,
            save_attn_mask = True,
        )

        # the output files are:
        #   path/to/save/input_ids.txt
                5,1,0,1,1,1,3,0,0,0,1,1,1,3,6
                5,1,3,0,0,1,1,1,1,3,0,0,1,1,6
                5,1,1,1,3,0,0,1,1,1,3,0,0,1,6
                5,0,1,1,1,3,0,0,1,1,1,3,0,0,6
                5,0,0,1,1,1,3,0,0,1,1,1,1,3,6
                5,0,1,1,1,3,1,0,1,1,1,3,1,0,6
                5,1,0,1,1,1,3,1,0,1,1,1,3,1,6
                5,3,1,0,1,1,1,3,1,0,1,1,1,3,6
                5,1,3,1,0,1,1,1,3,1,0,1,1,1,6
                5,1,1,3,0,0,1,1,1,3,0,0,1,1,6
        #   path/to/save/attention_mask.txt if save_attn_mask=True
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
        
        """
        save_path = os.path.dirname(input_int_txt_fname) if save_path is None else save_path
        assert save_path is not None and os.path.isdir(save_path), "save_path must be provided and valid"
        save_file_prefix = save_file_prefix + '-' if save_file_prefix is not None else ""

        # save files
        input_ids_fname = os.path.join(save_path, f"{save_file_prefix}input_ids.txt")
        attention_mask_fname = os.path.join(save_path, f"{save_file_prefix}attention_mask.txt")

        if remove_existing_output_files:
            if os.path.exists(input_ids_fname):
                os.remove(input_ids_fname)
            if os.path.exists(attention_mask_fname):
                os.remove(attention_mask_fname)

        bos_token_id = [self.tokenizer.bos_token_id] if self.tokenizer.add_bos_token else []
        eos_token_id = [self.tokenizer.eos_token_id] if self.tokenizer.add_eos_token else []

        bos_attn_mask = [1] if self.tokenizer.add_bos_token else []
        eos_attn_mask = [1] if self.tokenizer.add_eos_token else [] 

        _chunk_length = self.config.model_max_length - len(bos_token_id + eos_token_id)

        with open(input_int_txt_fname, 'r', encoding='utf-8') as f, open(input_ids_fname, 'w', encoding='utf-8') as f_out: 
            for line in f:
                token_ids = list(map(int, line.strip().split(',')))
                chunked_seq = chunk_sequence(token_ids, chunk_size=_chunk_length, overlap_step=stride,n_proc=0)

                for i_seq in chunked_seq:
                    i_re_seq = pad_int_sequence(
                        i_seq, bos_token_id, eos_token_id, self.config.model_max_length, token_min_ctx_fraction, 
                        self.tokenizer.pad_token_id, self.tokenizer.padding_side
                    )
                    if i_re_seq is not None and save_attn_mask:
                        chunk_attn_mask = pad_int_sequence(
                            [1] * len(i_seq), bos_attn_mask, eos_attn_mask, self.config.model_max_length, token_min_ctx_fraction, 
                            0, self.tokenizer.padding_side
                        )

                    # i_tokens = bos_token_id + [int(x) for x in i_seq] + eos_token_id
                    # _remain_length = len(i_seq) - _min_chunk_length

                    # if _remain_length < 0:
                    #     continue
                    # elif _remain_length == 0:
                    #     i_re_seq = i_tokens
                    #     if save_attn_mask:
                    #         chunk_attn_mask = [1] * len(i_tokens)
                    # else:
                    #     # padding if needed
                    #     if self.tokenizer.padding_side == 'right':
                    #         i_re_seq = i_tokens + [self.tokenizer.pad_token_id] * (self.config.model_max_length - len(i_tokens))
                    #         if save_attn_mask:
                    #             chunk_attn_mask = [1] * len(i_tokens) + [0] * (self.config.model_max_length - len(i_tokens))
                    #     else:
                    #         i_re_seq = [self.tokenizer.pad_token_id] * (self.config.model_max_length - len(i_tokens)) + i_tokens
                    #         if save_attn_mask:
                    #             chunk_attn_mask = [0] * (self.config.model_max_length - len(i_tokens)) + [1] * len(i_tokens)
                    if i_re_seq is not None:
                        f_out.write(','.join(map(str, i_re_seq)) + '\n')
                        if save_attn_mask and chunk_attn_mask is not None:
                            with open(attention_mask_fname, 'a+', encoding='utf-8') as f_mask_attn:
                                f_mask_attn.write(','.join(map(str, chunk_attn_mask)) + '\n')
    
    # this is only used to chunk int saved in text file (result of char to int. ie, input_ids)
    # padding is dependent on the tokenizer.padding_side and token_min_ctx_fraction
    def chunk_with_text_file_v2(
        self,
        input_int_txt_fname: str, # a very long sequence
        stride: Optional[int] = 16, # overlap between chunks
        token_min_ctx_fraction: Optional[float] = 1.0,
        save_path: Optional[str] = None,
        save_file_prefix: Optional[str] = None,
        remove_existing_output_files: Optional[bool] = True,
        save_attn_mask: Optional[bool] = False,
        batch_size: Optional[int] = 2,
        num_proc: Optional[int] = 4,
        **kwargs
    ):
        """Chunk a text file with integer sequences, and save the chunked sequences to text files.

        NOTE: this function DOES NOT guarantee the order of the output lines due to the parallel processing.

        Parameters
        ----------
        input_int_txt_fname : str
            input text file name, each line is a sequence. 
            The sequence was extracted directly from fasta files and  was already converted to int, and saved in the text file.
        
        stride : Optional[int], optional
            overlap between chunks, by default 16
        
        token_min_ctx_fraction : Optional[float], optional
            minimum tokenized sequence length fraction, by default 1.0
        
        save_path : Optional[str], optional
            save path for chunked sequence, by default None
            The chunk size is determined by the model_max_length.
            - if None, save_path = os.path.dirname(input_int_txt_fname)

        save_file_prefix : Optional[str], optional
            save file prefix, by default None
            - if None, save_file_prefix = "". 
            - recommended to use the base name of input_int_txt_fname

        remove_existing_output_files : Optional[bool], optional
            remove existing output files, by default True

        save_attn_mask : Optional[bool], optional
            save attention mask, by default False

        batch_size : Optional[int], optional
            batch size for chunking in one process, by default 2
            The batch size is the number of lines to be processed in one process.

        num_proc : Optional[int], optional
            number of processes for chunking, by default 4
        
        Example:
        --------

        # raw text file, which is the result of calling `genomix.utils.extract_sequence.extract_seq_from_fasta()`: 
        extract_seq_from_fasta(
            input_fa, 
            output_path, 
            output_file_base_name=OUTPUT_FILE_BASE_NAME,
            num_proc = 16,
            min_seq_len = 1024, # minimum sequence length
            # re_partten_str = r"NC_\d*.\d* Homo sapiens isolate \w*\d* chromosome (\d*|\w), alternate assembly T2T-CHM13v2.0",
            re_partten_str=r"chr(\d*|\w)",
            test_chr=['22']
        )
        # the content of the file is like (each line is a sequence):
            CACCCTAAACCCTAACCCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCCTAAACCCT
            ACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTAACCCTAACCCTAACCC

        # char to int by calling `genomix.utils.ctoi.convert_to_int()`, the result is saved in `data/seqs.txt.int`
        convert_to_int(extract_seq_fname, num_proc=2)
        # the content of the file is like (each line is a sequence):
           1,0,1,1,1,3,0,0,0,1,1,1,3,0,0,1,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,1,3,0,0,0,1,1,1,3
           0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,1,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1,3,0,0,1,1,1

        # initialize the tokenizer
        from genomix.tokenization import GenoMixTokenization, GenoMixTokenizationConfig
        tokenization = GenoMixTokenization(
            GenoMixTokenizationConfig(
            tokenizer_type = 'CHAR_TOKEN',
            # for tokenizer initialization
            model_max_length = 15,
            add_bos_token=True,
            add_eos_token=True,
        ))

        # chunk the int file
        tokenization.chunk_with_text_file(
            'data/seqs.txt.int',
            stride=2, # overlap between chunks
            token_min_ctx_fraction = 1.0,
            save_path='path/to/save',
            save_file_prefix = None,
            remove_existing_output_files = True,
            save_attn_mask = True,
        )

        # the output files are:
        #   path/to/save/input_ids.txt
                5,1,0,1,1,1,3,0,0,0,1,1,1,3,6
                5,1,3,0,0,1,1,1,1,3,0,0,1,1,6
                5,1,1,1,3,0,0,1,1,1,3,0,0,1,6
                5,0,1,1,1,3,0,0,1,1,1,3,0,0,6
                5,0,0,1,1,1,3,0,0,1,1,1,1,3,6
                5,0,1,1,1,3,1,0,1,1,1,3,1,0,6
                5,1,0,1,1,1,3,1,0,1,1,1,3,1,6
                5,3,1,0,1,1,1,3,1,0,1,1,1,3,6
                5,1,3,1,0,1,1,1,3,1,0,1,1,1,6
                5,1,1,3,0,0,1,1,1,3,0,0,1,1,6
        #   path/to/save/attention_mask.txt if save_attn_mask=True
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1

        """

        save_path = os.path.dirname(input_int_txt_fname) if save_path is None else save_path
        assert save_path is not None and os.path.isdir(save_path), "save_path must be provided and valid"
        save_file_prefix = save_file_prefix + '-' if save_file_prefix is not None else ""

        logger.info(f"chunking int text file: {input_int_txt_fname}")

        # save files
        input_ids_fname = os.path.join(save_path, f"{save_file_prefix}input_ids.txt")
        attention_mask_fname = os.path.join(save_path, f"{save_file_prefix}attention_mask.txt")

        if remove_existing_output_files:
            if os.path.exists(input_ids_fname):
                os.remove(input_ids_fname)
            if os.path.exists(attention_mask_fname):
                os.remove(attention_mask_fname)

        bos_token_id = [self.tokenizer.bos_token_id] if self.tokenizer.add_bos_token else []
        eos_token_id = [self.tokenizer.eos_token_id] if self.tokenizer.add_eos_token else []

        with open(input_int_txt_fname, "rt", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
        # Create chunks based on line numbers
        batchs = []
        for i in range(0, total_lines, batch_size):
            batchs.append((
                input_int_txt_fname, 
                i, 
                batch_size, 
                total_lines,
                input_ids_fname, 
                save_attn_mask,
                attention_mask_fname, 
                self.tokenizer.model_max_length, 
                stride, 
                token_min_ctx_fraction,
                bos_token_id,
                eos_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.padding_side))

        with mp.Pool(processes=num_proc) as pool:
                pool.starmap(_chunk_sequence_helper, batchs)

        logger.info(f"Done! save at: {input_ids_fname} and {attention_mask_fname} if save_attn_mask=True")
        # with open(input_ids_fname, "w", encoding="utf-8") as f:
        #     for result in results:
        #         for line in result[0]:
        #             f.write(line + "\n")
        #         if save_attn_mask:
        #             with open(attention_mask_fname, "a+", encoding="utf-8") as f_mask:
        #                 for line in result[1]:
        #                     f_mask.write(line + "\n")

    def tokenize_and_chunk_with_text_file(
        self,
        input_txt_fname: str, # a very long sequence
        batch_size: Optional[int] = None,
        stride: Optional[int] = 16, # overlap between chunks
        num_proc: Optional[int] = 16,
        token_min_ctx_fraction: Optional[float] = 1.0,
        disable_tqdm: Optional[bool] = False,
        save_path: Optional[str] = None,
        save_file_prefix: Optional[str] = None,
        remove_existing_output_files: Optional[bool] = True,
        save_attn_mask: Optional[bool] = True,
    ):
        """Tokenize a text file in parallel using transformers.tokenizer() function, and save the tokenized sequences to text files.
        
        Parameters
        ----------
        input_txt_fname : str
            input text file name

        batch_size : int, optional
            batch size for tokenization, by default None
            - if None, batch_size = total_lines // num_proc, where total_lines = total number of lines in the input file

        stride : int, optional
            overlap between chunks, by default 16

        num_proc : int, optional
            number of processes for tokenization, by default 16

        token_min_ctx_fraction : float, optional
            minimum tokenized sequence length fraction, by default 1.0

        disable_tqdm : bool, optional
            disable tqdm, by default False

        save_path : str, optional
            save path for tokenized output files, by default None

        save_file_prefix : str, optional
            save file prefix, by default None
            
        remove_existing_output_files : bool, optional
            remove existing output files, by default True
        
        save_attn_mask : bool, optional
            save attention mask, by default True
        
        
        Example:
        --------
        data_file = 'test.txt'
        # the content of the file is like (each line is a sequence):
            CACCCTAAACCCTAACCCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCCTAAACCCT
            ACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTCACCCTAACCCTAACCCTAACCC

        tokenization.tokenize_and_chunk_with_text_file(
            data_file,
            batch_size = None,
            stride=2, # overlap between chunks
            num_proc=4,
            token_min_ctx_fraction = 1.0,
            save_path='/home/share/huadjyin/home/baiyong01/projects/genomix/demo',
            save_file_prefix=None,
            remove_existing_output_files= True,
            save_attn_mask = False,
        )

        # the output files are:
        #   path/to/save/input_ids.txt
                5,1,0,1,1,1,3,0,0,0,1,1,1,3,6
                5,1,3,0,0,1,1,1,1,3,0,0,1,1,6
                5,1,1,1,3,0,0,1,1,1,3,0,0,1,6
                5,0,1,1,1,3,0,0,1,1,1,3,0,0,6
                5,0,0,1,1,1,3,0,0,1,1,1,1,3,6
                5,0,1,1,1,3,1,0,1,1,1,3,1,0,6
                5,1,0,1,1,1,3,1,0,1,1,1,3,1,6
                5,3,1,0,1,1,1,3,1,0,1,1,1,3,6
                5,1,3,1,0,1,1,1,3,1,0,1,1,1,6
                5,1,1,3,0,0,1,1,1,3,0,0,1,1,6
        #   path/to/save/attention_mask.txt if save_attn_mask=True
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
                1,1,1,1,1,1,1,1,1,1,1,1,1,1,1

        
        """

        save_path = os.path.dirname(input_txt_fname) if save_path is None else save_path
        assert save_path is not None and os.path.isdir(save_path), "save_path must be provided and valid"
        save_file_prefix = save_file_prefix + '-' if save_file_prefix is not None else ""

        input_ids_fname = os.path.join(save_path, f"{save_file_prefix}input_ids.txt")
        attention_mask_fname = os.path.join(save_path, f"{save_file_prefix}attention_mask.txt")

        if remove_existing_output_files:
            if os.path.exists(input_ids_fname):
                os.remove(input_ids_fname)
            if os.path.exists(attention_mask_fname):
                os.remove(attention_mask_fname)

        # read the text file
        """Read a large text file in parallel."""
        # Determine the total number of lines in the file, 
        # this already takes care of the case where the file is empty
        with open(input_txt_fname, "rt", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
        
        logger.info(f"Total number of lines in the input file: {total_lines}")

        batch_size = total_lines // num_proc if batch_size is None else batch_size
        if batch_size < 1:
            logger.warning(f"batch_size is less than 1, setting batch_size = 1, and num_proc = total_lines ({total_lines})")
            batch_size = 1
            num_proc = total_lines
        # Create chunks based on line numbers
        batchs = [(input_txt_fname, i, batch_size) for i in range(0, total_lines, batch_size)]

        logger.info(f"Total number of batches: {len(batchs)}, batch_size={batch_size}, with number of processes: {num_proc}")
        # resulting: batches[0] = batch_size  * len(data[0])
        # Use multiprocessing to tokenize each chunk
        with mp.Pool(processes=num_proc) as pool:
            results = pool.starmap(
                _tokenize_chunk_txt, [
                    batch + (self.tokenizer, stride, token_min_ctx_fraction, save_attn_mask) for batch in 
                    tqdm(batchs, desc=f"Running tokenizer on text file", disable=disable_tqdm)
                ]
            ) 
        
        logger.info(f"Total number of chunks: {len(results)}, writing to output files...")
        total_tokenized_lines = 0
        if save_attn_mask:
            with open(input_ids_fname, 'a+', encoding='utf-8') as f_input_ids, open(attention_mask_fname, 'a+', encoding='utf-8') as f_mask_attn:
                for result in results:
                    total_tokenized_lines += len(result["input_ids"])
                    for i_input_ids in result["input_ids"]:
                        f_input_ids.write(','.join(map(str, i_input_ids)) + '\n')
                    for i_mask_attn in result["attention_mask"]:
                        f_mask_attn.write(','.join(map(str, i_mask_attn)) + '\n')
        else:
            with open(input_ids_fname, 'a+', encoding='utf-8') as f_input_ids:
                for result in results:
                    total_tokenized_lines += len(result["input_ids"])
                    for i_input_ids in result["input_ids"]:
                        f_input_ids.write(','.join(map(str, i_input_ids)) + '\n')
        del results
        gc.collect() 


def _tokenize_chunk_txt(
        input_txt_fname: str,
        start_line: int,
        num_lines: int, 
        tokenizer,
        stride: int,
        min_len_frac: float,
        save_attn_mask: bool
    ):
    """Tokenize a chunk of lines."""

    # Read the chunk of lines
    batch = []
    with open(input_txt_fname, "rt", encoding="utf-8") as f:
        for current_line, line in enumerate(f):
            if current_line >= start_line and current_line < start_line + num_lines:
                batch.append(line.strip())
            elif current_line >= start_line + num_lines:
                break
    
    bos_token_id = [tokenizer.bos_token_id] if tokenizer.add_bos_token else []
    eos_token_id = [tokenizer.eos_token_id] if tokenizer.add_eos_token else []
    
    if tokenizer.is_fast:
        tokenized_batch = tokenizer(
            batch,
            max_length=tokenizer.model_max_length,
            padding=True,
            truncation=True,
            return_overflowing_tokens=True,
            stride=stride,
            add_special_tokens=True,
        )
        # list_keys = list(tokenized_batch.keys())
        # assert (set(['input_ids', 'attention_mask']).issubset(set(list_keys)), 
        #         "Only support model_input_names = ['input_ids', 'attention_mask'].")
        
        min_tokenized_seq_len = int(min_len_frac * (tokenizer.model_max_length - len(bos_token_id + eos_token_id)))
        # filter out the chunks with length less than min_len_frac
        for i, attention_mask in tokenized_batch["attention_mask"]:
                if sum(attention_mask) < min_tokenized_seq_len:
                    tokenized_batch["input_ids"].pop(i)
                    tokenized_batch["attention_mask"].pop(i)

        if not save_attn_mask:
            tokenized_batch.pop("attention_mask")
        return tokenized_batch
    else:
        tokenized_batch = tokenizer(
            batch,
            max_length=tokenizer.model_max_length,
            padding=False,
            truncation=False,
            return_overflowing_tokens=False,
            stride=0,
            add_special_tokens=False,
        )
        # tokenized_batch.keys(): ['input_ids', 'attention_mask']
        for k in tokenized_batch.keys():
                if k not in ['input_ids', 'attention_mask']:
                    raise KeyError("Only support model_input_names = ['input_ids', 'attention_mask']")
       
        # tokenized_batch is a dict of list of list, because of batch setting (mulyiple samples), the format is like:
        # {'input_ids': [1, 2, 3, 4, 5]], 'attention_mask': [1, 1, 1, 1, 1]}
        # {'input_ids': [5, 6, 7, 8, 9]], 'attention_mask': [1, 1, 1, 1, 1]}
        # ...
        #
        # use list(chain(*tokenized_batch[k])) to flatten the list, and the following results in, like,:
        # {'input_ids': [1, 2, 3, 4, 5, 5, 6, 7, 8, 9], 'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}
        concat_token_ids = {k: list(chain(*tokenized_batch[k])) for k in tokenized_batch.keys()}

        if not save_attn_mask:
            concat_token_ids.pop("attention_mask")

        bos_attn_mask = [1] if tokenizer.add_bos_token else []
        eos_attn_mask = [1] if tokenizer.add_eos_token else []

        _chunk_length = tokenizer.model_max_length - len(bos_token_id + eos_token_id)

        result_chunks = {}
        for k, v in concat_token_ids.items():
            chunked_ids = []
            chunked_seq = chunk_sequence(v, chunk_size=_chunk_length, overlap_step=stride, n_proc=0)
            for i_seq in chunked_seq:
                start_id = bos_token_id if k == 'input_ids' else bos_attn_mask
                end_id = eos_token_id if k == 'input_ids' else eos_attn_mask

                i_re = pad_int_sequence(
                    i_seq, start_id, end_id, tokenizer.model_max_length, min_len_frac, 
                    tokenizer.pad_token_id, tokenizer.padding_side
                )
                if i_re is not None:
                    chunked_ids.append(i_re)     
            result_chunks[k] = chunked_ids

        del tokenized_batch
        del concat_token_ids
        gc.collect()
        return result_chunks


def _chunk_sequence_helper(
    input_int_txt_fname: str,
    start_line: int,
    num_lines: int,
    total_lines: int,
    input_ids_fname: str,
    save_attn_mask: bool,
    attention_mask_fname: str,

    model_max_length: int,
    stride: int,
    token_min_ctx_fraction: float,
    bos_token_id: List[Any], 
    eos_token_id: List[Any], 
    padding_id: int, 
    padding_side: str='left'
):
    
    # Read the chunk of lines
    batch = []
    with open(input_int_txt_fname, "rt", encoding="utf-8") as f:
        for current_line, line in enumerate(f):
            if current_line >= start_line and current_line < start_line + num_lines:
                logger.info(f"processing line {current_line + 1}/{total_lines}")
                batch.append(line.strip())
            elif current_line >= start_line + num_lines:
                break
    _chunk_length = model_max_length - len(bos_token_id + eos_token_id)

    bos_attn_mask = [1] if len(bos_token_id) > 0 else []
    eos_attn_mask = [1] if len(eos_token_id) > 0 else []

    re_seq = []
    re_attn_mask = []
    for i_seq in batch:
        token_ids = list(map(int, i_seq.split(',')))
        chunked_seq = chunk_sequence(token_ids, chunk_size=_chunk_length, overlap_step=stride,n_proc=0)
        for i_seq in chunked_seq:
            i_re_seq = pad_int_sequence(
                i_seq, bos_token_id, eos_token_id, model_max_length, token_min_ctx_fraction, 
                padding_id, padding_side
            )
            if i_re_seq is not None:
                re_seq.append(','.join(list(map(str, i_re_seq))))

                # with open(input_ids_fname, 'a+', encoding='utf-8') as f_out:
                #     f_out.write(','.join(list(map(str, i_re_seq))) + '\n')
            if i_re_seq is not None and save_attn_mask:
                chunk_attn_mask = pad_int_sequence(
                    [1] * len(i_seq), bos_attn_mask, eos_attn_mask, model_max_length, token_min_ctx_fraction, 
                    0, padding_side
                )
                if chunk_attn_mask is not None:
                    re_attn_mask.append(','.join(list(map(str, chunk_attn_mask))))
                    # with open(attention_mask_fname, 'a+', encoding='utf-8') as f_mask_attn:
                    #     f_mask_attn.write(','.join(list(map(str, chunk_attn_mask))) + '\n')
    if len(re_seq)>0:
        with open(input_ids_fname, 'a+', encoding='utf-8') as f_out:
            for i_seq_ in re_seq:
                f_out.write(i_seq_ + '\n')
    if len(re_attn_mask)>0:
        with open(attention_mask_fname, 'a+', encoding='utf-8') as f_mask_attn:
            for i_attn_mask_ in re_attn_mask:
                f_mask_attn.write(i_attn_mask_ + '\n')

    logger.info(f"finished processing chunking: start_line {start_line} with number of {len(batch)} lines")
    # return re_seq, re_attn_mask