#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :      token_gen.py
@Time    :      2024/01/16 21:59:02
@Author  :      Yong Bai 
@Contact :      baiyong at genomics.cn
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

@Desc    :      None

"""
import sys
import os
import logging
from typing import Iterable, List, Literal, Optional, Union
from tqdm import tqdm
from functools import wraps, partial

from datasets import load_from_disk, DatasetDict, concatenate_datasets

from pathlib import Path
sys.path.append(
    str(Path(__file__).resolve().parents[2]) #
) 

from genomix.utils import (
    check_dir_exists,
    check_file_exists,
    chunk_sequence,
    down_sampling,
    batch_iterator,
    write_txt,
    SPECIAL_TOKENS,
    TOKENIZER_MODELS,
    INITIAL_ALPHABETS
)

from genomix.tokenizers import (
    BioSeqBaseBPETokenizer, 
    BioSeqBaseUnigramTokenizer
)


logger = logging.getLogger("tokenizer_train")

def _bpe_tokenizer_train(
    data_iterator: Iterable[str] = None,
    unk_token: str = "<UNK>",
    train_kwargs: Optional[dict] = None,
    output_dir: str = None,
):
    train_kwargs = train_kwargs if train_kwargs is not None else {}

    
    logger.info("Training BPE tokenizer starts...")
    _tokenizer = BioSeqBaseBPETokenizer(unk_token=unk_token)
    _tokenizer.train_from_iterator(
        data_iterator,
        **train_kwargs
    )
    _tokenizer.save_model(output_dir)
    logger.info(f"BPE finished, saved vocab at: {output_dir}")


def _unigram_tokenizer_train(
    data_iterator: Iterable[str] = None,
    train_kwargs: Optional[dict] = None,
    output_dir: str = None, 
    **kwargs
):
    train_kwargs = train_kwargs if train_kwargs is not None else {}
    logger.info("Training UNIGRAM tokenizer starts...")

    _tokenizer = BioSeqBaseUnigramTokenizer()
    _tokenizer.train_from_iterator(
        data_iterator,
        **train_kwargs
    )
    _tokenizer.save_model(output_dir)
    logger.info(f"UNIGRAM finished, saved vocab at: {output_dir}")


# NOTE: Training SPM tokenizer would require a huge memory and time with large dataset,
# it would be better to train SPM tokenizer with large RAM and CPU cores.
def _spm_tokenizer_train(
    train_kwargs: Optional[dict] = None,
    **kwargs
):
    import sentencepiece as spm

    train_kwargs.setdefault("add_dummy_prefix", False) # https://github.com/google/sentencepiece/issues/488

    logger.info(f"Training SPM with starts...")
    # Train parameters, see more details:
    # https://github.com/google/sentencepiece/blob/master/doc/options.md
    spm.SentencePieceTrainer.Train(
        **train_kwargs
    )
    logger.info(f"SPM finished, saved vocab at: {train_kwargs['model_prefix']}.model")


# Define the decorator
def train_tokenizer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):

        total_ds = func(*args, **kwargs)
        if args is None or len(args) == 0:
            output_dir = kwargs.get('output_dir')
        else:
            output_dir = args[0]
        batch_size = kwargs.get('batch_size')

        tokenizer_model = kwargs.get('tokenizer_model', TOKENIZER_MODELS.BPE)
        tokenizer_train_kwargs = kwargs.get('tokenizer_train_kwargs')
        
        if tokenizer_model == TOKENIZER_MODELS.BPE:

            unk_token = tokenizer_train_kwargs.pop('unk_token', SPECIAL_TOKENS.UNK.value)
            tokenizer_train_kwargs.setdefault('length', len(total_ds))
            data_iterator = batch_iterator(
                total_ds, 
                batch_size=batch_size, 
                ds_feature_name=total_ds.column_names[0]
            )
            
            _bpe_tokenizer_train(
                data_iterator=data_iterator, 
                unk_token=unk_token,
                train_kwargs=tokenizer_train_kwargs,
                output_dir=output_dir
            )
        elif tokenizer_model == TOKENIZER_MODELS.UNIGRAM:
            tokenizer_train_kwargs.setdefault('length', len(total_ds))
            data_iterator = batch_iterator(
                total_ds, 
                batch_size=batch_size, 
                ds_feature_name=total_ds.column_names[0]
            )
            _unigram_tokenizer_train(
                data_iterator=data_iterator, 
                train_kwargs=tokenizer_train_kwargs,
                output_dir=output_dir
            )
        elif tokenizer_model == TOKENIZER_MODELS.SPM:
            input_seq = total_ds[total_ds.column_names[0]]
            train_corpus_fname = os.path.join(output_dir, 'spm_input.txt')
            write_txt(train_corpus_fname, input_seq)
            # NOTE: the input for SPM tokenizer training must be a txt file
            tokenizer_train_kwargs.setdefault('input', train_corpus_fname)
            _spm_tokenizer_train(
                train_kwargs = tokenizer_train_kwargs
            )
        else:
            raise ValueError(f"Unknown tokenizer model: {tokenizer_model}")
    return wrapper

def hg_dataset_process(
    input_corpus_names: Union[str, List[str]], 
    input_corpus_ds_key: str, 
    input_corpus_ds_feature: str,
    *,
    max_num_examples: int = 0,  # for downsampling
    chunk_size: int = 20000,
    overlap_step: int = 0,
    batch_size: int = 1000,
    num_proc: Optional[int] = 16,
):
    """concatenating the input HuggingFace datasets, downsampling and chunking the sequence 

    Parameters
    ----------
    input_corpus_names : Union[str, List[str]]
        input dataset names, such as '/path/to/dataset_directory'
    input_corpus_ds_key : str, 
        when the input dataset is DatasetDict object, 
        then specify the key to be used for training tokenizer, by default 'train'.
        - This is for the case that the input dataset contains multiple splits,
        - e.g., it could be 'train', 'validation', 'test'
    input_corpus_ds_feature : str, optional
        the feature name of the input dataset that saves the sequence, by default 'sequence'
    max_num_examples : int, optional
        the max number of examples to be used, by default 0
        - 0: all examples in the dataset will be used,
        - otherwise, a random subset of examples will be used.
    chunk_size : int, optional
        the size of each chunk for long input sequence, by default 20000
    overlap_step : int, optional
        the overlap size between two adjacent chunks, by default 0
    batch_size : int, optional
        the batch size for `dataset.map` when sequence chunking, by default 1000
    num_proc : Optional[int], optional
        the number of processes to be used for chunking the sequence with `dataset.map function`, by default 16

    Returns
    -------
    total_ds : Dataset
        processed dataset with downsampled, chunked sequence
    """
    if isinstance(input_corpus_names, str):
        input_corpus_names = [input_corpus_names]

    for i, i_ds_name in enumerate(tqdm(input_corpus_names, desc="loading hg datasets")):
        check_file_exists(i_ds_name)
        i_ds = load_from_disk(i_ds_name)
        if isinstance(i_ds, DatasetDict):
            i_ds = i_ds[input_corpus_ds_key]
        total_ds = i_ds if i == 0 else concatenate_datasets([total_ds, i_ds]) # interleave_datasets
    
    # 1. down sampling
    total_ds = down_sampling(total_ds, max_num_examples)

    # 2. chunking the sequence
    chunk_func = partial(chunk_sequence, chunk_size=chunk_size, overlap_step=overlap_step)
    total_ds = total_ds.map(
        lambda examples: {"chunked_sequence": chunk_func(examples[input_corpus_ds_feature])}, 
        batched=True,
        batch_size=batch_size,
        num_proc=num_proc, 
        remove_columns=total_ds.column_names
    )
    
    return total_ds

@train_tokenizer
def tokenizer_train(
    input_corpus_names: Union[str, List[str]],
    output_dir: str,
    *,
    input_corpus_ds_key: str = 'train',
    input_corpus_ds_feature: str = 'sequence',
    chunk_size: int = 20000,
    overlap_step: int = 0,
    batch_size: int = 1000,
    max_num_examples: int = 0,  # for downsampling
    num_proc: Optional[int] = 16,
    tokenizer_model:  = TOKENIZER_MODELS.BPE,
    tokenizer_train_kwargs: Optional[dict] = None
):
    """Train tokenizer with the input corpus dataset (in HuggingFace format).

    The input corpus dataset can be chunked and downsampled before training the tokenizer, depending on the input parameters.

    Parameters
    ----------
    output_dir : str
        output directory to save the trained tokenizer
    input_corpus_names : Union[str, List[str]]
        input dataset names, such as '/path/to/dataset_directory'
    input_corpus_ds_key : str, 
        when the input dataset is DatasetDict object, 
        then specify the key to be used for training tokenizer, by default 'train'.
        - This is for the case that the input dataset contains multiple splits,
        - e.g., it could be 'train', 'validation', 'test'
    input_corpus_ds_feature : str, optional
        the feature name of the input dataset that saves the sequence, by default 'sequence'
    chunk_size : int, optional
        the size of each chunk for long input sequence, by default 20000
    overlap_step : int, optional
        the overlap size between two adjacent chunks, by default 0
    batch_size : int, optional
        the batch size for training tokenizer, by default 1000
    max_num_examples : int, optional
        the max number of examples to be used, by default 0
        - 0: all examples in the dataset will be used,
        - otherwise, a random subset of examples will be used.
    num_proc : Optional[int], optional
        the number of processes to be used for chunking the sequence with dataset.map() function, by default None
    tokenizer_model : str, optional
        the tokenizer model to be trained, by default 'BPE'
        -- see the TOKENIZER_MODELS in genomix.utils
    tokenizer_train_kwargs : Optional[dict], optional
        the training parameters for the tokenizer, by default None
        - For BPE tokenizer, it should be (see `BioSeqBaseBPETokenizer.train_from_iterator`, and
          https://huggingface.co/docs/tokenizers/en/api/trainers)
          NOTE: not including `data_iterator` and `length` which will be generated by the function 
          and passed to the tokenizer training function:
            {
                'vocab_size': 5008, 
                'min_frequency': 2, 
                'max_token_length': 16,
                'initial_alphabet': ['A', 'C', 'G', 'T', 'N'],
                'special_tokens': ["<BOS>", "<UNK>", "<EOS>", "<MASK>"],
                'show_progress': True
            }
        - For UNIGRAM tokenizer, it should be (see `BioSeqBaseUnigramTokenizer.train_from_iterator`, and 
            https://huggingface.co/docs/tokenizers/en/api/trainers)
            NOTE: not including `iterator` and `length` which will be generated by the function
            and passed to the tokenizer training function:
            {
                'vocab_size': 5008,
                'special_tokens': ["<BOS>", "<UNK>", "<EOS>", "<MASK>"],
                'initial_alphabet': ['A', 'C', 'G', 'T', 'N'],
                'unk_token': "<UNK>",
                'max_piece_length': 16,
                'show_progress': True
            }
        - For SPM tokenizer, it should be (see `spm.SentencePieceTrainer.Train` from 
            the `sentencepiece` package at https://github.com/google/sentencepiece/blob/master/doc/options.md)
            NOTE: not including `input` which will be generated by the function
            {
                'vocab_size': 5008,
                'model_prefix': 'spm_vocab',
                'model_type': 'unigram', # could be 'bpe', 'unigram', 'char', 'word'
                'character_coverage': 1.0,
                'bos_id': 0,
                'unk_id': 1,
                'eos_id': 2,
                'bos_piece': '<BOS>',
                'unk_piece': '<UNK>',
                'eos_piece': '<EOS>',
                'train_extremely_large_corpus': True,
                'num_threads': 64,
                'num_sub_iterations': 2,
                'max_sentencepiece_length': 16, 
                'max_sentence_length': 20000,
                'add_dummy_prefix': False,
                'num_threads': num_proc,
                'control_symbols':['<MASK>'],
                'user_defined_symbols': ['A', 'C', 'G', 'T', 'N']
            }
    Returns
    -------
    the vocabulary for the trained tokenizer that will be saved in the output directory
    """
    
    assert output_dir is not None, "output_dir is required"

    check_dir_exists(output_dir, create=True)

    total_ds = hg_dataset_process(
        input_corpus_names=input_corpus_names,
        input_corpus_ds_key=input_corpus_ds_key,
        input_corpus_ds_feature=input_corpus_ds_feature,
        max_num_examples=max_num_examples,
        chunk_size=chunk_size,
        overlap_step=overlap_step,
        batch_size=batch_size,
        num_proc=num_proc
    )


    
    
if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO
    )

    output_dir='/home/share/huadjyin/home/baiyong01/projects/genomix/tmp/vocab'
    chunk_size = 20
    num_proc = None
    bpe_train_kwargs = {
        'vocab_size': 20, 
        'min_frequency': 2, 
        'max_token_length': 6,
        'initial_alphabet': INITIAL_ALPHABETS,
        'special_tokens': SPECIAL_TOKENS.values(),
        'show_progress': True
    }
    unigram_train_kwargs = {
        'vocab_size': 20,
        'special_tokens': SPECIAL_TOKENS.values(),
        'initial_alphabet': INITIAL_ALPHABETS,
        'unk_token': SPECIAL_TOKENS.UNK.value,
        'max_piece_length': 6,
        'show_progress': True
    }
    spm_train_kwargs = {
        'vocab_size': 20,
        'model_prefix': os.path.join(output_dir, 'spm_vocab'),
        'bos_id': 0,
        'unk_id': 1,
        'eos_id': 2,
        'bos_piece': SPECIAL_TOKENS.BOS.value,
        'unk_piece': SPECIAL_TOKENS.UNK.value,
        'eos_piece': SPECIAL_TOKENS.EOS.value,
        'user_defined_symbols':[SPECIAL_TOKENS.MASK.value],
        'train_extremely_large_corpus': True,
        'num_sub_iterations': 2,
        'max_sentencepiece_length': 6, 
        'max_sentence_length': chunk_size,
        'add_dummy_prefix': False,
        'num_threads': 2 if num_proc is None else num_proc,
        'model_type': 'unigram', # could be 'bpe', 'unigram', 'char', 'word'
        'character_coverage': 1.0,
    }
    tokenizer_train(
        output_dir=output_dir,
        input_corpus_names='/home/share/huadjyin/home/baiyong01/projects/genomix/tmp/testdata',
        input_corpus_ds_key='train',
        input_corpus_ds_feature='sequence',
        chunk_size=chunk_size,
        overlap_step=2,
        batch_size=5,
        max_num_examples=0,  # for downsampling
        num_proc=num_proc, 
        tokenizer_model=TOKENIZER_MODELS.BPE,
        tokenizer_train_kwargs=bpe_train_kwargs
    )

