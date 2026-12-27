#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		extract_seqence.py
@Time    :   	2024/12/15 14:56:34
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

@Desc    :   	 None

"""
import os
from pathlib import Path
import shutil
from typing import Optional
from Bio import SeqIO
import re 
import multiprocessing as mp
import logging

from datasets.utils.extract import ExtractManager
from datasets.utils.file_utils import relative_to_absolute_path

logger = logging.getLogger(__name__)

LOCAL_BASE_KNOWN_EXTENSIONS = [
    "txt",
    "csv",
    "json",
    "jsonl",
    "tsv",
    "conll",
    "conllu",
    "orig",
    "parquet",
    "pkl",
    "pickle",
    "rel",
    "xml",
    "arrow",
    "fasta",
    "fna",
    "fa",
    "fastq",
    "fq",
    "int",
]

def extract_seq_from_fasta(
    fasta_file: str,
    output_path: str,
    output_file_base_name: str = None,
    enable_reverse_complement: bool = False,
    num_proc = 16,
    min_seq_len = 1024,
    re_partten_str = r"cluster_(\d*|\w)_contig_(\d*|\w)",
    test_chr: str = ['22'],
    cache_dir: Optional[str] = None,
):
    """_summary_

    Parameters
    ----------
    fasta_file : str
        input fasta file path.
    output_path : str
        output path to save the extracted sequences.
    output_file_base_name : str, optional
        the base name of the output file, by default None
    enable_reverse_complement : bool, optional
        whether to enable reverse complement, by default False
    num_proc : int, optional
        the number of processes to use, by default 16
    min_seq_len: int, optional
        the minimum length of the sequence to be extracted, by default 1024
    re_partten_str: regexp, optional
        the regular expression pattern to match the fasta description, by default r"cluster_(\d*|\w)_contig_(\d*|\w)"
        - chm13 t2t fasta: r"NC_\d*.\d* Homo sapiens isolate \w*\d* chromosome (\d*|\w), alternate assembly T2T-CHM13v2.0"
        - crgd t2t : r"chr(\d*|\w)"
        - 1kg: r"cluster(\d*|\w)_contig_\d*|\w"
        - multispecies: None

    test_chr: the chromosome ids used for test set
        - if None, then whole data used for train set
    
    cache_dir:
        cache dir for the extracted file
        - if None, then the cache dir is EXTRACTED_DATASETS_PATH. see datasets.config

    Returns
    -------
    _type_
        _description_
    """
    
    # extract
    if _get_path_extension(fasta_file) not in LOCAL_BASE_KNOWN_EXTENSIONS:
        extracted_fname = ExtractManager(cache_dir=cache_dir).extract(
            fasta_file, force_extract=True
        )
        f_name = relative_to_absolute_path(extracted_fname)
        logger.info(f"extracted the compressed input file and cached at: {f_name}")
    else:
        f_name = fasta_file
        logger.info(f"no need to extract the input file: {f_name}")

    output_file_base_name = Path(f_name).stem if output_file_base_name is None else output_file_base_name

    fasta_sequences = SeqIO.parse(f_name, 'fasta')
    
    logger.info(f">>>start extracting sequences from the fasta file: {f_name}")
    with mp.Pool(processes=num_proc) as pool:
        results = pool.starmap(
            _parse_seq, 
            [(record, re_partten_str, enable_reverse_complement) for record in fasta_sequences]
        ) 
    if test_chr is not None and len(test_chr)>0:
        test_output_fname = os.path.join(output_path, f"{output_file_base_name}_TEST.txt")
        if os.path.exists(test_output_fname):
            logger.info(f"remove the existing test file: {test_output_fname}")
            os.remove(test_output_fname)
        f_test = open(test_output_fname, 'a+')

    train_output_fname = os.path.join(output_path, f"{output_file_base_name}_TRAIN.txt")
    if os.path.exists(train_output_fname):
        logger.info(f"remove the existing train file: {train_output_fname}")
        os.remove(train_output_fname)
    f_train = open(train_output_fname, 'a+')

    for chr_id, seq, rc_seq in results:
        if len(seq) < min_seq_len:
            continue
        if test_chr is not None and chr_id in test_chr:
            f_test.write(f"{seq}\n")
            if rc_seq is not None:
                f_test.write(f"{rc_seq}\n")
        else:
            f_train.write(f"{seq}\n")
            if rc_seq is not None:
                f_train.write(f"{rc_seq}\n")

    f_test.close()
    f_train.close()

    if os.path.exists(f_name):
        logger.info(f"remove the cached extracted file: {f_name}")
        shutil.rmtree(f_name, ignore_errors=True)
        
    logger.info(f"extracted {len(results)} sequences and saved at: {output_path}")

# copied from datasets.utils.file_utils
def _get_path_extension(path: str) -> str:
    # Get extension: CN1_combine.v0.8.fasta.gz -> gz
    extension = path.split(".")[-1]
    # Remove query params ("dl=1", "raw=true"): gz?dl=1 -> gz
    # Remove shards infos (".txt_1", ".txt-00000-of-00100"): txt_1 -> txt
    for symb in "?-_":
        extension = extension.split(symb)[0]
    return extension
    
def _parse_seq(record, re_partten_str, enable_reverse_complement):
    """Parse a sequence record from a fasta file.

    """
    sequence, description = str(record.seq), record.description
    # CHM13 t2t fasta description:
    # NC_060946.1 Homo sapiens isolate CHM13 chromosome 22, alternate assembly T2T-CHM13v2.0
    # NC_060947.1 Homo sapiens isolate CHM13 chromosome X, alternate assembly T2T-CHM13v2.0
    # NC_060948.1 Homo sapiens isolate NA24385 chromosome Y, alternate assembly T2T-CHM13v2.0
    clean_seq = _clean_sequence(sequence)
    
    if re_partten_str is not None:
        prog = re.compile(re_partten_str)
        regex_match = prog.match(description)
        chr_id = regex_match[1]
    else:
        logger.warning(f"set chr_id=NA as we are unable to get chr id from {description}")
        chr_id = 'NA'

    if enable_reverse_complement:
        c_seq = map(lambda x: {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'N': 'N'}[x], clean_seq)
        return chr_id, ''.join(clean_seq), ''.join(list(reversed(list(c_seq))))
    else:
        return chr_id, ''.join(clean_seq), None


def _filter_func(char: str) -> str:
    """
    Transforms any letter different from a base nucleotide into an 'N'.

    Parameters
    ----------
    char : str
        input char in upper.

    Returns
    -------
    str
        output char after being transformed.
    """

    if char in {'A', 'T', 'C', 'G'}:
        return char
    else:
        return 'N'


def _clean_sequence(seq: str) -> str:
    """
    Process a chunk of DNA to have all letters in upper and restricted to
    A, T, C, G and N.

    Parameters
    ----------
    seq : str
        input DNA sequence. 

    Returns
    -------
    list
        output DNA sequence after being filtered and cleaned
    """

    seq = seq.upper()
    seq = map(_filter_func, seq)
    return list(seq)
