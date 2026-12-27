#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :      _dataset_che13_t2t.py
@Time    :      2024/02/20 10:33:53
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

@Desc    :      dataset script for the t2t genome dataset.

Script templates from:
https://github.com/huggingface/datasets/blob/main/templates/new_dataset_script.py

Adapted from:
https://huggingface.co/datasets/InstaDeepAI/human_reference_genome/blob/main/human_reference_genome.py

"""
import os
from typing import List, Optional
import datasets
from Bio import SeqIO
import re 


# Find for instance the citation on arxiv or on the dataset repo/website
_CITATION = """\
@article{nurk2022complete,
title={The complete sequence of a human genome},
author={Nurk, Sergey and Koren, Sergey and Rhie, Arang and others},
journal={Science},
volume={376},
number={6588},
pages={44--53},
year={2022},
publisher={American Association for the Advancement of Science}
}
"""

# Description of the dataset
_DESCRIPTION = """\
Human sample from CHM13htert cell line from Homo sapiens.

This project contains the sequence of a well characterized haploid cell line 
(CHM13htert) derived from a hydatidiform mole. The lack of allelic variation 
in the haploid sequence allows for unambiguous resolution of haplotype and 
segmental duplication. Sequence from this project will be used to increase 
the continuity of the human reference sequence.

Default configuration "20000" and "200" yields chunks of 20kbp with 200bp overlap. The chunks of DNA are cleaned and processed so that
they can only contain the letters A, T, C, G and N.
"""

# Official homepage for the dataset
_HOMEPAGE = "https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_009914755.1/"

# The licence for the dataset here if you can find it
_LICENSE = "https://www.ncbi.nlm.nih.gov/home/about/policies/"

# The link to the official dataset URLs here unless the file having not downloaded and saved locally.
_URLS = {
    f"seq_info": "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/009/914/755/GCF_009914755.1_T2T-CHM13v2.0/GCF_009914755.1_T2T-CHM13v2.0_genomic.fna.gz"
}


def filter_func(char: str) -> str:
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


def clean_sequence(seq: str) -> str:
    """
    Process a chunk of DNA to have all letters in upper and restricted to
    A, T, C, G and N.

    Parameters
    ----------
    seq : str
        input DNA sequence. 

    Returns
    -------
    str
        output DNA sequence after being filtered and cleaned.
    """

    seq = seq.upper()
    seq = map(filter_func, seq)
    seq = ''.join(list(seq))
    return seq


def is_belong(split: str, chr: str) -> bool:
    """
    Use to associate split and chromosome when looping over fasta file.

    Parameters
    ----------
    split : str
        split indicator. values should be in `train`, `test` or `validation`
    chr : str
        chromosome ID in {'1', '2', ..., '22', 'X', 'Y'}

    Returns
    -------
    bool
        whether continue or not for the given `split`.

    """

    tst_chr = '22'
    trn_chrs = set(str(i) for i in range(1, 22))
    trn_chrs.update({'X', 'Y'})

    if split == 'test' and chr == tst_chr:
        return True
    elif split == 'train' and chr in trn_chrs:
        return True
    else:
        return False
    

class T2TGenomeConfig(datasets.BuilderConfig):
    """
    BuilderConfig for the Human Reference Genome.
    """

    def __init__(
            self, 
            *args, 
            chunk_len: Optional[int]=20000, 
            overlap: int=200, 
            **kwargs
    ):
        """_summary_

        Parameters
        ----------
        chunk_len : int | None
            Chunk length in default value of 20000, 
        overlap: int
            chunk instance overlap on each side in default value of 200.
            e.g., 
            |-------------------------------|
                                      overlap
                                     |-------------------------------|
                                                  chunk_len    overlap
                                                              |-------------------------------|
        """

        VERSION = datasets.Version("1.0.0")
        DESC = """
        T2T genome data, filtered and split into chunks of consecutive
        nucleotides. The test set corresponds to chromosome 22, the validation set to
        chromosome 21 and all other chromosomes are used for training.
        """

        # _name = f"{chunk_len // 1000}kbp" if isinstance(chunk_len, int) else "complete_seq"
        super().__init__(
            *args,
            # name = _name,
            version=VERSION,
            description=DESC,
            **kwargs,
        )
        self.chunk_len = chunk_len
        self.overlap = overlap
    

class T2TGenomeDataset(datasets.GeneratorBasedBuilder):
    """
    T2T genome data, filtered and split into chunks of consecutive
    nucleotides. The test set corresponds to chromosome 22, the validation set to
    chromosome 21 and all other chromosomes are used for training.
    """

    BUILDER_CONFIG_CLASS = T2TGenomeConfig

    def _info(self):
        # Specifies the datasets.DatasetInfo object which contains informations and typings for the dataset
        features = datasets.Features(
            {
                "sequence": datasets.Value("string"),
                "chromosome": datasets.Value("string"),
                "start_pos": datasets.Value("int32"),
                "end_pos": datasets.Value("int32"),
            }
        )

        return datasets.DatasetInfo(
            # This is the description that will appear on the datasets page.
            description=_DESCRIPTION,
            # This defines the different columns of the dataset and their types
            features=features,  
            # Homepage of the dataset for documentation
            homepage=_HOMEPAGE,
            # License for the dataset if available
            license=_LICENSE,
            # Citation for the dataset
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager: datasets.DownloadManager) -> List[datasets.SplitGenerator]:
        
        # specify the raw data paths
        data_files_ = self.config.data_files["seq"] # self.config.data_files is a dict, and data_files is a list.
    
        if data_files_ is None:
            if self.config.data_dir is None:
                # TODO: need to further implement 
            
                # dl_manager is a datasets.download.DownloadManager that can be used to download and extract URLS
                # It can accept any type or nested list/dict and will give back the same structure with the url replaced with path to local files.
                # By default the archives will be extracted and a path to a cached folder where they are extracted is returned instead of the archive
                urls = _URLS["seq"]
                data_files = dl_manager.download_and_extract(urls)
            else:
                data_files = dl_manager.extract(os.listdir(self.config.data_dir))

        else:
            data_files = dl_manager.extract(data_files_)

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "filepath": data_files,
                    "split": "train",
                    "chunk_len": self.config.chunk_len,
                    "overlap": self.config.overlap,
                },
            ),
            # datasets.SplitGenerator(
            #     name=datasets.Split.VALIDATION,
            #     # These kwargs will be passed to _generate_examples
            #     gen_kwargs={
            #         "filepath": data_files,
            #         "split": "validation",
            #         "chunk_len": self.config.chunk_len,
            #         "overlap": self.config.overlap,
            #     },
            # ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "filepath": data_files,
                    "split": "test",
                    "chunk_len": self.config.chunk_len,
                    "overlap": self.config.overlap,
                },
            ),
        ]

    # method parameters are unpacked from `gen_kwargs` as given in `_split_generators`
    def _generate_examples(self, filepath, split, chunk_len, overlap):

        for i_file in filepath:
            with open(i_file, 'rt') as f:
                fasta_sequences = SeqIO.parse(f, 'fasta')
                # regex to filter lines of interest in the FASTA
                # >NC_060925.1 Homo sapiens isolate CHM13 chromosome 1, alternate assembly T2T-CHM13v2.0
                # CACCCtaaaccctaacccctaaccctaaccctaaccctaaccctaaccctaacccctaaaccctaaccctaaccctaacc
                # ctaaccctaaccctaaccctaaccctaaccctaaccctaaccctaac...
                prog = re.compile(r"NC_\d*.\d* Homo sapiens isolate CHM13 chromosome (\d*|\w), alternate assembly T2T-CHM13v2.0")

                key = 0
                for record in fasta_sequences:
                    # parse descriptions in the fasta file
                    sequence, description = str(record.seq), record.description
                    regex_match = prog.match(description)

                    if regex_match is not None:

                        # get chromosome
                        chromosome = regex_match[1]
                        if is_belong(split=split, chr=chromosome):
                            # clean chromosome sequence
                            sequence = clean_sequence(sequence)
                            seq_length = len(sequence)

                            if isinstance(chunk_len, int): 
                                # split into chunks using sliding window
                                step_size = chunk_len - overlap
                                num_chunks = (seq_length - chunk_len) // step_size + 1

                                # chunked total length
                                _total_length = step_size * num_chunks + overlap

                                sequence = sequence[:_total_length]
                                seq_length = len(sequence)

                                for i in range(num_chunks):
                                    # get chunk
                                    start_pos = i * step_size
                                    end_pos = min(seq_length, start_pos + chunk_len)
                                    chunk_sequence = sequence[start_pos:end_pos]

                                    # yield chunk
                                    yield key, {
                                        'sequence': chunk_sequence,
                                        'chromosome': chromosome,
                                        'start_pos': start_pos,
                                        'end_pos': end_pos
                                    }
                                    key += 1
                            else:
                                # yield whole chomosome sequence
                                yield key, {
                                    'sequence': sequence,
                                    'chromosome': chromosome,
                                    'start_pos': 0,
                                    'end_pos': seq_length
                                    }
                                key += 1
                            
