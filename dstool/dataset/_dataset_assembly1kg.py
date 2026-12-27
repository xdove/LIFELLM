#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :      _dataset_assembly1kg.py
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

from typing import List, Optional
import datasets
from Bio import SeqIO
import re 


# Find for instance the citation on arxiv or on the dataset repo/website
_CITATION = """
Yang, C., Zhou, Y., Song, Y., Wu, D., Zeng, Y., Nie, L., ... & Zhang, G. (2023). The complete and fully-phased diploid genome of a male Han Chinese. Cell Research, 1-17.
"""

# Description of the dataset
_DESCRIPTION = """\
THE COMPLETE AND FULLY-PHASED DIPLOID GENOME OF A MALE HAN CHINESE WILL ACCELERATE THE HUMAN GENOMICS RESEARCH 
AND PROVIDE US A MORE COMPLETE OVERVIEW OF GLOBAL HUMAN GENOMIC DIVERSITY IN NEAR FUTURE.
"""

# Official homepage for the dataset
_HOMEPAGE = "https://www.internationalgenome.org/data-portal/data-collection/hgsvc2"

# The licence for the dataset here if you can find it
_LICENSE = "https://www.internationalgenome.org/data-portal/data-collection/hgsvc2"

# The link to the official dataset URLs here unless the file having not downloaded and saved locally.
_URLS = {
    f"seq_info": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/HGSVC2/release/v1.0/assemblies/"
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

    val_chr = '21'
    tst_chr = '22'
    trn_chrs = set(str(i) for i in range(1, 21))
    trn_chrs.update({'X', 'Y'})

    if split == 'validation' and chr == val_chr:
        return True
    elif split == 'test' and chr == tst_chr:
        return True
    elif split == 'train' and chr in trn_chrs:
        return True
    else:
        return False
    

class Assembly1KGGenomeConfig(datasets.BuilderConfig):
    """
    BuilderConfig for the Human Reference Genome.
    """

    def __init__(
            self, 
            *args, 
            chunk_len: Optional[int]=20000, 
            overlap: int=200, 
            data_name: Optional[str]=None, 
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
            In this case, the length of the chunked sequence is 20400 = 20000 + 2 * 200
        """

        VERSION = datasets.Version("1.0.0")
        DESC = """
        T2T genome data, filtered and split into chunks of consecutive
        nucleotides. The test set corresponds to chromosome 22, the validation set to
        chromosome 21 and all other chromosomes are used for training.
        """

        _name = f"{chunk_len // 1000}kbp" if isinstance(chunk_len, int) else "complete_seq"
        super().__init__(
            *args,
            name = _name,
            version=VERSION,
            description=DESC,
            **kwargs,
        )
        self.chunk_len = chunk_len
        self.overlap = overlap
    

class Assembly1KGGenomeDataset(datasets.GeneratorBasedBuilder):
    """
    T2T genome data, filtered and split into chunks of consecutive
    nucleotides. The test set corresponds to chromosome 22, the validation set to
    chromosome 21 and all other chromosomes are used for training.
    """

    BUILDER_CONFIG_CLASS = Assembly1KGGenomeConfig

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
        
        data_files = self.config.data_files["seq_info"] # self.config.data_files is a dict, and data_files is a list.
        if data_files is None:
            urls = _URLS["seq_info"]
            data_files = dl_manager.download_and_extract(urls)
        # data_files = data_files[0]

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
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "filepath": data_files,
                    "split": "validation",
                    "chunk_len": self.config.chunk_len,
                    "overlap": self.config.overlap,
                },
            ),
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

        for i_filename in filepath:
            with open(i_filename, 'rt') as f:
                fasta_sequences = SeqIO.parse(f, 'fasta')
                # regex to filter lines of interest in the FASTA
                # v12_HG00096_hgsvc_pbsq2-clr_1000-flye.h1-un.arrow-p1.fasta
                # >cluster1_contig_11
                # ctttttcttttcagttattgcttgcttaatatgggtgttcttttggagatgaaatggggt
                # aattgtgtcggttatggggttattttctgggttgtatgggcatgttgttgggttctgttt...
                #
                # v12_HG00096_hgsvc_pbsq2-clr_1000-flye.h2-un.arrow-p1.fasta
                # >cluster1_contig_12
                # AATGAATTGATTTTACTTTTCATCAGCACAACTGTTGACTAATACCAAAGTTAGCTAGAA
                # GGCTATGATTTTTATATTTATAGAATGGCAGGGGCAGCATTCAGATAATACATCATAGTA
                prog = re.compile(r"cluster(\d*|\w)_contig_\d*|\w")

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
                            
