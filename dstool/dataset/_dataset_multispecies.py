#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :      _dataset_multispecies.py
@Time    :      2024/02/21 11:03:43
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

@Desc    :      dataset script for the multi-species genomes dataset. This dataset contains the genomes
                from 850 different species.

Script templates from:
https://github.com/huggingface/datasets/blob/main/templates/new_dataset_script.py


Adapted from:
https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes/blob/main/multi_species_genomes.py

"""

import os
from typing import List, Optional
import datasets
from Bio import SeqIO
import pandas as pd

# Find for instance the citation on arxiv or on the dataset repo/website
_CITATION = """\
@article{o2016reference,
  title={Reference sequence (RefSeq) database at NCBI: current status, taxonomic expansion, and functional annotation},
  author={O'Leary, Nuala A and Wright, Mathew W and Brister, J Rodney and Ciufo, Stacy and Haddad, Diana and McVeigh, Rich and Rajput, Bhanu and Robbertse, Barbara and Smith-White, Brian and Ako-Adjei, Danso and others},
  journal={Nucleic acids research},
  volume={44},
  number={D1},
  pages={D733--D745},
  year={2016},
  publisher={Oxford University Press}
}
"""

# You can copy an official description
_DESCRIPTION = """\
Dataset made of diverse genomes available on NCBI and coming from ~850 different species. 
Test and validation are made of 50 species each. The rest of the genomes are used for training.

Default configuration "20000" and "200" yields chunks of 20kbp with 200bp overlap. The chunks of DNA are cleaned and processed so that
they can only contain the letters A, T, C, G and N.
"""

_HOMEPAGE = "https://www.ncbi.nlm.nih.gov/"

_LICENSE = "https://www.ncbi.nlm.nih.gov/home/about/policies/"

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


class MultiSpeciesGenomeConfig(datasets.BuilderConfig):
    """
    BuilderConfig for the multi-species Genome.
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
        chunk_len : int None
            Chunk length in default value of 20000.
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
        Dataset made of diverse genomes available on NCBI and coming from ~850 different species, 
        filtered and split into chunks of consecutive nucleotides. Test and validation are made of 
        50 species each. The rest of the genomes are used for training.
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


class MultiSpeciesGenomeDataset(datasets.GeneratorBasedBuilder):
    """
    Genomes from 850 species, filtered and split into chunks of consecutive
    nucleotides. 50 genomes are taken for test, 50 for validation and 800
    for training.
    """

    BUILDER_CONFIG_CLASS = MultiSpeciesGenomeConfig

    def _info(self):
        # Specifies the datasets.DatasetInfo object which contains informations and typings for the dataset
        features = datasets.Features(
            {
                "sequence": datasets.Value("string"),
                "start_pos": datasets.Value("int32"),
                "end_pos": datasets.Value("int32"),
                "description": datasets.Value("string"),
                'species': datasets.Value("string"),
                'fna_url': datasets.Value("string"),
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

        data_files = self.config.data_files['seq']
        if data_files is None:
            raise FileNotFoundError('Please provide the file containing urls for downloading multi-species genomes.')
        data_files = data_files[0]

        # config data_dir contains the downloaded .fna.gz files
        downloaded_dir = self.config.data_dir
        
        urls_pd = pd.read_csv(data_files)
        species  = urls_pd['species'].tolist()
        urls = urls_pd['updated_url'].tolist()

        tst_urls = urls[:50]
        tst_species = species[:50]

        trn_urls = urls[50:]
        trn_species = species[50:]

        # if os.listdir(downloaded_dir) is None: # have not yet downloaded data into downloaded_dir.
        #     trn_files = dl_manager.download_and_extract(trn_urls)
        #     tst_files = dl_manager.download_and_extract(tst_urls)
        # else:
        #     # # just extract the genome data from locally downloaded .fna.gz files
        #     # trn_files = []
        #     # for i_file in [os.path.join(downloaded_dir, url.split('/')[-1]) for url in trn_urls]:
        #     #     print(f"exrtract train file: {i_file}")
        #     #     trn_files.extend(dl_manager.extract(i_file))
        #     trn_files = dl_manager.extract([os.path.join(downloaded_dir, url.split('/')[-1]) for url in trn_urls])

        #     # tst_files = []
        #     # for i_file in [os.path.join(downloaded_dir, url.split('/')[-1]) for url in tst_urls]:
        #     #     print(f"exrtract test file: {i_file}")
        #     #     tst_files.extend(dl_manager.extract(i_file))
        #     tst_files = dl_manager.extract([os.path.join(downloaded_dir, url.split('/')[-1]) for url in tst_urls])
        
        # NOTE we have already downloaded the data and saved in downloaded_dir. 
        trn_files = dl_manager.extract([os.path.join(downloaded_dir, url.split('/')[-1]) for url in trn_urls])
        tst_files = dl_manager.extract([os.path.join(downloaded_dir, url.split('/')[-1]) for url in tst_urls])
        
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "files": trn_files,
                    "urls": trn_urls,
                    "species": trn_species,
                    "chunk_len": self.config.chunk_len,
                    "overlap": self.config.overlap,
                },
            ),
            # datasets.SplitGenerator(
            #     name=datasets.Split.VALIDATION,
            #     # These kwargs will be passed to _generate_examples
            #     gen_kwargs={
            #         "files": val_files,
            #         "urls": val_urls,
            #         "species": val_species,
            #         "chunk_len": self.config.chunk_len,
            #         "overlap": self.config.overlap,
            #     },
            # ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "files": tst_files,
                    "urls": tst_urls,
                    "species": tst_species,
                    "chunk_len": self.config.chunk_len,
                    "overlap": self.config.overlap,
                },
            ),
        ]
    
    # method parameters are unpacked from `gen_kwargs` as given in `_split_generators`
    def _generate_examples(self, files, urls, species, chunk_len, overlap):
        key = 0

        for n_file in range(len(files)):
            file = files[n_file]

            if self.config.data_dir is None:
                # downloaded file
                url = file.split('::')[-1]
            else:
                url = urls[n_file]
            
            n_species = species[n_file]

            with open(file, 'rt') as f:
                fasta_sequences = SeqIO.parse(f, 'fasta')
                for record in fasta_sequences:
                    # parse descriptions in the fasta file
                    sequence, description = str(record.seq), record.description

                    # clean chromosome sequence
                    sequence = clean_sequence(sequence)
                    seq_length = len(sequence)

                    if isinstance(chunk_len, int):
                        # split into chunks using sliding window
                        step_size = chunk_len - overlap
                        num_chunks = (seq_length - chunk_len) // step_size + 1
                        if num_chunks < 1:
                            continue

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
                                'start_pos': start_pos,
                                'end_pos': end_pos,
                                'species': n_species,
                                'fna_url': url,
                                'description': description,
                            }
                            key += 1
                    else:
                        # yield yield whole chomosome sequence
                        yield key, {
                            'sequence': sequence,
                            'start_pos': 0,
                            'end_pos': seq_length,
                            'species': n_species,
                            'fna_url': url,
                            'description': description,
                        }
                        key += 1

