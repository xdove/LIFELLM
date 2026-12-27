#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
@File    :      dataset_gen.py
@Time    :      2024/02/21 09:03:51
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

'''

import os
from datasets import load_dataset, config


if __name__ == "__main__":

    root_dir = r"/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm"

    chunk_len = 20000 # None
    overlap = 200 # 0
    # NOTE: chunk_len and overlap are only used for training tokenier when generating vocabulary, not for splitting the long sequence into small pieces.
    # - In our experiments, we set chunk_len to 20000 and overlap to 200 when training our tokenizer. 
    # - However, we use the whole sequence when training our causal language model, rather than splitting the long sequence into small pieces.
    # - When chunk_len is set to None, then overlap is not used.


    # CHM13 T2T genome    
    data_file = {"seq": os.path.join(root_dir, r"/data/T2T/ncbi_dataset/data/GCF_009914755.1/GCF_009914755.1_T2T-CHM13v2.0_genomic.fna")}
    dataset_chm13_t2t = load_dataset(
        os.path.join(root_dir, '/datasets/_dataset_t2t.py'), 
        name="CHM13_T2T",  
        trust_remote_code=True, 
        chunk_len=chunk_len, 
        overlap=overlap, # this value is for tokenization 
        data_files = data_file,
        num_proc=10,
        # cache_dir='/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets'
    )
    print(dataset_chm13_t2t)
    # NOTE: the following code will save the whole sequence without splitting it into small pieces. And the chunk_len should be set to None and overlap is set to 0. 
    # dataset_chm13_t2t.save_to_disk(os.path.join(root_dir,'datasets/raw_dataset_chm13_t2t'))
    
    dataset_chm13_t2t.save_to_disk(os.path.join(root_dir, f'/datasets/raw_dataset_chm13_t2t_{chunk_len}_{overlap}'))
    dataset_chm13_t2t.cleanup_cache_files()

    # # CRGD T2T
    # data_file = {"seq": r"/home/share/huadjyin/home/baiyong01/projects/biomlm/data/CRGD_T2T/CN1_combine.v0.8.fasta.gz"}
    # dataset_crgd_t2t = load_dataset(
    #     '/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets/_dataset_crgd_t2t.py',
    #     name="CRGD_T2T",                            
    #     trust_remote_code=True, 
    #     chunk_len=chunk_len, 
    #     overlap=overlap, # this value is for tokenization 
    #     data_files = data_file,
    #     num_proc=10,
    # )
    # print(dataset_crgd_t2t)
    # # dataset_crgd_t2t.save_to_disk(f'/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets/raw_dataset_crgd_t2t') 
    # dataset_crgd_t2t.save_to_disk(f'/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets/raw_dataset_crgd_t2t_{chunk_len}_{overlap}')
    # dataset_crgd_t2t.cleanup_cache_files()
    
    
    # # multi-species genome
    # data_file = {"seq": r"/home/share/huadjyin/home/baiyong01/projects/biomlm/data/multi_species_genomes/update_urls.csv"}
    # data_dir = r"/home/share/huadjyin/home/baiyong01/projects/biomlm/data/multi_species_genomes/original_urls_data"
    # dataset_multi = load_dataset('/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets/_dataset_multi.py', 
    #                        trust_remote_code=True, 
    #                        chunk_len=chunk_len, 
    #                        overlap=overlap,
    #                        data_files = data_file,
    #                        data_dir=data_dir,
    #                        num_proc=20
    #                        # cache_dir='/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets'
    #                        )
    # print(dataset_multi)
    # # dataset_multi.save_to_disk(f'/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets/raw_dataset_multi') 
    # dataset_multi.save_to_disk(f'/home/share/huadjyin/home/baiyong01/projects/biomlm/biomlm/datasets/raw_dataset_multi_{chunk_len}_{overlap}') 
    # dataset_multi.cleanup_cache_files()

    
    # # TODO 1KG genome


    print(">>>>>>>>>>DONE")
    
    

