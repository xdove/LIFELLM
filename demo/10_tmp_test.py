#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		10_tmp_test.py
@Time    :   	2025/01/10 08:42:15
@Author  :   	Yong Bai
@Contact :   	baiyong at genomics.cn
@License :   	(C)Copyright 2023-2025, Yong Bai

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

import logging
import sys
import os
import dask.dataframe as dd
import pandas as pd
import numpy as np

import multiprocessing as mp

logger = logging.getLogger(__name__)

class ScopenResult:
    def __init__(
            self, 
            scopen_result_path,
            num_proc=4
        ):

        self.scopen_result = self._load_scopen_result(scopen_result_path)
        self.pd_col_ls = self.scopen_result.columns.tolist()
        
        self.sample_ids = self._get_sample_ids()
        self.num_proc = num_proc

    def _load_scopen_result(self, scopen_result_path):
        return dd.read_csv(
            scopen_result_path,
            sep='\t',
            assume_missing=True,  # 处理遺失值
            blocksize="64MB",     # 分块读取大小
            sample=2048 * 1024
        )#.set_index('Unnamed: 0')

    def _get_sample_ids(self):
        # get unique sample ids
        # 20230202-ATAC-E-B21133356716-B-1_BC00164_N02 -> E-B21133356716
        sample_ids = set([x.split('-')[2] + '-' + x.split('-')[3] for x in self.pd_col_ls])
        logger.info(f"total samples: {len(sample_ids)}, sample ids are: \n{sample_ids}")
        return sample_ids
    
    def get_result_for_sample_id(self, sample_id):
        logger.info(f"processing sample_id: {sample_id}...")
        sub_columns = [x for x in self.pd_col_ls if sample_id in x]
        sub_result = self.scopen_result[sub_columns].sum(axis=1,numeric_only=True)
        return sub_result
    
    def aggregated_result(self):
        # NOTE multi-processing may lead to memory leakage, so we use loop instead
        re_pd = None
        for i, sample_id in enumerate(self.sample_ids):
            logger.info(f"{i+1}/{len(self.sample_ids)}: get data for sample_id: {sample_id}...")
            sub_result = self.get_result_for_sample_id(sample_id)
            if i == 0:
                re_pd = sub_result.compute().to_frame(name=sample_id)
            else:
                re_pd = pd.concat([re_pd, sub_result.compute().to_frame(name=sample_id)], axis=1, join='inner')
        return re_pd


def main():
    # 载入 scopen_result 数据
    scopen_result_path = '/home/share/huadjyin/home/weiyilin/project/cima_review/scopen_result/cMono_CD14_0.1_modified.txt'

    scopen_result = ScopenResult(scopen_result_path)
    re = scopen_result.aggregated_result()
    re.to_csv('test.csv', sep='\t')
    

if __name__ == '__main__':

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO
    )
    main()
