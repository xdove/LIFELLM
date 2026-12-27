#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		ctoi.py
@Time    :   	2025/01/10 14:49:44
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

@Desc    :   	 convert char to int

"""

from typing import List, Optional, Union
import os
import logging
import multiprocessing as mp
import concurrent.futures
from .constants import INITIAL_ALPHABETS

logger = logging.getLogger(__name__)


def _get_int_for_char(char: str) -> int:
    """
    convert char to int
    """
    char_to_int = {ch: i for i, ch in enumerate(INITIAL_ALPHABETS)}

    return char_to_int[char]

def _convert_str_to_int(fname: str):
    """
    convert char to int
    """
    out_fname = fname +'.int'
    with open(fname, 'r') as fin, open(out_fname, 'w') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            int_list = list(map(_get_int_for_char, list(line)))
            str_list = [str(x) for x in int_list]
            fout.write(','.join(str_list)+'\n')
    
    return out_fname

def _convert_str_to_int_v2(file_name: str, start_line: int, num_lines: int, total_lines: int, out_fname: str):
    
    with open(file_name, "rt", encoding="utf-8") as f:
        for current_line, line in enumerate(f):
            if current_line >= start_line and current_line < start_line + num_lines:
                logger.info(f"processing line {current_line + 1}/{total_lines}")
                line = line.strip()
                if not line:
                    continue
                int_list = list(map(_get_int_for_char, list(line)))
                str_list = [str(x) for x in int_list]
                with open(out_fname, 'a+') as fout:
                    fout.write(','.join(str_list)+'\n')
            elif current_line >= start_line + num_lines:
                break
    

def convert_to_int_v2(
        fnames: Union[str,List[str]],
        num_proc = 8,
        batch_size: int=2,
        remove_existing_output_files: bool = True,
    ) :
    """
    convert char to int

    NOTE: this function can not guarantee the order of the output lines.
    """
    if isinstance(fnames, str):
        fnames = [fnames]

    for fname in fnames:
        out_fname = fname +'.int'

        if remove_existing_output_files and os.path.exists(out_fname):
            os.remove(out_fname)

        logger.info(f"converting {fname}...")
        with open(fname, "rt", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
        # Create chunks based on line numbers
        if total_lines < batch_size:
            logger.info(f"total lines {total_lines} less than batch size {batch_size}, force to use one {total_lines} batch size")
            batch_size = total_lines
        batchs = [(fname, i, batch_size, total_lines, out_fname) for i in range(0, total_lines, batch_size)]

        with mp.Pool(processes=num_proc) as pool:
            pool.starmap(
                _convert_str_to_int_v2, 
                [batch for batch in batchs]
            )

        logger.info(f"finished {fname}, saved in {out_fname}")


def _convert_str_to_int(fname: str):
    """
    convert char to int
    """
    out_fname = fname +'.int'
    with open(fname, 'r') as fin, open(out_fname, 'w') as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            int_list = list(map(_get_int_for_char, list(line)))
            str_list = [str(x) for x in int_list]
            fout.write(','.join(str_list)+'\n')
    
    return out_fname

def convert_to_int(
        fnames: Union[str,List[str]],
        num_proc = 8,
    ) :
    """
    convert char to int

    NOTE: this function guarantee the order of the output lines.
    """
    if isinstance(fnames, str):
        fnames = [fnames]
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_proc) as executor:
        futures = []
        for fname in fnames:
            logger.info(f"converting {fname}...")
            futures.append(executor.submit(_convert_str_to_int, fname))
        for future in concurrent.futures.as_completed(futures):
            logger.info(f"finished {future.result()}")


    