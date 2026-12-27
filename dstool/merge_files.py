#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
@File    :		merge_files.py
@Time    :   	2025/01/10 14:09:09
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

import json
import shutil
import sys
import os
import logging
import concurrent.futures

logger = logging.getLogger(__name__)

def merge_files_v1(config_path):
    """Merge files according to the specified configuration.

    Parameters
    ----------
    config_path : .json file
        A JSON file containing the configuration for merging files, like this:
        {
            "merged_output1.txt": ["input1a.txt", "input1b.txt", "input1c.txt"],
            "merged_output2.txt": ["input2a.txt", "input2b.txt"],
            "merged_output3.txt": ["input3a.txt", "input3b.txt", "input3c.txt", "input3d.txt"]
        }
    """
    # Check if the config file exists
    if not os.path.isfile(config_path):
        logger.warning(f"Config file '{config_path}' does not exist.")
        sys.exit(1)
    
    # Load the JSON config
    with open(config_path, 'r') as f:
        try:
            config = json.load(f)
        except json.JSONDecodeError as e:
            logger.warning(f"Error parsing JSON file: {e}")
            sys.exit(1)
    
    # Iterate over each output and its input files
    for output_file, input_files in config.items():
        logger.info(f"Merging files into '{output_file}'...")
        
        # Check if all input files exist
        # missing_files = [f for f in input_files if not os.path.isfile(f)]
        missing_files = []
        for file in input_files:
            if not os.path.isfile(file):
                logger.warning(f"Error: The input file '{file}' does not exist.")
                missing_files.append(file)
            elif not os.access(file, os.R_OK):
                logger.warning(f"Error: File '{file}' is not readable.")
                missing_files.append(file)
            elif os.path.getsize(file) == 0:
                logger.warning(f"Warning: File '{file}' is empty.")

        if missing_files:
            logger.warning(f"Error: The following input files for '{output_file}' do not exist:")
            for mf in missing_files:
                logger.warning(f"  - {mf}")
            logger.warning(f"Skipping merging for '{output_file}'.\n")
            continue
        
        try:
            with open(output_file, 'w') as outfile:
                for infile_name in input_files:
                    with open(infile_name, 'r') as infile:
                        while True:
                            chunk = infile.read(1024 * 1024)  # Read in 1MB chunks
                            if not chunk:
                                break
                            outfile.write(chunk)
            logger.info(f"Files merged successfully into '{output_file}'.")
            
            # Count the total number of lines
            with open(output_file, 'r') as outfile:
                line_count = sum(1 for _ in outfile)
            logger.info(f"Total number of lines in '{output_file}': {line_count}\n")
            shutil.move(output_file, os.path.join(os.path.dirname(output_file), f"{line_count}.{os.path.basename(output_file)}.merged"))
        except Exception as e:
            logger.warning(f"Error merging files into '{output_file}': {e}\n")


def _process_merge(output_file, input_files):
    # Perform merging and line counting
    logger.info(f"Merging files into '{output_file}'...")
        
    # Check if all input files exist
    missing_files = []
    for file in input_files:
        if not os.path.isfile(file):
            logger.warning(f"Error: The input file '{file}' does not exist.")
            missing_files.append(file)
        elif not os.access(file, os.R_OK):
            logger.warning(f"Error: File '{file}' is not readable.")
            missing_files.append(file)
        elif os.path.getsize(file) == 0:
            logger.warning(f"Warning: File '{file}' is empty.")

    if missing_files:
        logger.warning(f"Error: The following input files for '{output_file}' do not exist:")
        for mf in missing_files:
            logger.warning(f"  - {mf}")
        logger.warning(f"Skipping merging for '{output_file}'.\n")
    else:
        try:
            with open(output_file, 'w') as outfile:
                for infile_name in input_files:
                    with open(infile_name, 'r') as infile:
                        while True:
                            chunk = infile.read(1024 * 1024)  # Read in 1MB chunks
                            if not chunk:
                                break
                            outfile.write(chunk)
            logger.info(f"Files merged successfully into '{output_file}'.")
            
            # Count the total number of lines
            with open(output_file, 'r') as outfile:
                line_count = sum(1 for _ in outfile)
            logger.info(f"Total number of lines in '{output_file}': {line_count}\n")
            shutil.move(output_file, os.path.join(os.path.dirname(output_file), f"{line_count}.{os.path.basename(output_file)}.merged"))
        except Exception as e:
                logger.warning(f"Error merging files into '{output_file}': {e}\n")


def merge_files_v2(config_path, num_proc=4):
    """Merge files in parallel.

    Parameters
    ----------
    config_path : _type_
        _description_
    """
    # Check if the config file exists
    if not os.path.isfile(config_path):
        logger.warning(f"Config file '{config_path}' does not exist.")
        sys.exit(1)
    
    # Load the JSON config
    with open(config_path, 'r') as f:
        try:
            config = json.load(f)
        except json.JSONDecodeError as e:
            logger.warning(f"Error parsing JSON file: {e}")
            sys.exit(1)
    
    # Iterate over each output and its input files
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_proc) as executor:
        futures = []
        for output_file, input_files in config.items():
            futures.append(executor.submit(_process_merge, output_file, input_files))
        for future in concurrent.futures.as_completed(futures):
            future.result()

if __name__ == "__main__":
    # Configure logging
    # logging.basicConfig(filename='merge_files.log', level=logging.INFO,
    #                 format='%(asctime)s - %(levelname)s - %(message)s')
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO
    )
    
    if len(sys.argv) != 2:
        logger.info("Usage: python merge_files.py config.json")
        sys.exit(1)
    
    config_file = sys.argv[1]
    merge_files_v1(config_file)