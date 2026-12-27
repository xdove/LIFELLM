#!/bin/bash

# author: Yong Bai
# Description: Count the number of lines for each file contained in a dictionary.

# Usage: ./count_lines_dict.sh config.json

# Check if the required command-line tool 'jq' is installed
if ! command -v jq &> /dev/null
then
    echo "'jq' is required but it's not installed. Please install 'jq' to proceed."
    exit 1
fi

# Check if exactly one argument (the config file) is provided
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 config.json"
    exit 1
fi

config_file="$1"

# Check if the config file exists
if [ ! -f "$config_file" ]; then
    echo "Config file '$config_file' does not exist."
    exit 1
fi

# Parse the JSON config file and iterate over each key-value pair
# The JSON should have the format:
# {
#     "file1": "/path/to/file1.txt",
#     "file2": "/path/to/file2.txt",
#     ...
# }

# Read each file path from the JSON and count the number of lines
jq -r 'to_entries[] | "\(.key) \(.value)"' "$config_file" | while read -r key file_path
do
    # echo "Counting lines in '$file_path'..."
    
    # Check if the file exists
    if [ ! -f "$file_path" ]; then
        echo "Error: File '$file_path' does not exist."
        continue
    fi

    # Count the total number of lines in the file
    total_lines=$(wc -l < "$file_path")
    echo "'$file_path': $total_lines"
    echo "----------------------------------------"
done