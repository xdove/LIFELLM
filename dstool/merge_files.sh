#!/bin/bash

# author: Yong Bai
# Description: Merge multiple sets of input files based on a dictionary and return the total number of lines for each merged file.

# Usage: ./merge_files_dict.sh config.json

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
#     "output_file1.txt": ["input1a.txt", "input1b.txt"],
#     "output_file2.txt": ["input2a.txt", "input2b.txt", "input2c.txt"]
# }

# LOG_FILE="merge_files.log"
# Read each output file and its corresponding input files
jq -r 'to_entries[] | "\(.key) \(.value | join(" "))"' "$config_file" | while read -r output_file input_files
do
    echo "Merging files into '$output_file'..."
    # # Inside the loop, replace echo with:
    # echo "Merging files into '$output_file'..." | tee -a "$LOG_FILE"
    # # Similarly, append other messages to the log file
    
    # Check if all input files exist
    missing_files=()
    for file in $input_files; do
        if [ ! -f "$file" ]; then
            missing_files+=("$file")
        elif [ ! -r "$file" ]; then
            echo "Error: File '$file' is not readable."
            missing_files+=("$file")
        elif [ ! -s "$file" ]; then
            echo "Warning: File '$file' is empty."
        fi
    done

    if [ "${#missing_files[@]}" -ne 0 ]; then
        echo "Error: The following input files for '$output_file' do not exist:"
        for mf in "${missing_files[@]}"; do
            echo "  - $mf"
        done
        echo "Skipping merging for '$output_file'."
        continue
    fi

    # Merge input files into the output file
    cat $input_files > "$output_file"
    
    # Check if the merge was successful
    if [ $? -eq 0 ]; then
        echo "Files merged successfully into '$output_file'."
    else
        echo "Error merging files into '$output_file'."
        continue
    fi
    
    # Count the total number of lines in the merged file
    total_lines=$(wc -l < "$output_file")
    echo "Total number of lines in '$output_file': $total_lines"
    mv "$output_file" "$total_lines.$output_file"
    echo "----------------------------------------"
done


# # Install GNU Parallel if not installed
# # sudo apt-get install parallel

# jq -r 'to_entries[] | "\(.key) \(.value | join(" "))"' "$config_file" | \
# parallel --jobs 4 '
#     output_file={1} 
#     shift
#     input_files={2..}
#     echo "Merging into "$output_file"..."
#     cat $input_files > "$output_file"
#     if [ $? -eq 0 ]; then
#         echo "Merged "$output_file". Lines: $(wc -l < "$output_file")"
#     else
#         echo "Error merging "$output_file"."
#     fi
# '