#!/bin/bash

# Check if the input file was provided
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <file_with_urls.txt> $1 <output directory>"
    exit 1
fi

# File containing URLs
URL_FILE="$1"

# output directory
OUT_DIR="$2"

# Check if the file exists
if [ ! -f "$URL_FILE" ]; then
    echo "Error: File '$URL_FILE' not found!"
    exit 2
fi

# Read the file line by line
while IFS= read -r line; do
    # Remove carriage return characters
    url=$(echo "$line" | tr -d '\r')
    # Download each file
    echo "Downloading $url ..."
    wget -P "$OUT_DIR" "$url"
    # Alternative using curl: curl -O "$url"
done < "$URL_FILE"

echo "All files have been downloaded."