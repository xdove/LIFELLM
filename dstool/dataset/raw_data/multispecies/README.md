# Dataset Description

The raw data was first introduced by paper [The Nucleotide Transformer: Building and Evaluating Robust Foundation Models for Human Genomics](https://www.biorxiv.org/content/10.1101/2023.01.11.523679v1), for which the corresponding project repository was [Nucleotide Transformer](https://github.com/instadeepai/nucleotide-transformer).

**NOTE**: We changed same urls for some raw data as these original urls were not available anymore.

## Dataset Summary

> The Multi-species dataset was constructed by parsing the genomes available on [NCBI](https://www.ncbi.nlm.nih.gov/), before arbitrarily selecting only one species from each genus. Plant and virus genomes were not taken into account, as their regulatory elements differ from those of interest in the paper's tasks. The resulting collection of genomes was downsampled to a total of **850** species, in which several genomes that are heavily studied in the literature have been incorporated. The collection represents 174B nucleotides, resulting in roughly 29B tokens. The distribution of each genomics class in the dataset is displayed below:
 

| Class                | Number of species  | Number of nucleotides (B) |
| ---------------------| -------------------| --------------------------|
| Bacteria             | 667                | 17.1                      |
| Fungi                | 46                 | 2.3                       |
| Invertebrate         | 39                 | 20.8                      |
| Protozoa             | 10                 | 0.5                       |
| Mammalian Vertebrate | 31                 | 69.8                      |
| Other Vertebrate     | 57                 | 63.                       |

**NOTE**: The statistics was directly referenced from https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes. Thus, the number in the table above may be subject to change.

## Download multi-species genome

1. Download urls for multi-species genome data files. 
```shell
git clone https://huggingface.co/datasets/InstaDeepAI/multi_species_genomes
cd multi_species_genomes
``` 

2. Update urls in `original_urls.csv` and save it into `update_urls.csv`. 

```python 

import os
import pandas as pd
import numpy as np

update_urls = {'original_url': [], 'species': [], 'updated_url': []}
with open(data_file['multi_species_urls'], 'rt', encoding='utf-8') as f:
    for line in f:
        url = line.rstrip()
        url_split = url.split('/')

        species = url_split[5]

        seq_annot = url_split[-2]
        fname = url.split('/')[-1]

        # special case
        if seq_annot == 'GCF_003031525.2_Neophocaena_asiaeorientalis_V1':
            seq_annot = 'GCF_003031525.2_Neophocaena_asiaeorientalis_V1.1'
            fname = 'GCF_003031525.2_Neophocaena_asiaeorientalis_V1.1_genomic.fna.gz'

        assembly_accesion1 = fname[4:7]
        assembly_accesion2 = fname[7:10]
        assembly_accesion3 = fname[10:13]

        update_url = f'https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/{assembly_accesion1}/{assembly_accesion2}/{assembly_accesion3}/{seq_annot}/{fname}'

        update_urls["original_url"].append(url)
        update_urls["species"].append(species)
        update_urls["updated_url"].append(update_url)

        # downloaded_f_name = os.path.join(data_dir, url.split('/')[-1])
        # if not os.path.exists(downloaded_f_name):
        #     print(url)
pd.DataFrame(data=update_urls).to_csv(r'update_urls.csv', index=False)

```

3. Extract the last columns (ie., `updated_url`) and save to `urls.csv`.

```python
pd.read_csv(r'update_urls.csv')['updated_url'].to_csv(r'urls.csv', header=None, index=False)
```

4. Download `.fna.gz` files using the urls in the file `urls.csv` with `data_download.sh`.

```shell
mkdir original_urls_data
chmod +x data_download.sh
nohup ./data_download.sh urls.csv ./original_urls_data &
```

Then The downloaded raw data files can be found at `/home/share/huadjyin/home/baiyong01/projects/biomlm/data/multi_species_genomes/original_urls_data` with file extension of `.fna.gz`.

5. Check if all files were downloaded.

```python

update_urls_fname = '/home/share/huadjyin/home/baiyong01/projects/biomlm/data/multi_species_genomes/update_urls.csv'

update_urls_pd = pd.read_csv(update_urls_fname)

with open(update_urls_fname, 'rt', encoding='utf-8') as f:
    urls = []
    for line in f:
        url = line.rstrip()

        downloaded_f_name = os.path.join(data_dir, url.split('/')[-1])
        if not os.path.exists(downloaded_f_name):
            urls.append(url)

update_urls_pd.loc[update_urls_pd['original_url'].isin(urls), 'updated_url'].to_csv(r'/home/share/huadjyin/home/baiyong01/projects/biomlm/data/multi_species_genomes/undownload_url.csv', header=None, index=False)

```


**NOTE**
1. `original_urls.csv` contains out-of-date urls that can not be downloaded. We therefore update the urls.
2. Other bacterial genome data  can be found at https://doi.org/10.1016/j.celrep.2019.08.096 (Table S1).


