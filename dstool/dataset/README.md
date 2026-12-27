
# HG dataset generation

We generate corpus for training tokenizer and our causal GenoMix model, and save them into HG dataset format.

Each script can generate two datasets:
* `raw_dataset_chm13_t2t`: sequence were extracted and saved in the whole length without chunking.
* `raw_dataset_chm13_t2t_{chunk_len}_{overlap}`: sequence were extracted and splitted into `chunk_len` with `overlap`. 
    - In our experiment, we set `chunk_len` to 20000 and `overlap` to 200. 
    - The chunked sequences with overlap are only used for training tokenizer (byte-lvel BPE and SPM-Unigram).

## CHE13-T2T
```python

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
)
print(dataset_chm13_t2t)
# NOTE: the following code will save the whole sequence without splitting it into small pieces. And the chunk_len should be set to None and overlap is set to 0. 
# dataset_chm13_t2t.save_to_disk(os.path.join(root_dir,'datasets/raw_dataset_chm13_t2t'))
    
dataset_chm13_t2t.save_to_disk(os.path.join(root_dir, f'/datasets/raw_dataset_chm13_t2t_{chunk_len}_{overlap}'))
dataset_chm13_t2t.cleanup_cache_files()

```

## CRGD-T2T, Multi-species and 1000G

* See `dataset_gen.py` script for the generation of HG datasets.

* Using `run_dataset_gen.sh` script for runing `dataset_gen.py` on the clustering nodes. 

