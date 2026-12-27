
# Token vocabulary generation


## Corpus generation for training tokenizer
For  training tokenizer, we first run `corpus_gen.py` for the generation of training corpus. 
The outputs are `.txt` file and each line contains a small piece of sequence with `chunk_size`(default=20000):
* `train_corpus_txt/train_corpus_400K_multi_20000_200.txt`: used for training tokenizer for multi-species.
* `train_corpus_txt/train_corpus_chm13_t2t_20000_200.txt`: used for training tokenizer for human t2t.
* `train_corpus_txt/train_corpus_crgd_t2t_20000_200.txt`: used for training tokenizer for human t2t (Chinese).

## Train tokenizer
### Byte-level BPE
### 

