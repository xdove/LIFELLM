import glob
import os
import json
import multiprocessing as mp

def _read_chunk_txt(f_name, start, batch_size, seq_len):
    out_str = None
    with open(f_name, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if i >= start + batch_size:
                break
            
            # deal with each line
            len_line = len(line.strip().split(','))
            if len_line != seq_len:
                out_str = f"line {i+1} has length {len_line}, not desirable {seq_len}"
    return out_str

def cal_file_seq_length(f_name, n_proc: int=16, batch_size: int=5000, seq_len: int=1024):
    n_samples_str = os.path.basename(f_name).split('.')[0].strip()
    # n_tst_samples_str = data_config.input_test_tokenized_input_ids_file.split('-')[-1].strip()
    if n_samples_str.isnumeric():
        n_samples = int(n_samples_str)
    else:
        print("calculate total input samples in testing data......")
        with open(f_name, 'r') as f:
            n_samples = sum(1 for _ in f)
    print(f"total samples: {n_samples}")

    # Create chunks based on line numbers
    batchs = [(f_name, i, batch_size, seq_len) for i in range(0, n_samples, batch_size)]

    # Use multiprocessing Pool to read chunks in parallel
    # print(f"Reading {f_name} in parallel...")
    # with mp.Pool(processes=n_proc) as pool:
    #     res = pool.starmap(_read_chunk_txt, batchs)
    # res = [r for r in res if r is not None]
    # for i_str in res:
    #     print(i_str)
    print(f"checking {f_name} ...")
    with open(f_name, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            # deal with each line
            len_line = len(line.strip().split(','))
            # print(f"line: {i+1}")
            if i % 100000 == 0:
                print(f"line: {i+1}")
            if len_line != seq_len:
                print(f"line {i+1} has length {len_line}, not desirable {seq_len}")


if __name__ == "__main__":
    data_name = "1000g" # 1000g, multi_species, combine_T2T
    input_max_len = 1024   # [1024, 8*1024, 128*1024, 512*1024, 1024*1024]
    f_name = f"/home/share/huadjyin/home/baiyong01/repo/genomix/{data_name}/{input_max_len}/*_TRAIN-input_ids.txt*"
    f_name = glob.glob(f_name)[0]
    cal_file_seq_length(f_name, seq_len=input_max_len)
    print("Done!")