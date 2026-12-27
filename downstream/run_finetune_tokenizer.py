import json
import logging
import warnings
import math
from pathlib import Path
import sys
import os
import gc

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import copy
import torch
import datasets
import evaluate
import transformers
from datasets import Dataset, DatasetDict, IterableDatasetDict, load_from_disk, Features, Value
from transformers import (
    HfArgumentParser,
    set_seed
)

from transformers.utils import check_min_version
from transformers.trainer_utils import get_last_checkpoint

sys.path.append(
    str(Path(__file__).resolve().parents[1]) #
) 
sys.path.append('..')
from downstream.finetune_config.trainer_config import GenoMixTrainingConfig
from downstream.finetune_config.data_config import GenoMixDataConfig
from genomix.data_builder.tokenization import GenoMixTokenizationConfig, GenoMixTokenization
from genomix.data_builder.datasets import (
    GenoMixDataIterableDatasetV1,
    GenoMixDataIterableDatasetV2,
    GenoMixDataDataset,
    GenoMixTextFileDataset,
    ceate_hg_dataset,
)


# from transformers import AutoTokenizer, MambaModel, MambaForCausalLM, Jamba

# current version(2024/03/13): 
# transformers=4.39.3 (2024/04/12)  # 4.38.2 will have issue: https://github.com/huggingface/transformers/issues/28119
# datasets=2.16.1
# torch=2.0.0
# mamba_ssm=1.1.4
# triton=2.1.0
# causal_conv1d=1.1.3.post1
# tokenizer:0.15.1

check_min_version("4.39.3")
logger = logging.getLogger(__name__)

debug = False

def main():
    parser = HfArgumentParser((
        GenoMixTrainingConfig,
    ))

    training_args, = parser.parse_args_into_dataclasses()
    
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if training_args.should_log:
        # The default of training_args.log_level is passive, 
        # so we set log level at info here to have that default.
        transformers.utils.logging.set_verbosity_info()
    log_level = training_args.get_process_log_level() # log_level = 20
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    set_seed(training_args.seed)

    # Log on each process the small summary:
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}, "
        + f"distributed training: {training_args.parallel_mode.value == 'distributed'}, 16-bits training: {training_args.fp16}"
    )
    set_seed(training_args.seed)

    
    # Load raw datasets
    # 数据集加载路径和保存路径
    raw_seq_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/MambaLLM/biomlm/dataset_finetune/NT2/H4K20me1/raw_seq_dataset"
    tokenized_dataset_dir = "/home/share/huadjyin/home/xiaodefu/project/genomix/downstream/dataset/NT2/H4K20me1/tokenized_dataset"

    # 加载原始数据集
    raw_dataset_dict = load_from_disk(raw_seq_dataset_dir)  # 加载整个 DatasetDict
    logger.info(f"seq HF datasets: \n{raw_seq_dataset_dir}")
    
   
    use_streaming = False
    if use_streaming:
        # This will take a while (15 minutes)
        raw_datasetd = IterableDatasetDict()
        for ds_name, ds_val in raw_dataset_dict.items():
            raw_datasetd[ds_name] = ds_val.to_iterable_dataset(num_shards=len(raw_dataset_dict[ds_name]))
    else:
        raw_datasetd = copy.deepcopy(raw_dataset_dict)

    del raw_dataset_dict
    gc.collect()
    print(len(raw_datasetd["train"][0]['seq']))
    print(raw_datasetd["train"].features)
    if debug:
        for raw_name_key in raw_datasetd:
            if not use_streaming:
                raw_datasetd[raw_name_key] = raw_datasetd[raw_name_key].select(range(2))
            else:
                raw_datasetd[raw_name_key] = raw_datasetd[raw_name_key].take(2)
    
    def convert_alt_seq_to_str(example):
        example['seq'] = str(example['seq'])
        return example

    # 应用转换函数
    for split in raw_datasetd:
        if 'seq' in raw_datasetd[split].column_names:
            raw_datasetd[split] = raw_datasetd[split].map(convert_alt_seq_to_str)
    
    logger.info(raw_datasetd)


    model_max_length = training_args.model_input_max_len
    tokenization = GenoMixTokenization(
        GenoMixTokenizationConfig(
        tokenizer_type = 'CHAR_TOKEN',
        # for tokenizer initialization
        model_max_length = model_max_length,
        add_bos_token = False,
        add_eos_token = False,
    ))
    tokenizer = tokenization.tokenizer
        
    logger.info(f"vocab size load by tokenizer: {tokenizer.vocab_size}")

        # Preprocessing the datasets.
        # First we tokenize all the sequence.
    print(raw_datasetd)
    column_names = list(raw_datasetd["train"].features)
    print(column_names)
    if "refseq" in column_names:
        sequence_column_name = "refseq"
    else:
        print("none")
    #sequence_column_name = "alt_seq" if "alt_seq" in column_names else column_names[0]
    #label_column_name = "label" if "label" in column_names else column_names[1]  

    clm_tokenized_ds = tokenization.tokenize_and_chunk_with_dataset(
        input_dataset = raw_datasetd,
        sequence_column_name = "seq" ,
        padding = "max_length",
        truncation = False,
        stride = 16, # overlap between chunks
        return_overflowing_tokens= True,
        token_min_ctx_fraction= 1.0,
        use_streaming = False, # used for IterableDataset or IterableDatasetDict
        num_proc = 4,
        overwrite_cache = True,
    )
    #logging.info(f"lenth of per exampel is:{len(clm_tokenized_ds['train'][0]['input_ids'])}")
    logger.info(f"saving the following dataset into {tokenized_dataset_dir}.\n {clm_tokenized_ds}")
    #
    #clm_tokenized_ds["train"].features['label'] = raw_datasetd["train"].features['label']
    print(clm_tokenized_ds["train"]['input_ids'][0:2])
    my_features = {name: feature for name, feature in clm_tokenized_ds["train"].features.items()}
    #my_features.pop("attention_mask")
    print(my_features)
    my_features['label'] = Value(dtype="string", id=None)
    print(my_features)
    data = []
    generat_ids = []
    generat_attmasks = []
    for ids,attmasks,label in zip(clm_tokenized_ds["train"]['input_ids'],clm_tokenized_ds["train"]['attention_mask'],raw_datasetd["train"]['label']):
        
        #if len(ids) < model_max_length:
        #    ids = ids.extend([9]*(model_max_length - len(ids)))
        #generat_ids.append(ids)
    
        #if len(attmasks) < model_max_length:
        #    attmasks = attmasks.extend([0]*(model_max_length - len(attmasks)))
        #generat_attmasks.append(attmasks)   
        data.append({ 'input_ids':ids,'attention_mask':attmasks,'label':label})
    print(len(data))
    num_train = int(len(data)*0.8)
    num_test = int(len(data)*0.1)
    #data.append({ 'input_ids': ids,'label':label for ids,label in zip(clm_tokenized_ds["train"]['input_ids'],raw_datasetd["train"]['label'])})
    #data = clm_tokenized_ds["train"]['input_ids']
    new_dast = DatasetDict()
    new_dast["train"] = Dataset.from_list(data[0:num_train])
    new_dast["dev"] = Dataset.from_list(data[num_train:num_train+num_test])
    new_dast["pred"] = Dataset.from_list(data[num_train+num_test:])
    print(new_dast)
    if use_streaming:
        # this will take a while. (~6 min per chromosome)
        if dataset_config.dataset_name == "Multi_species":
            # save in json
            max_samples_in_file = 350000
            for ds_name, iterable_ds in new_dast.items():
                file_index = 1
                current_file_path = f'{ds_name}_{file_index}.json'
                _ds_name_path = os.path.join(tokenization_config.tokenized_dataset_dir, ds_name)
                if not os.path.exists(_ds_name_path):
                    os.makedirs(_ds_name_path, exist_ok=True)

                _ds_list = []
                for i_sample in iterable_ds:
                    _ds_list.append(i_sample)
                    if len(_ds_list) > max_samples_in_file:
                        Dataset.from_list(_ds_list).to_json(os.path.join(_ds_name_path, current_file_path), 
                                                            num_proc=10, batch_size=1000, orient='records', lines=True)
                        _ds_list = []
                        file_index += 1
                        current_file_path = f'{ds_name}_{file_index}.json'
        else:
            dd = DatasetDict()
            for ds_name, iterable_ds in new_dast.items():
                ds = Dataset.from_generator(lambda: (yield from iterable_ds), features=iterable_ds.features)
                dd[ds_name] = ds
            dd.save_to_disk(tokenized_dataset_dir)
            dd.cleanup_cache_files()
    else:
        new_dast.save_to_disk(tokenized_dataset_dir)
        new_dast.cleanup_cache_files()

if __name__ == "__main__":
    main()