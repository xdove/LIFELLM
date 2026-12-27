import os
import sys
import math
import logging
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
logger = logging.getLogger(__name__)
from transformers import PreTrainedModel
from peft import get_peft_model, LoraConfig, PeftModel
from collections import namedtuple
from genomix.models.genomix_modeling import (GenoMixForCausalLM, GenoMixForMaskedLM)
from downstream.finetune_tools.lossfunction import FocalLoss,DynamicMSELoss,PearsonCorrelationLoss,ContrastiveLoss
from torchcrf import CRF
#from TorchCRF import CRF
import sklearn_crfsuite
Output = namedtuple("Output", 'logits_ner, logits_clnsig, hidden_state')
Outputs = namedtuple("Outputs", 'logits_ner, logits_clnsig, hidden_state_1, hidden_state_2')
Outputs_crf = namedtuple("Outputs_crf", 'loss, logits_ner, logits_clnsig')
logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
logger = logging.getLogger(__name__)
logger.setLevel(20)

####################################################################
# # AF
####################################################################
    
class GenomixPeftAFClass(PeftModel):
        
    def __init__(self,model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs): 
        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
            self.model = get_peft_model(model, lora_config) 
                
        # Regression head
        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        #self.activation = nn.ReLU()  
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 6) 

    def forward(self, input_ids, refseq_ids, attention_mask = None, labels = None, location = None, AF= None , return_dict = False):
        outputs_alt = self.model(input_ids=input_ids, return_dict=True) 
        outputs_ref = self.model(input_ids=refseq_ids, return_dict=True) 
        last_hidden_state_alt = outputs_alt.last_hidden_state 
        last_hidden_state_ref = outputs_ref.last_hidden_state
        last_hidden_state = last_hidden_state_alt - last_hidden_state_ref   
        x = self.fc1(last_hidden_state)
        x = self.layernorm(x)
        x = self.activation(x)
        x = self.dropout(x)           
        logits = self.fc2(x)
        return  logits 
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)

        print(f"save_directory:{save_directory}")       
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path) 
        super().save_pretrained(peft_path)

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        self.load_state_dict(state_dict) #, strict=False

class GenomixPeftAF(PeftModel):
        
    def __init__(self,model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs): 
        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
            self.model = get_peft_model(model, lora_config) 
                
        # Regression head
        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        #self.activation = nn.ReLU()  
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 1)
        self.regressor = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 1)
        )
 

    def forward(self, input_ids, refseq_ids, attention_mask = None, labels = None, location = None, AF= None , return_dict = False):

        outputs_alt = self.model(input_ids=input_ids, return_dict=True) 
        outputs_ref = self.model(input_ids=refseq_ids, return_dict=True) 
        last_hidden_state_alt = outputs_alt.last_hidden_state 
        last_hidden_state_ref = outputs_ref.last_hidden_state
        last_hidden_state = last_hidden_state_alt - last_hidden_state_ref      
        #x = self.fc1(last_hidden_state)
        #x = self.layernorm(x)
        #x = self.activation(x)
        #x = self.dropout(x)           
        #x = self.fc2(x)
        #logits = torch.log1p(x)
        x = self.regressor(last_hidden_state)
        logits = x #torch.expm1(x)
        #print(logits.shape)
        return  logits   #torch.exp(-torch.abs(logits)) #( logits -  logits.min()) / ( logits.max() -  logits.min())  #self.sigmoid(logits)
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)

        print(f"save_directory:{save_directory}")       
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path) 
        super().save_pretrained(peft_path)

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False

class GenomixPeftAFCon(PeftModel):
        
    def __init__(self,model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs): 
        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
            self.model = get_peft_model(model, lora_config) 
                
        # Regression head
        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        #self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        #self.activation = nn.ReLU()  
        self.activation = nn.SiLU()  
        #self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 1)
        #self.sigmoid = nn.Sigmoid()  

    def forward(self, input_ids, attention_mask = None, labels = None, location = None, AF= None , return_dict = False):
        #print(input_ids)
        # Get model outputs

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        outputs = self.model(input_ids=input_ids, return_dict=True) 
        #print(f"outputs from peft is :{outputs}")
        last_hidden_state = outputs.last_hidden_state       
        x = self.fc1(last_hidden_state)
        #x = self.layernorm(x)
        x = self.activation(x)
        #x = self.dropout(x)           
        logits = self.fc2(x)
        #x = self.sigmoid(logits)
        #print(logits.shape)
        return  logits #torch.exp(-torch.abs(logits)) #( logits -  logits.min()) / ( logits.max() -  logits.min())  #self.sigmoid(logits)
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)

        print(f"save_directory:{save_directory}")       
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path) 
        super().save_pretrained(peft_path)

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False
    


class GenomixClassifictHeadAF(PreTrainedModel):
    def __init__(self, config, model, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):
        super().__init__(config, **kwargs)
        self.config = config
        if  model_name_or_path is None:          
            self.model = model
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            self.model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
    
        hidden_size = config.d_model
        #self.fc1 = nn.Linear(4*hidden_size, hidden_size*5)
        #self.layernorm = nn.LayerNorm(5*hidden_size, eps=1e-5)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        #self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        #self.activation = nn.ReLU()  
        #self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 1) 
        self.sigmoid = nn.Sigmoid()  

    def forward(self, input_ids, labels=None, return_dict=False):
        #print(input_ids)
        # Get model outputs

        outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)   # 

        last_hidden_state = outputs.last_hidden_state

        x = self.fc1(last_hidden_state)
        #x = self.fc1(concatenated_hidden_state)
            #print(x)
        #print(x.shape)
        #x = self.layernorm(x)
        #print(x)
        #x = self.activation(x)
        #print(x)
        #x = self.dropout(x)
        #print(x)
        logits = self.fc2(x)
        #print(logits.shape)

        return self.sigmoid(logits)
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        merge_path = os.path.join(save_directory, 'merge/')
        if not os.path.exists(merge_path):
            os.makedirs(merge_path, exist_ok=True)
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)

        merged_model = self.merge_and_unload()
        merged_model.save_pretrained(merge_path, safe_serialization=False)
        torch.save(merged_model.state_dict(), os.path.join(merge_path, model_file_name))

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)

        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")

        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        #adjusted_state_dict = {k.replace("model.base_model.", ""): v for k, v in state_dict.items()}
        new_state_dict = {key.replace("base_model", "model.base_model") : value for key, value in state_dict.items()} 
        print(f"State_dict Length of load model is :{len(state_dict)}") 
        self.load_state_dict(new_state_dict, strict=False)
        #self.load_state_dict(state_dict)

            
####################################################################
# # CLNSIG
####################################################################
class GenomixPeftCLNSIGTwo(PeftModel):
        
    def __init__(self, model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            self.model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))

        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 2)  

    def forward(self, input_ids, refseq_ids, labels = None, return_dict = False):   #attention_mask = None, labels = None, location = None, CLNSIG= None ,

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        outputs_alt = self.model(input_ids=input_ids, return_dict=True) 
        outputs_ref = self.model(input_ids=refseq_ids, return_dict=True) 
        last_hidden_state_alt = outputs_alt.last_hidden_state
        last_hidden_state_ref = outputs_ref.last_hidden_state
        last_hidden_state = last_hidden_state_alt - last_hidden_state_ref
    
        x = self.fc1(last_hidden_state)
        x = self.layernorm(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)
        
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)
        super().save_pretrained(peft_path)


    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")

        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)

        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False


class GenomixPeftCLNSIG(PeftModel):
        
    def __init__(self, model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
            self.model = get_peft_model(model, lora_config) 
                
        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 3)  

    def forward(self, input_ids, labels = None, return_dict = False):   #attention_mask = None, labels = None, location = None, CLNSIG= None ,

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        outputs = self.model(input_ids=input_ids, return_dict=True) 
        
        last_hidden_state = outputs.last_hidden_state

    
        x = self.fc1(last_hidden_state)
        x = self.layernorm(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        #print(logits.shape)
        return logits
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)
        
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)
        super().save_pretrained(peft_path)


    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")

        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)

        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False
        



class GenomixClassifictHeadCLNSIG(PreTrainedModel):
        
    def __init__(self, model, config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

        super().__init__(config, **kwargs)
        self.config = config
        if  model_name_or_path is None:          
            self.model = model
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            self.model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))

        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 3)  

    def forward(self, input_ids, labels = None, return_dict = False):   #attention_mask = None, labels = None, location = None, CLNSIG= None ,

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        outputs = self.model(input_ids=input_ids, return_dict=True)   
        last_hidden_state = outputs.last_hidden_state
        x = self.fc1(last_hidden_state)
        x = self.layernorm(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        #print(logits.shape)
        return logits
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)

        merge_path = os.path.join(save_directory, 'merge/')
        if not os.path.exists(merge_path):
            os.makedirs(merge_path, exist_ok=True)
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")

        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False
            



####################################################################
# # COMBINE
####################################################################

class GenomixMLMCombine(PeftModel):
        
        def __init__(self, model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

            self.lora_config = lora_config
            self.config = config
            super().__init__(model, lora_config, **kwargs)
            if  model_name_or_path is None:          
                self.model = get_peft_model(model, lora_config) 
            else:
                model_file_name = "pytorch_model.bin"
                model_name_or_path = os.path.join(model_name_or_path, model_file_name)
                model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
                self.model = get_peft_model(model, lora_config) 


            hidden_size = config.d_model
            self.ner_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 2)  
        )
            self.clnsig_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 3)  
        )
            self.af_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 7)  
        )  

        def forward(self, input_ids, input_ids1 = None, input_ids2 = None, attention_mask = None, labels_ner=None , labels_clnsig=None , labels_af=None , return_dict = False):
            #print(input_ids)
            # Get model outputs

            #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
            outputs = self.model(input_ids=input_ids, return_dict=True) 
            last_hidden_state = outputs.last_hidden_state
            x = self.ner_head(last_hidden_state)
            y = self.clnsig_head(last_hidden_state)
            z = self.af_head(last_hidden_state)

            if  input_ids1 is not None and input_ids2 is not None: 
                outputs1 = self.model(input_ids=input_ids1, return_dict=True)
                outputs2 = self.model(input_ids=input_ids2, return_dict=True)
                return Outputs(
                logits_ner = x,
                logits_clnsig = y,
                logits_af = z,
                hidden_state_1 = outputs1.last_hidden_state,
                hidden_state_2 = outputs2.last_hidden_state
                )
            else:
                return Outputs(
                logits_ner = x,
                logits_clnsig = y,
                logits_af = z
                )
       
            '''
            loss_cet = nn.CrossEntropyLoss()
            loss_mse = nn.MSELoss()
            loss_BCE = nn.BCEWithLogitsLoss()
            loss_foc = FocalLoss
            loss_ctt = ContrastiveLoss
            
            loss1 = loss_fct(logits1.view(-1,2), labels1.view(-1))

            loss2 = loss_fct(logits2.view(-1,3), labels2.view(-1))

            
            #label_af = torch.tensor(label_af, dtype=torch.float32).unsqueeze(-1)
            logits3 = F.sigmoid(logits3.float())
            valid_mask = labels3 != -100
            label_af = labels3[valid_mask]
            loss_af = logits3[valid_mask]
            #print(label_afs[label_afs != -100])
            loss3 = loss_mse(loss_af.view(-1).float(), label_af.view(-1).float())
            #loss3 = loss_mse(logits3.view(-1), labels3.view(-1))

            a=0.4
            b=0.3
            c=0.3
            loss = a*loss1+b*loss2+c*loss3
            '''
            



        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            peft_path =  os.path.join(save_directory, 'peft/')
            if not os.path.exists(peft_path):
                os.makedirs(peft_path, exist_ok=True)
            #merge_path = os.path.join(save_directory, 'merge/')
            #if not os.path.exists(merge_path):
            #    os.makedirs(merge_path, exist_ok=True)
            #print(f"save_directory:{save_directory}")
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
            super().save_pretrained(peft_path)
            #self.model.merge_and_unload()
            #self.model.save_pretrained(merge_path)
            #torch.save(self.model.state_dict(), os.path.join(merge_path, model_file_name))

class GenomixMLMCombine2(PeftModel):
        
        def __init__(self, model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

            self.lora_config = lora_config
            self.config = config
            super().__init__(model, lora_config, **kwargs)
            if  model_name_or_path is None:          
                self.model = get_peft_model(model, lora_config) 
            else:
                model_file_name = "pytorch_model.bin"
                model_name_or_path = os.path.join(model_name_or_path, model_file_name)
                model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
                self.model = get_peft_model(model, lora_config) 

            hidden_size = config.d_model

            self.ner_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 2)  
        )
            self.clnsig_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 2)  
        )
            

        def forward(self, input_ids, input_ids1 = None, input_ids2 = None, attention_mask = None, labels_ner=None , labels_clnsig=None , return_dict = False, **kwargs):
            #print(input_ids)
            # Get model outputs

            #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
            outputs = self.model(input_ids=input_ids, return_dict=True) 
            last_hidden_state = outputs.last_hidden_state
            x = self.ner_head(last_hidden_state)
            y = self.clnsig_head(last_hidden_state)

            if  input_ids1 is not None and input_ids2 is not None: 
                outputs1 = self.model(input_ids=input_ids1, return_dict=True)
                outputs2 = self.model(input_ids=input_ids2, return_dict=True)
                return Outputs(
                logits_ner = x,
                logits_clnsig = y,
                hidden_state_1 = outputs1.last_hidden_state,
                hidden_state_2 = outputs2.last_hidden_state
                )
            else:
                return Output(
                logits_ner = x,
                logits_clnsig = y
                )


        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            peft_path =  os.path.join(save_directory, 'peft/')
            if not os.path.exists(peft_path):
                os.makedirs(peft_path, exist_ok=True)
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
            super().save_pretrained(peft_path)

        def load_pretrained(self, model_path):
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
            model_file_name = "pytorch_model.bin"
            model_path_full = os.path.join(model_path, model_file_name)
            if not os.path.isfile(model_path_full):
                raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
            state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
            logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
            self.load_state_dict(state_dict) #, strict=False


class GenomixMLMCombine3(PeftModel):
        
        def __init__(self, model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

            self.lora_config = lora_config
            self.config = config
            super().__init__(model, lora_config, **kwargs)
            if  model_name_or_path is None:          
                self.model = get_peft_model(model, lora_config) 
            else:
                model_file_name = "pytorch_model.bin"
                model_name_or_path = os.path.join(model_name_or_path, model_file_name)
                model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
                self.model = get_peft_model(model, lora_config) 

            hidden_size = config.d_model

            self.ner_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 2)  
        )
            self.clnsig_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  
            nn.LayerNorm(hidden_size, eps=1e-5),         
            nn.SiLU(),                       
            nn.Dropout(0.1),         
            nn.Linear(hidden_size, 3)  
        )
            

        def forward(self, input_ids, attention_mask = None, labels_ner=None , labels_clnsig=None , return_dict = False, **kwargs):
            #print(input_ids)
            # Get model outputs

            #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
            outputs = self.model(input_ids=input_ids, return_dict=True) 
            last_hidden_state = outputs.last_hidden_state
            x = self.ner_head(last_hidden_state)
            y = self.clnsig_head(last_hidden_state)

            return Output(
            logits_ner = x,
            logits_clnsig = y,
            hidden_state = outputs.last_hidden_state
            )



        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            peft_path =  os.path.join(save_directory, 'peft/')
            if not os.path.exists(peft_path):
                os.makedirs(peft_path, exist_ok=True)
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
            super().save_pretrained(peft_path)

        def load_pretrained(self, model_path):
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
            model_file_name = "pytorch_model.bin"
            model_path_full = os.path.join(model_path, model_file_name)
            if not os.path.isfile(model_path_full):
                raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
            state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
            logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
            self.load_state_dict(state_dict) #, strict=False
####################################################################
# # NER
####################################################################
#from torchcrf import CRF
class GenomixWithNerConft(PeftModel):
        
    def __init__(self, config, lora_config, model=None, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):       
        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if model is None:
            model = GenoMixForMaskedLM(self.config)
        if  model_name_or_path is None:         
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
            self.model =  get_peft_model(model, lora_config) 

        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.ner = nn.Linear(hidden_size, 2)

        

    def forward(self, input_ids= None, refseq_id= None, input_ids1= None, input_ids2 = None,  labels=None, return_dict = False):
        #print(input_ids)
        # Get model outputs

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        if  input_ids1 is not None and input_ids2 is not None:
            outputs = self.model(input_ids=input_ids1, return_dict=True)
            outputs2 = self.model(input_ids=input_ids2, return_dict=True)
            return outputs.last_hidden_state, outputs2.last_hidden_state

        if  input_ids is not None and refseq_id is not None: 
            outputs_alt = self.model(input_ids=input_ids, return_dict=True)
            outputs_ref = self.model(input_ids=refseq_id, return_dict=True)
            last_hidden_state_alt = outputs_alt.last_hidden_state
            last_hidden_state_ref = outputs_ref.last_hidden_state
            last_hidden_state = last_hidden_state_alt - last_hidden_state_ref

            x = self.fc1(last_hidden_state)
            
            x = self.layernorm(x)

            x = self.activation(x)

            x = self.dropout(x)

            logits = self.ner(x)

            return logits
        else:
            outputs = self.model(input_ids=input_ids, return_dict=True)
            last_hidden_state = outputs.last_hidden_state
            x = self.fc1(last_hidden_state)
            
            x = self.layernorm(x)

            x = self.activation(x)

            x = self.dropout(x)

            logits = self.ner(x) 
         
            return logits
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft/')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)
        super().save_pretrained(peft_path)
        
    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")

        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False



class GenomixWithClassfictionNer(PeftModel):
        
        def __init__(self,model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):
            
            self.lora_config = lora_config
            super().__init__(model,lora_config, **kwargs)
            if  model_name_or_path is None:          
                self.model = get_peft_model(model, lora_config) 
            else:
                self.model = PeftModel.from_pretrained(model, model_name_or_path, device_map="auto")    
            # Regression head
            hidden_size = config.d_model
            self.fc1 = nn.Linear(hidden_size, hidden_size)
            self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
            self.activation = nn.ReLU()  
            self.dropout = nn.Dropout(0.1)
            self.ner = nn.Linear(hidden_size, 2)
            

        def forward(self, input_ids, attention_mask = None,  labels=None, return_dict = False):
            #print(input_ids)
            # Get model outputs

            #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
            outputs = self.model(input_ids=input_ids, return_dict=True) 
            
            last_hidden_state = outputs.last_hidden_state

        
            x = self.fc1(last_hidden_state)
                #print(x)
            #print(x)
            x = self.layernorm(x)
            #print(x)
            x = self.activation(x)
            #print(x)
            x = self.dropout(x)
            #print(x)
            logits = self.ner(x)            
            
            return logits
            
        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            peft_path =  os.path.join(save_directory, 'peft/')
            if not os.path.exists(peft_path):
                os.makedirs(peft_path, exist_ok=True)
            print(f"save_directory:{save_directory}")
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
            super().save_pretrained(peft_path)



class GenomixPretrainNERCon(PreTrainedModel):
        
    def __init__(self, model, config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

        super().__init__(config, **kwargs)
        self.config = config
        if  model_name_or_path is None:          
            self.model = model
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            self.model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))

        hidden_size = config.d_model

    def forward(self, input_ids,token_index, labels = None, return_dict = False):   #attention_mask = None, labels = None, location = None, CLNSIG= None ,

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        outputs = self.model(input_ids=input_ids, return_dict=True)   
        token_embeddings = outputs.last_hidden_state  # (B, T, H)
        gathered = torch.stack([token_embeddings[i, idx] for i, idx in enumerate(token_index)])
        return gathered

        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)

        merge_path = os.path.join(save_directory, 'merge/')
        if not os.path.exists(merge_path):
            os.makedirs(merge_path, exist_ok=True)
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")

        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False
    
class PostTrainModel(GenoMixForMaskedLM):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)

    def forward(self, input_ids1, input_ids2, token_index1, token_index2 ):

        output1 = super().forward(input_ids=input_ids1)
        output2 = super().forward(input_ids=input_ids2)
        token_embeddings1 = output1.last_hidden_state  
        token_embeddings2 = output2.last_hidden_state 
        print(f"token_embeddings1 shape is :{token_embeddings1.shape}")
        gathered1 = torch.stack([token_embeddings1[i, idx] for i, idx in enumerate(token_index1)])
        gathered2 = torch.stack([token_embeddings2[i, idx] for i, idx in enumerate(token_index2)])
        print(f"retune gathered1 shape is :{gathered1.shape}")
        return gathered1,gathered2
        #return output1, output2




####################################################################
# GTEx
####################################################################
class GenomixPeftGTEx(PeftModel):
        
    def __init__(self, model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            self.model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))

        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 2)  

    def forward(self, input_ids, refseq_ids, labels = None, return_dict = False):   #attention_mask = None, labels = None, location = None, CLNSIG= None ,

        #outputs = self.model(input_ids=input_ids, labels=labels, return_dict=True)
        outputs_alt = self.model(input_ids=input_ids, return_dict=True) 
        outputs_ref = self.model(input_ids=refseq_ids, return_dict=True) 
        last_hidden_state_alt = outputs_alt.last_hidden_state
        last_hidden_state_ref = outputs_ref.last_hidden_state
        last_hidden_state = last_hidden_state_alt - last_hidden_state_ref
    
        x = self.fc1(last_hidden_state)
        x = self.layernorm(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)
        
        print(f"save_directory:{save_directory}")
        
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path)
        super().save_pretrained(peft_path)


    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")

        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)

        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        self.load_state_dict(state_dict) #, strict=False



####################################################################
# Effect Size
####################################################################
class GenomixPeftES(PeftModel):
        
    def __init__(self,model, config, lora_config, model_name_or_path: str = None, local_files_only: bool = True, **kwargs): 
        self.lora_config = lora_config
        self.config = config
        super().__init__(model,lora_config, **kwargs)
        if  model_name_or_path is None:          
            self.model = get_peft_model(model, lora_config) 
        else:
            model_file_name = "pytorch_model.bin"
            model_name_or_path = os.path.join(model_name_or_path, model_file_name)
            model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
            self.model = get_peft_model(model, lora_config) 
                
        # Regression head
        hidden_size = config.d_model
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.layernorm = nn.LayerNorm(hidden_size, eps=1e-5)
        #self.activation = nn.ReLU()  
        self.activation = nn.SiLU()  
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_size, 1)
        self.regressor = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(64, 1)
        )
 

    def forward(self, input_ids, refseq_ids, attention_mask = None, labels = None, location = None, AF= None , return_dict = False):

        outputs_alt = self.model(input_ids=input_ids, return_dict=True) 
        outputs_ref = self.model(input_ids=refseq_ids, return_dict=True) 
        last_hidden_state_alt = outputs_alt.last_hidden_state 
        last_hidden_state_ref = outputs_ref.last_hidden_state
        last_hidden_state = last_hidden_state_alt - last_hidden_state_ref      
        #x = self.fc1(last_hidden_state)
        #x = self.layernorm(x)
        #x = self.activation(x)
        #x = self.dropout(x)           
        #x = self.fc2(x)
        #logits = torch.log1p(x)
        x = self.regressor(last_hidden_state)
        logits = x #torch.expm1(x)
        #print(logits.shape)
        return  logits   #torch.exp(-torch.abs(logits)) #( logits -  logits.min()) / ( logits.max() -  logits.min())  #self.sigmoid(logits)
        
    def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
        
        if not os.path.exists(save_directory):
            os.makedirs(save_directory, exist_ok=True)
        peft_path =  os.path.join(save_directory, 'peft')
        if not os.path.exists(peft_path):
            os.makedirs(peft_path, exist_ok=True)

        print(f"save_directory:{save_directory}")       
        model_path = os.path.join(save_directory, model_file_name)
        torch.save(self.state_dict(), model_path)
        config_path = os.path.join(save_directory, config_file_name)
        self.config.to_json_file(config_path) 
        super().save_pretrained(peft_path)

    def load_pretrained(self, model_path):

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
        model_file_name = "pytorch_model.bin"
        model_path_full = os.path.join(model_path, model_file_name)
        if not os.path.isfile(model_path_full):
            raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
 
        state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
        logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
        #new_state_dict = {k: v for k, v in state_dict.items() if not k.startswith('base_model.')}
        #logger.info(f"The lenghth of after filter state_dict is:{len(new_state_dict.keys())}")
        self.load_state_dict(state_dict) #, strict=False

####################################################################
# CRF
####################################################################
class GenomixMLMCRF(PreTrainedModel):
        
        def __init__(self, model, config, num_labels, pos_weight=20.0, model_name_or_path: str = None, local_files_only: bool = True, **kwargs):

            super().__init__(config, **kwargs)
            self.config = config
            if  model_name_or_path is None:          
                self.model = model
            else:
                model_file_name = "pytorch_model.bin"
                model_name_or_path = os.path.join(model_name_or_path, model_file_name)
                model = model.load_state_dict(torch.load(model_name_or_path, map_location=torch.device('cpu')))
                self.model = model

            self.crf = CRF(num_tags=num_labels, batch_first=True)
            #self.crf = CRF(num_labels)
            self._initialize_crf_with_bias()
            #available_methods = [method for method in dir(self.crf) if not method.startswith('_')]
            #print("可用方法:", available_methods)
            self.post_init()
            self.pos_weight = pos_weight
            

        def forward(self, input_ids, labels_ner, labels_clnsig = None, attention_mask = None,  return_dict = False, **kwargs):
            #with torch.no_grad():
            output = self.model(input_ids=input_ids, return_dict=True) 
            logits_ner = output.logits_ner
            logits_clnsig = output.logits_clnsig
            #if labels is not None:
            mask = labels_ner != -100
            #print(f"logits_ner.shape[1] is :{logits_ner.shape[1]}")
            logits_ner = F.softmax(logits_ner, dim=1)*logits_ner.shape[1]
            logits_ner = F.softmax(logits_ner, dim=-1)
            log_likelihood = self.crf(logits_ner, labels_ner, mask=mask, reduction="mean")
            #log_likelihood = self.crf(logits_ner, labels_ner, mask=mask)

            #print(f"logits_ner shape: is {logits_ner.shape}")
            #result = self.crf.decode(logits_ner)
            #print(type(result))
            #print(f" np.sum(arr == 0) is {sum(1 for sublist in result for subsublist in sublist for item in subsublist if item == 0)}")
            #print(f"np.count_nonzero(arr == 1) is: {sum(1 for sublist in result for subsublist in sublist for item in subsublist if item == 1)}")
            #marginals = self.compute_marginals_manual(logits_ner, self.crf)
            #print(f"marginals is: {marginals}")
            loss = -log_likelihood
            weights = (labels_ner == 1).float() * (self.pos_weight - 1.0) + 1.0
            weighted_loss = (loss * weights.mean())
            

            return Outputs_crf(
                loss = weighted_loss,
                logits_ner=logits_ner,
                logits_clnsig=logits_clnsig
            )
        

        def save_pretrained(self, save_directory, config_file_name="config.json", model_file_name="pytorch_model.bin"):
            
            if not os.path.exists(save_directory):
                os.makedirs(save_directory, exist_ok=True)
            
            model_path = os.path.join(save_directory, model_file_name)
            torch.save(self.state_dict(), model_path)
            config_path = os.path.join(save_directory, config_file_name)
            self.config.to_json_file(config_path)
            
        def load_pretrained(self, model_path):

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"The specified directory does not exist: {model_path}")
            model_file_name = "pytorch_model.bin"
            model_path_full = os.path.join(model_path, model_file_name)
            if not os.path.isfile(model_path_full):
                raise FileNotFoundError(f"The model file does not exist: {model_path_full}")
    
            state_dict = torch.load(model_path_full, map_location=torch.device('cpu'))
            logger.info(f"The lenghth of state_dict of the currently loading model is:{len(state_dict)}")
            self.load_state_dict(state_dict) 
        
        def _initialize_crf_with_bias(self):
            """初始化 CRF 转移矩阵，鼓励预测变异"""
            # 默认转移矩阵（对数空间）
            with torch.no_grad():
                # 鼓励从任何状态转移到状态1（变异）
                self.crf.transitions.data[0, 1] = 2.0 #  # 从0->1
                self.crf.transitions.data[1, 1] = -2.0 #-2.0  # 从1->1（保持变异状态）s
                # 稍微抑制转移到状态0
                self.crf.transitions.data[0, 0] = -2.0 #-1.5
                self.crf.transitions.data[1, 0] = -1.0 #2.0
                
        def compute_marginals_manual(self, emissions, crf_layer, mask=None):
            """
            手动实现CRF边际概率计算（修复版本）
            """
            # 获取模型参数
            transitions = crf_layer.transitions  # 转移矩阵 [num_tags, num_tags]
            start_transitions = crf_layer.start_transitions  # 开始转移 [num_tags]
            end_transitions = crf_layer.end_transitions  # 结束转移 [num_tags]
            
            # 转换格式: [batch_size, seq_len, num_tags] -> [seq_len, batch_size, num_tags]
            emissions = emissions.transpose(0, 1)
            
            if mask is not None:
                mask = mask.transpose(0, 1).float()  # [seq_len, batch_size]
            else:
                mask = torch.ones(emissions.shape[0], emissions.shape[1], 
                                device=emissions.device)
            
            seq_len, batch_size, num_tags = emissions.shape
            
            # 前向算法
            def forward_algorithm():
                # 初始化: alpha[0] = start_transitions + emissions[0]
                alpha = start_transitions.view(1, -1) + emissions[0]  # [batch_size, num_tags]
                alpha_history = [alpha]
                
                for t in range(1, seq_len):
                    # alpha[t][j] = logsumexp(alpha[t-1][i] + transitions[i,j] + emissions[t][j])
                    alpha_prev = alpha.unsqueeze(2)  # [batch_size, num_tags, 1]
                    trans = transitions.unsqueeze(0)  # [1, num_tags, num_tags]
                    emit = emissions[t].unsqueeze(1)  # [batch_size, 1, num_tags]
                    
                    scores = alpha_prev + trans + emit  # [batch_size, num_tags, num_tags]
                    alpha = torch.logsumexp(scores, dim=1)  # [batch_size, num_tags]
                    
                    # 应用mask：如果当前时间步被mask，则保持前一个alpha值
                    mask_t = mask[t].unsqueeze(1)
                    alpha = torch.where(mask_t > 0, alpha, alpha_history[-1])
                    
                    alpha_history.append(alpha)
                
                return torch.stack(alpha_history)  # [seq_len, batch_size, num_tags]
            
            # 后向算法（修复版本）
            def backward_algorithm():
                # 初始化: beta[T-1] = end_transitions (对于最后一个有效位置)
                # 找到每个序列的实际长度
                if mask is not None:
                    # 计算每个序列的实际长度
                    seq_lens = mask.sum(dim=0).long() - 1  # [batch_size]
                else:
                    seq_lens = torch.full((batch_size,), seq_len - 1, device=emissions.device)
                
                # 初始化beta，对于每个序列，在最后一个有效位置使用end_transitions
                beta = torch.zeros(batch_size, num_tags, device=emissions.device)
                for i in range(batch_size):
                    if seq_lens[i] >= 0:  # 确保序列长度有效
                        beta[i] = end_transitions
                
                beta_history = [beta]
                
                # 从倒数第二个位置向前遍历
                for t in range(seq_len - 2, -1, -1):
                    # beta[t][i] = logsumexp(transitions[i,j] + emissions[t+1][j] + beta[t+1][j])
                    beta_next = beta.unsqueeze(1)  # [batch_size, 1, num_tags]
                    trans = transitions.unsqueeze(0)  # [1, num_tags, num_tags]
                    emit_next = emissions[t + 1].unsqueeze(1)  # [batch_size, 1, num_tags]
                    
                    scores = trans + emit_next + beta_next  # [batch_size, num_tags, num_tags]
                    beta_new = torch.logsumexp(scores, dim=2)  # [batch_size, num_tags]
                    
                    # 应用mask：如果下一个时间步被mask，则保持当前的beta值
                    mask_next = mask[t + 1].unsqueeze(1)
                    beta = torch.where(mask_next > 0, beta_new, beta)
                    
                    beta_history.append(beta)
                
                # 反转列表以与时间顺序对齐
                beta_history = list(reversed(beta_history))
                
                # 确保所有张量尺寸一致
                if len(beta_history) < seq_len:
                    # 如果序列长度不足，用最后一个beta值填充
                    last_beta = beta_history[-1]
                    while len(beta_history) < seq_len:
                        beta_history.append(last_beta)
                
                return torch.stack(beta_history)  # [seq_len, batch_size, num_tags]
            
            # 执行计算
            alpha = forward_algorithm()  # [seq_len, batch_size, num_tags]
            beta = backward_algorithm()  # [seq_len, batch_size, num_tags]
            
            # 计算配分函数 Z = logsumexp(alpha[T] + end_transitions)
            Z = torch.logsumexp(alpha[-1] + end_transitions.view(1, -1), dim=1)  # [batch_size]
            
            # 计算边际概率 P(y_t = i | x) = exp(alpha[t,i] + beta[t,i] - emissions[t,i] - Z)
            marginals = torch.zeros(batch_size, seq_len, num_tags, device=emissions.device)
            
            for t in range(seq_len):
                log_marginal = alpha[t] + beta[t] - emissions[t] - Z.unsqueeze(1)
                marginals[:, t, :] = torch.exp(log_marginal)
            
            return marginals