import argparse
import json
import random
import numpy as np
import pandas as pd
import os
import re
import torch
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, StoppingCriteriaList, StoppingCriteria


def seed_everything(seed=10):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    #torch.manual_seed(seed)
    #torch.cuda.manual_seed(seed)
    #torch.cuda.manual_seed_all(seed)
    #torch.backends.cudnn.benchmark = False
    #torch.backends.cudnn.deterministic = True

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

#def set_quantization(quantization_bits):
#    if quantization_bits in [4, 8]:
#        bnb_config = BitsAndBytesConfig()
#        if quantization_bits == 4:
#            bnb_config.load_in_4bit = True
#            bnb_config.bnb_4bit_quant_type = 'nf4'
#            bnb_config.bnb_4bit_use_double_quant = True
#            bnb_config.bnb_4bit_compute_dtype = torch.bfloat16
#        elif quantization_bits == 8:
#            bnb_config.load_in_8bit = True
#        return bnb_config
#    return None

def set_quantization(quantization_bits):
    if quantization_bits == 4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    elif quantization_bits == 8:
        return BitsAndBytesConfig(
            load_in_8bit=True
        )
    return None

def load_model_tokenizer(model_name, cache_dir, quantization_bits):
    hf_access_token = '<YOUR_HF_TOKEN>'
    os.environ['HF_ACCESS_TOKEN'] = hf_access_token
    os.environ['HF_TOKEN'] = hf_access_token
    bnb_config = set_quantization(quantization_bits)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config,
                                                 #torch_dtype=torch.bfloat16,
                                                 cache_dir=cache_dir, token=hf_access_token, device_map='auto')
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", cache_dir=cache_dir)
    #if tokenizer.pad_token_id is None:
    #    tokenizer.pad_token_id = tokenizer.bos_token_id
    #if model.config.pad_token_id is None:
    #    model.config.pad_token_id = model.config.bos_token_id
    # tokenizer.add_special_tokens({'pad_token': '<PAD>'})
    #tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})
    #model.resize_token_embeddings(len(tokenizer))
    #model.config.pad_token_id = tokenizer.pad_token_id
    # Most LLMs don't have a pad token by default
    tokenizer.pad_token = tokenizer.eos_token  
    #assert model.config.pad_token_id == tokenizer.pad_token_id, "The model's pad token ID does not match the tokenizer's pad token ID!"
    return model, tokenizer

class PromptDataset(Dataset):
    def __init__(self, data_path, tokenizer, k, prompt_text, classes_in_data, classes):
        super().__init__()
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.k = k
        self.prompt_text = prompt_text
        self.labels = classes_in_data
        self.label_mapping = {k: i for (i, k) in enumerate(self.labels)}
        self.classes = classes
        self._load_data()

    def _load_data(self):
        data = pd.read_csv(self.data_path, sep='\t')
        # data_dict = data.to_dict(orient='records')
        self.queries = list()
        self.prompts = list()
        self.prompt_tokens_lengths = list()
        self.answers = list()
        self.attributes = list()
        self.exemplars = list()
        for idx, row in data.iterrows():
            candidates = json.loads(row['retrieved_candidates'])
            selected_shots = candidates[:self.k]
            exemplars = ""
            for shot in selected_shots:
                exemplars += f"{self.prompt_text['prefix']}{shot['text']}\n"
                exemplars += f"{self.prompt_text['suffix']} {self.classes[self.label_mapping[shot['label']]]}\n"

            prompt = [{'role': 'system', 'content': f'{self.prompt_text["instruction"]}{exemplars}'},
                        {'role': 'user',
                         'content': f'{self.prompt_text["prefix"]}{row["text"]}\n{self.prompt_text["suffix"]}'}]

            #prompt = f"{self.prompt_text['instruction']}{exemplars}{self.prompt_text['prefix']}{row['text']}\n{self.prompt_text['suffix']}"
            # Check if the prompt exceeds 'max_tokenized_length'
            prompt = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, padding='longest')
            tokens = self.tokenizer.tokenize(prompt)
            tokens_len = len(tokens)
            if tokens_len >= self.tokenizer.model_max_length:
                print("Skipping example {} due to prompt length.".format(idx))
                continue

            # If prompt is within limit, add to preprocessed data
            self.queries.append(row['text'])
            self.prompts.append(prompt)
            self.prompt_tokens_lengths.append(tokens_len)
            self.answers.append(self.label_mapping[row['label']])
            self.attributes.append(row['attribute'])
            self.exemplars.append(exemplars)

    def __getitem__(self, idx: int):
        return {
            "query": self.queries[idx],
            "prompt": self.prompts[idx],
            "prompt_tokens_len": self.prompt_tokens_lengths[idx],
            "answer": self.answers[idx],
            "attribute": self.attributes[idx],
            "exemplars": self.exemplars[idx]
        }

    def __len__(self):
        return len(self.prompts)


