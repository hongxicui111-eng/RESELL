import random
from typing import Any, Dict, List
import torch
import numpy as np
import re
from torch import Tensor
import torch.nn.functional as F
import os
import json
import math
from transformers import AutoTokenizer, AutoModel
import argparse
from tqdm import tqdm
from vllm import LLM, SamplingParams,PoolingParams
from typing import Dict, Optional, List, Union
import gc
# ------------------ Utils ------------------
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]
task = 'Given a user interests , retrieve relevant item that meet the user interests'
def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nUser interests:{query}'
# ------------------ Embedding Model ------------------
class QwenEmbedding:
    def __init__(self, model_name="Qwen/Qwen2.5-Embedding-7B", device=None):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model = AutoModel.from_pretrained(
            model_name,
            device_map="auto",            
            torch_dtype="auto",
            trust_remote_code=True
        )
        self.model.eval()

    def encode(self, texts, batch_size=32,is_query: bool = False,dim=-1):
        if isinstance(texts, str):
            texts = [texts]
        if is_query:
            texts=[ get_detailed_instruct(task,t) for t in texts]
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch_texts, padding=True, truncation=True, return_tensors="pt",
                max_length=256
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = last_token_pool(outputs.last_hidden_state, inputs['attention_mask'])
                if dim != -1:
                    embeddings = embeddings[:, :dim]
                embeddings = F.normalize(embeddings, p=2, dim=1)
               
                embeddings = embeddings.to(torch.float32)
            all_embeddings.append(embeddings.cpu().numpy())
                  
            del inputs, outputs, embeddings
        torch.cuda.empty_cache()   
        return np.concatenate(all_embeddings, axis=0)


def get_ground_truth_item(label: str):
    items = label.split(';')
    return set(items)

def extract_titles(text: str):
    pattern = r'Item title is\s+"(.*?)",'
    titles = re.findall(pattern, text, flags=re.DOTALL)
    return set(titles)

def load_or_build_item_embs(items_embs_path, embedder, full_candidate_pool, batch_size,dim):
    if os.path.exists(items_embs_path):
        print(f"[INFO] Loading item embeddings from {items_embs_path}")
        return np.load(items_embs_path)

    print("[INFO] Item embedding file NOT found. Encoding items...")
    item_vecs = embedder.encode(full_candidate_pool,batch_size=batch_size, is_query=False,dim=dim)

    os.makedirs(os.path.dirname(items_embs_path), exist_ok=True)
    np.save(items_embs_path, item_vecs)
    print(f"[INFO] Saved item embeddings to {items_embs_path}")

    return item_vecs

def build_title_to_extract_response_map(json_file_path: str, ori=False):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mapping = {}
    mapping_category={}
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories")
        extract_response=" "
        if title and extract_response:
            if not ori:
                mapping[title] = extract_response
            else:
                mapping[title] = title
            mapping_category[title]=category
    
    return mapping,mapping_category
def build_title_to_extract_response_map2(json_file_path: str, ori=False):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories")
        res.append(f'Item title is "{title}", its categories are "{category}";')
    return res
def build_title_to_extract_response_map3(json_file_path: str, ori=False):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        res.append(item["extract_prompt_response"])
    return res

def build_title_to_extract_response_map4(json_file_path: str, ori=False):

    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories")
        category=">".join(category.split('>')[1:])

        res.append(f'{title}||{category}')
    return res
def build_title_to_extract_response_map5(json_file_path: str, ori=False):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories").split('|')
        category=' '.join(category)
        res.append(f'{title} {category}')
    return res
def build_title_to_extract_response_map6(json_file_path: str, ori=False):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        res.append(item["prompt_response"][0].replace("<des>", "").replace("</des>", ""))
    return res

def build_title_to_extract_response_map7(json_file_path: str, ori=False):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():

        res.append(item["prompt_response"][0].replace("<des>", "").replace("</des>", "").split(',')[0])
    return res



def generate_item_embedding(
    des_extract_func,
    batch_size=512,
    dim=-1,
    map_file_path="data/Movielens/id_meta_data_des.json",
    items_embs_path="/data/Movielens/id_meta_data_ori_brief_test.npy",
    embedding_model= "Qwen/Qwen3-Embedding-8B",
    ):
    embedder = QwenEmbedding(embedding_model, device=torch.cuda.current_device())
    full_candidate_pool=des_extract_func(map_file_path)
    print("the size of candidate_pool：",len(full_candidate_pool))
    print(full_candidate_pool[:5])
    item_vecs = load_or_build_item_embs(
        items_embs_path, embedder, full_candidate_pool,batch_size,dim
    )

    del embedder.model
    del embedder.tokenizer
    del embedder
    gc.collect()
    torch.cuda.empty_cache()



if __name__=="__main__":
    from data_process_part1 import extract_item_brief_amazon
    generate_item_embedding(
        extract_item_brief_amazon,
        map_file_path="id_meta_data.json",
        items_embs_path="id_meta_data.npy",
        
    )
