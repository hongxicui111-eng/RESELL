import re
import pandas as pd
import json
import random
import os
from collections import defaultdict
import math
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import argparse
from tqdm import tqdm
import torch
from typing import Dict, Optional, List, Union
from torch import Tensor
import numpy as np
import multiprocessing as mp 

from uitils import items_id_2_text
# mp.set_start_method('spawn', force=True)
# ------------------ Utils ------------------
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
# if torch.cuda.is_available():
    # torch.cuda.manual_seed_all(42)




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

        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True
        ).to(device)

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

        return np.concatenate(all_embeddings, axis=0)




def extract_up_to_keyword(prompt: str, keyword: str="<|im_start|>assistant") -> str:
    index = prompt.find(keyword)
    if index == -1:
        return prompt  
    return prompt[:index + len(keyword)],prompt[index + len(keyword):]  

def extract_fixed_tags(text: str,is_think):
    result = {}
    text = text.strip()
    if is_think:
        _,text=extract_up_to_keyword(text,"</think>")
  
    clean_prefix_pattern = re.compile(r"^(\d+[.:)、）]|\-|•)\s*", re.UNICODE)


    tag_pattern = re.compile(r"<(\w+)>(.*?)</\1>", re.DOTALL)
    matches = list(tag_pattern.finditer(text))

    for m in matches:
        tag = m.group(1)
        content = m.group(2).strip()

        if tag == "future_interest":
            items = []
            for line in content.splitlines():
                line = line.strip()
                if not line:  
                    continue
                
                clean_line = clean_prefix_pattern.sub("", line)
                if clean_line:  
                    items.append(clean_line)
            result[tag] = items
        else:
            result[tag] = content


    if "future_interest" not in result:
        start_match = re.search(r"<future_interest>", text)
        if start_match:
            tail_text = text[start_match.end():].strip()
            items = []
            for line in tail_text.splitlines():
                line = line.strip()
                if not line:  
                    continue
                
                clean_line = clean_prefix_pattern.sub("", line)
                if clean_line:  
                    items.append(clean_line)
            result["future_interest"] = items
        else:
            result["future_interest"] = []

    return result

def extract_title(s: str) -> str:
    match = re.search(r'Title\s*"([^"]*)"', s)
    if match:
        return match.group(1)
    else:
        return "" 


def process_file_and_add_analysis(file_path,is_think):

    # Read the JSON file
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print("input data size:",len(data))
    filtered = []  

    for entry in data:
        resp = entry["prompt_response"]

 
        if isinstance(resp, list):
            resp_text = resp[0]
        else:
            resp_text = resp
   
        results = extract_fixed_tags(resp_text,is_think)
        entry.update(results)

     
        filtered.append(entry)
    return filtered

def get_user_seqs(data_file):

    lines = open(data_file).readlines()
    user_seq = []
    for line in tqdm(lines):
        items = line.strip().split('\t')
        items = [int(item) for item in items]
        user_seq.append(items)

    return user_seq

def collect_tags(users,infos,meta=None):  
    assert len(users)==len(infos) 
    res={}
    if meta is not None:
        des2id={}
        for k,v in meta.items():
            title=v["title"]
            cats=v["categories"]
            if "Beauty" in cats or "CDs & Vinyl" in cats or "Sports & Outdoors" in cats or "Toys & Games" in cats:
                cats='>'.join(cats.split('>')[1:])
            des=f'Title "{title}", Genres "{cats}"\n'
            if des in des2id:
                des2id[des].append(k)
            else:
                des2id[des]=[k]
    for user,info in zip(users,infos):
        if meta is None:
            ids=[user[-1]]
        else:
            target_item=info['future'][0]
            ids=des2id[target_item]
        for id in ids:
            if isinstance(user[-1], int):
                id=int(id)
            else:
                id=str(id)

            if id not in res:
                res[id]=info["future_interest"]
            else:
                res[id].extend(info["future_interest"])

    return res # id2 Taglist




def process_worker(args):

    gpu_id, model_name, task_data, topk = args

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch

    print(f"GPU {gpu_id} start, tasks={len(task_data)}")

    encoder = QwenEmbedding(model_name, device="cuda")

    result = []

    for item_id, taglist in tqdm(task_data):
        if len(taglist) <= topk:
            topk_tags = taglist
        else:
            topk_tags = find_diverse_Topk_fast_torch_from_numpy(
                taglist, topk, encoder
            )

        result.append((item_id, topk_tags))

    del encoder
    torch.cuda.empty_cache()

    return result



def keep_topk(id2Taglist, Topk=10, model_name=None, gpu_nums=8):
    res = {}
    task_list = list(id2Taglist.items())
    total_task = len(task_list)

    

    slice_size = math.ceil(total_task / gpu_nums)
    task_slices = [
        task_list[i*slice_size : (i+1)*slice_size] 
        for i in range(gpu_nums)
    ]
    

    process_args = [
        (gpu_id, model_name, task_slices[gpu_id], Topk) 
        for gpu_id in range(gpu_nums)
    ]
    

    with mp.Pool(processes=gpu_nums, maxtasksperchild=1) as pool:
        all_results = pool.map(process_worker, process_args)
    
 
    for process_result in all_results:
        for item_id, topk_tags in process_result:
            res[item_id] = topk_tags
    
    assert len(res) == total_task, "error"
    return res




def find_diverse_Topk_fast_torch_from_numpy(taglist, Topk, encoder, device="cuda", batch_size=1024):
    # 1. encode → numpy
    device = encoder.device
    embs_np = np.array(encoder.encode(taglist, batch_size=32))  # (N, D)

  
    embs = torch.from_numpy(embs_np).float().to(device)  # (N, D)

    N, D = embs.shape


    embs = torch.nn.functional.normalize(embs, dim=1)

    
    center = embs.mean(dim=0, keepdim=True)
    center = torch.nn.functional.normalize(center, dim=1)


    sims_to_center = torch.matmul(embs, center.T).squeeze()  # (N,)
    first = torch.argmax(sims_to_center)

    selected = [first.item()]


    max_sim = torch.zeros(N, device=device)
    for i in range(0, N, batch_size):
        end = min(i + batch_size, N)
        max_sim[i:end] = torch.matmul(embs[i:end], embs[first].unsqueeze(1)).squeeze()


    for _ in range(Topk - 1):
    
        next_idx = torch.argmin(max_sim)
        selected.append(next_idx.item())

        
        for i in range(0, N, batch_size):
            end = min(i + batch_size, N)
            sim_batch = torch.matmul(embs[i:end], embs[next_idx].unsqueeze(1)).squeeze()
            max_sim[i:end] = torch.maximum(max_sim[i:end], sim_batch)

    return [taglist[i] for i in selected]

def load_json(data_file):
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return  data

def save_json(dict_list,filepath):
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(dict_list , f, ensure_ascii=False, indent=2)

def id_2_text(meta_map,info):
 
    res={}
    for k,v in meta_map.items():

        meta_data=meta_map[k]
        title=meta_data["title"]
        cats=meta_data["categories"]
        if k in info:
            Tags=';'.join( info[k])
            
            des=f'{title}\n{cats} \n{Tags}'
        elif int(k) in info:
            Tags=';'.join(info[int(k)])
            des=f'{title}\n{cats} \n{Tags}'
        else:
            des=f'{title}\n{cats}\n'
        v.update({"des":des})
        res[k]=v
    return res




def items_tags_collect(
    info_file="train_des_filte_inputbrief_055_res.json",
    user_data="filter_data/train_des_filte_inputbrief_055.txt",
    meta_file="id_meta_data_des.json",
    Topk=20,
    embedding_model = "Qwen/Qwen3-Embedding-8B",
    save_dir="movielens_flow_data1m_cuttail2001-01_rating3_5/train_20/",
    is_think=False,
):

    print('load data...')
    infos=process_file_and_add_analysis(info_file,is_think)  
    users=get_user_seqs(user_data)#[:500]
    meta=load_json(meta_file)
    #collect tags
    print('collect tags...')
    print("loading meta data from:",meta_file)
    id2tags=collect_tags(users,infos,meta)
    save_json(id2tags,os.path.join(save_dir,"id2tags.json"))



    #save topk tags
    print('find topk tags...')
    # id2tagsTop=keep_topk(id2tags,Topk=Topk,encoder=encoder)#
    id2tagsTop=keep_topk(id2tags,Topk=Topk,model_name=embedding_model,gpu_nums=8)
    save_json(id2tagsTop,os.path.join(save_dir,f"id2tags_Top{Topk}.json"))

    # generate des
    print('generate des...')
    meta_des=id_2_text(meta,id2tagsTop)
    save_json(meta_des,os.path.join(save_dir,f"meta_des.json"))

    #generat embedding
    print('generate embeddings...')
    des=[v['des'] for k,v in meta_des.items()]
    encoder=QwenEmbedding(embedding_model, device=torch.cuda.current_device())
    embs=encoder.encode(des)
    np.save(os.path.join(save_dir,f"meta_des.npy"), embs)
