import json
from tqdm import tqdm
import numpy as np
import torch
import os
def get_user_seqs(data_file):
    
    lines = open(data_file).readlines()
    user_seq = []
    for line in tqdm(lines):
        items = line.strip().split('\t')
    
        items=items[:-1]
        items = [int(item) for item in items]
        user_seq.append(items)

    return user_seq


def load_json(data_file):
    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return  data


def items_id_2_text(items,meta_map):

    res=[]
    for item in items:
        meta_data=meta_map[str(item)]
        title=meta_data["title"]
        cats=meta_data["categories"]
        if  "Sports & Outdoors" in cats or "Toys & Games" in cats:
            cats='>'.join(cats.split('>')[1:])

        des=f'Title "{title}", Genres "{cats}"\n'
        res.append(des)
    return res


def items_id_2_text_des(items,meta_map,content_key="prompt_response"):
    
    res=[]
    for item in items:
        meta_data=meta_map[str(item)]
        title=meta_data["title"]
        cats=meta_data["categories"]
        if "Sports & Outdoors" in cats:
            cats='>'.join(cats.split('>')[1:])
            des=f'Sports & Outdoors Proucts title is "{title}", its genres are "{cats}";'
        if "Toys & Games" in cats:
            cats='>'.join(cats.split('>')[1:])
            des=f'Toys & Games  Proucts title is "{title}", its genres are "{cats}";'
        else:
            des=f'Movie title is "{title}", its genres are "{cats}";'
        res.append(des)
    return res

def items_id_2_text_words(items,meta_map):


    res=[]
    for item in items:
        meta_data=meta_map[str(item)]
        title=meta_data["title"]
        cats=meta_data["categories"]
        content=meta_data["prompt_response"][0].replace("<des>", "").replace("</des>", "")
        des=f'[{content}]'
        res.append(des)
    return res

def extract_up_to_keyword(prompt: str, keyword: str="<|im_start|>assistant") -> str:

    index = prompt.find(keyword)
    if index == -1:
        return prompt  
    return prompt[:index + len(keyword)],prompt[index + len(keyword):]

def save_json(dict_list,filepath):
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(dict_list , f, ensure_ascii=False, indent=2)
def save_jsonl(dict_list, filepath):
   
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for item in dict_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def ann_topk_dot_torch(npy_path, topk, block_size=1024, device="cuda"):
    vecs = torch.from_numpy(np.load(npy_path)).float().to(device)
    N, D = vecs.shape
    print(f"item vector shape:N:{N},D:{D}")
    results_idx = torch.zeros((N, topk), dtype=torch.long, device=device)
    results_sim = torch.zeros((N, topk), device=device)

    for i in range(0, N, block_size):
        q = vecs[i:i+block_size]           # [B, D]
        sims = torch.matmul(q, vecs.T)     # [B, N]

     
        idx = torch.arange(i, min(i+block_size, N), device=device)
        sims[torch.arange(len(idx)), idx] = -1e9

        topk_sim, topk_idx = torch.topk(sims, topk, dim=1)

        results_idx[i:i+len(idx)] = topk_idx+1 
        results_sim[i:i+len(idx)] = topk_sim

    return results_idx.cpu().numpy(), results_sim.cpu().numpy()