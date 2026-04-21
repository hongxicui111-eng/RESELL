import torch
import numpy as np
import torch.nn.functional as F
from uitils import *
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import platform
import os


def sample_items(index, sim, start=50, num_samples=5):
    candidate_index = index[start:]
    candidate_sim = sim[start:]
    

    candidate_sim = candidate_sim - candidate_sim.min()
    

    prob = candidate_sim / candidate_sim.sum()
    
 
    sampled = np.random.choice(candidate_index, size=num_samples, replace=False, p=prob)
    return sampled

class CosineSimLookup:
    def __init__(self, npy_path, device="cuda", dtype=torch.float32):
        self.device = device
        self.vecs = torch.from_numpy(np.load(npy_path)).to(device=device, dtype=dtype)
        self.vecs = F.normalize(self.vecs, dim=1)

    @torch.no_grad()
    def sim_batch(self, idx_i: torch.Tensor, idx_j: torch.Tensor) -> torch.Tensor:
    
        idx_i=idx_i-1
        idx_j=idx_j-1
        vi = self.vecs[idx_i]
        vj = self.vecs[idx_j]
        return (vi * vj).sum(dim=1)

def cal_pre_count(data):
    res={}
    for d in data:
        src=d[-1]
        tar=d[-2]
        if src not in res:
            res[src]={tar:1}
        else:
            if tar in res[src]:
                res[src][tar]+=1
            else:
                res[src][tar]=1


def filter_by_sim(
    prompt_func,
    npy_path = "/id_meta_data_ori_brief.npy",
    data_path = "/train_data.txt",
    meta_path="/id_meta_data_des.json",
    save_path="/filter_data",
    threshold=0.65,
    window_size=20,
    save_txt=True,
    content_key="prompt_response",
):
   
    data_type=data_path.split('/')[-1].split('.')[0]
    identifier=data_type+f"_threshold{threshold}_window{window_size}"

    print(f"loading user data from {data_path}")
    users = get_user_seqs(data_path)
    print(f"loading meta data from {meta_path}")
    id2meta = load_json(meta_path)
    print(f"load npy from {npy_path}")
    device = "cuda"
    simlook = CosineSimLookup(npy_path, device=device)

    not_filter_data=[]
    filter_data=[]
    filtered_users = []
    index_save=[] 
    user_id_set=set()
    window_size+=1
    item_pre_counts=cal_pre_count(users)
    print(users[0])
    for i,user in tqdm(enumerate(users)):
     
        items = user[1:]
     
        tar_i = items[-1]

        hist_items = items[-window_size:-1]
        hist_idx = torch.tensor(hist_items, device=device)
        tar_idx = torch.full((len(hist_items),), tar_i, device=device)

        sims = simlook.sim_batch(tar_idx, hist_idx)
        max_sim = sims.max().item()

        if max_sim < threshold:# ori 0.65
            if len(user)>window_size:
                filtered_users.append(user[-window_size:])  #history + target
            else:
                filtered_users.append(user[1:])
            user_id_set.add(user[0])
            filter_data.append(user)
            index_save.append(i) 
        else:
            not_filter_data.append(user)
    print("filered save rate:",len(filtered_users)/len(users))
    print('filtered users',len(user_id_set))

    items_des = [items_id_2_text(item, id2meta) for item in filtered_users]

    indexs,sims=ann_topk_dot_torch(npy_path,topk=10)
    indexs2,sims2=ann_topk_dot_torch(npy_path,topk=1000)
    output = []

    history_lens=[]
    for user_des, user in tqdm(zip(items_des, filtered_users)):
        history = user_des[:-1]
        future = user_des[-1:]
        history_lens.append(len(history))
        index=indexs[user[-1]-1]
        sim=sims[user[-1]-1]

        prompt=prompt_func(''.join(history),future)
        output.append(
            {
                "user_id":user[0],
                "history":history,
                "future":future,
               
                "prompt":prompt,  
            }
        )
    save_json(
        output,
        os.path.join(save_path,identifier+".json")
    )

    if save_txt:
        output_file=os.path.join(save_path,identifier+".txt")
      
        with open(output_file, "w", encoding="utf-8") as f:
            for line in filter_data:
                f.write('\t'.join(map(str, line)) + '\n')
        output_file=os.path.join(save_path,identifier+"notfilter.txt")
        with open(output_file, "w", encoding="utf-8") as f:
            for line in not_filter_data:
                f.write('\t'.join(map(str, line)) + '\n')


    lengths_array = np.array(history_lens)
    

   
    system = platform.system()
    plt.rcParams["axes.unicode_minus"] = False 
    if system == "Windows":
        plt.rcParams["font.sans-serif"] = ["SimHei"]
    elif system == "Darwin":
        plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC"]
    elif system == "Linux":
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]
    else:
        plt.rcParams["font.sans-serif"] = plt.rcParamsDefault["font.sans-serif"]
   

    plt.figure(figsize=(8, 5))

    counts, bins, patches = plt.hist(
        lengths_array,
        bins=np.arange(0.5, window_size+0.5, 1),
        rwidth=0.8,
        edgecolor='black'
    )

    plt.xticks(range(1, window_size))
    plt.xlabel("Length")
    plt.ylabel("Count")
    plt.title("The Input Item NUM of LLM")

    for count, patch in zip(counts, patches):
        if count > 0:
            x = patch.get_x() + patch.get_width() / 2
            y = patch.get_height()
            plt.text(
                x, y,
                f"{int(count)}",
                ha="center",
                va="bottom",
                fontsize=9
            )


    plt.savefig(
        os.path.join(save_path,identifier+"_length_distribution.png"),
        dpi=300,
        bbox_inches="tight"
    )

    item_ids=[]
    for u in filter_data:
        item_ids.append(u[-1])
    counts = Counter(item_ids)
    sorted_counts = counts.most_common()
  
    never_seen_items = [item_id for item_id in id2meta if int(item_id) not in counts]
    never_seen_count = len(never_seen_items)

    output_file = os.path.join(save_path,identifier+"index.pkl")
    import pickle
    with open(output_file, "wb") as f:
        pickle.dump(index_save, f)




