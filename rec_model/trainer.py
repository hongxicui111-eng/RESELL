# -*- coding: utf-8 -*-
# @Time    : 2020/3/30 11:06
# @Author  : Hui Wang

import numpy as np
import tqdm
import random
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils import recall_at_k, ndcg_k, get_metric, generate_scaled_fx,EarlyStopping
from collections import defaultdict
import torch.nn.functional as F
import copy

from torch.optim.lr_scheduler import LambdaLR
import math
import json

class WarmupCosineScheduler:
    """
    Step-based linear warmup followed by cosine decay to lr_min.
    """

    def __init__(self, optimizer, base_lr, total_steps, warmup_steps=500, lr_min=1e-6):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.lr_min = lr_min


        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
         
                return float(current_step) / float(max(1, self.warmup_steps))
            else:

                progress = float(current_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
                return self.lr_min / self.base_lr + (1 - self.lr_min / self.base_lr) * 0.5 * (1 + math.cos(math.pi * progress))

        self.scheduler = LambdaLR(optimizer, lr_lambda)

    def step(self):
  
        self.scheduler.step()

    def get_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]



class Trainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader,
                 test_dataloader, args,filter_eval_dataloader,notfilter_eval_dataloader,filter_test_loader,notfilter_test_loader):

        self.args = args
        self.cuda_condition = True and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        if self.cuda_condition:
            self.model.cuda()

        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader
        self.filter_eval_dataloader=filter_eval_dataloader
        self.filter_test_loader=filter_test_loader
        self.notfilter_eval_dataloader=notfilter_eval_dataloader
        self.notfilter_test_loader=notfilter_test_loader
        # self.data_name = self.args.data_name
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = Adam(self.model.parameters(), lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)
        self.rec_optim = Adam(self.model.parameters(), lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)
        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))
        self.criterion = nn.BCELoss()

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader)

    def valid(self, epoch, full_sort=False,filter=False,notfilter=False):
        if filter:#
            return  self.iteration(epoch, self.filter_eval_dataloader, full_sort, train=False)
        if notfilter:
            return  self.iteration(epoch, self.notfilter_eval_dataloader, full_sort, train=False)
        return self.iteration(epoch, self.eval_dataloader, full_sort, train=False)

    def test(self, epoch, full_sort=False,filter=False,notfilter=False):
        if  filter:
            return self.iteration(epoch, self.filter_test_loader, full_sort, train=False)
        if notfilter:
            return self.iteration(epoch, self.notfilter_test_loader, full_sort, train=False)
        return self.iteration(epoch, self.test_dataloader, full_sort, train=False)
        
    def iteration(self, epoch, dataloader, full_sort=False, train=True):
        raise NotImplementedError

    def _DNS(self, batch_neg_candidates, seq_out, M):

        batch_size, N = batch_neg_candidates.size()
        device = seq_out.device

        with torch.no_grad():
            item_emb = self.model.item_embeddings.weight

            selected_neg = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            for i in range(batch_size):
   
                neg_candidates = batch_neg_candidates[i]  # [N]

                neg_emb = item_emb[neg_candidates]  # [N, hidden_size]
                
      
                neg_scores = torch.matmul(seq_out[i].unsqueeze(0), neg_emb.transpose(0, 1)).squeeze(0)  # [N]
                
    
                _, top_indices = torch.topk(neg_scores, min(M, N))
                top_neg_candidates = neg_candidates[top_indices]
                
                selected_idx = random.randint(0, min(M, N) - 1)
                selected_neg[i] = top_neg_candidates[selected_idx]
        
        return selected_neg
    

    def _random_neg_sampling(self, batch_neg_candidates, seq_out, M=None):

        batch_size, N = batch_neg_candidates.size()
        device = seq_out.device
        

        selected_neg = torch.zeros(batch_size, dtype=torch.long, device=device)
        
        for i in range(batch_size):
 
            neg_candidates = batch_neg_candidates[i] 

            selected_idx = random.randint(0, N - 1)
            selected_neg[i] = neg_candidates[selected_idx]
        
        return selected_neg
        
    def _CL_Gentle(self, rating_pred: torch.Tensor, 
                        target_pos: torch.Tensor, 
                        item_sequence: torch.Tensor, 
                        top_k: int = 100) -> torch.Tensor:

        scores = rating_pred.clone()
        batch_size, num_items = scores.shape
        

        mask = torch.zeros_like(scores, dtype=torch.bool)
        
    
        mask[torch.arange(batch_size), target_pos] = True

       
        for i in range(batch_size):
            mask[i, item_sequence[i]] = True

       
        scores[mask] = -1e9

     
        top_k_scores, top_k_indices = torch.topk(scores, top_k, dim=1, largest=True, sorted=False)

        random_indices = torch.randint(0, top_k, (batch_size,))
        target_neg = top_k_indices[torch.arange(batch_size), random_indices]
        
        return target_neg



    # length: [length_lower_bound, length_upper_bound)
    def get_sample_scores_length(self, epoch, answers, pred_list, original_input_length, length_lower_bound, length_upper_bound):
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        filter_pred_list = []
        for i in range(len(original_input_length)):  # length filter
            if length_lower_bound <= original_input_length[i] and original_input_length[i] < length_upper_bound:
                filter_pred_list.append(pred_list[i])
        pred_list = np.array(filter_pred_list)
        R_5, NDCG_5, MRR_5 = get_metric(pred_list, 5)
        R_10, NDCG_10, MRR_10 = get_metric(pred_list, 10)
        R_20, NDCG_20, MRR_20 = get_metric(pred_list, 20)

        post_fix = {
            "Epoch": epoch,
            "HR_5": '{:.7f}'.format(R_5), "HR_10": '{:.7f}'.format(R_10), "HR_20": '{:.7f}'.format(R_20),
            "NDCG@5": '{:.7f}'.format(NDCG_5), "NDCG@10": '{:.7f}'.format(NDCG_10), "NDCG@20": '{:.7f}'.format(NDCG_20),
            "MRR@5": '{:.7f}'.format(MRR_5), "MRR@10": '{:.7f}'.format(MRR_10), "MRR@20": '{:.7f}'.format(MRR_20)
        }
        print(str(length_lower_bound) + " " + str(post_fix))
        with open(self.args.log_file, 'a') as f:
            f.write(str(length_lower_bound) + " " + str(post_fix) + '\n')
        return str(post_fix)


    def get_sample_scores(self, epoch, answers, pred_list, original_input_length):
        length_lower_bound = [0, 20, 30, 40]
        length_upper_bound = [20, 30, 40, 51]
        for i in range(len(length_lower_bound)):
            self.get_sample_scores_length(epoch, answers, pred_list, original_input_length, length_lower_bound[i], length_upper_bound[i])

        pred_list = (-pred_list).argsort().argsort()[:, 0]

        R_5, NDCG_5, MRR_5 = get_metric(pred_list, 5)
        R_10, NDCG_10, MRR_10 = get_metric(pred_list, 10)
        R_20, NDCG_20, MRR_20 = get_metric(pred_list, 20)

        post_fix = {
            "Epoch": epoch,
            "HR_5": '{:.7f}'.format(R_5), "HR_10": '{:.7f}'.format(R_10), "HR_20": '{:.7f}'.format(R_20),
            "NDCG@5": '{:.7f}'.format(NDCG_5), "NDCG@10": '{:.7f}'.format(NDCG_10), "NDCG@20": '{:.7f}'.format(NDCG_20),
            "MRR@5": '{:.7f}'.format(MRR_5), "MRR@10": '{:.7f}'.format(MRR_10), "MRR@20": '{:.7f}'.format(MRR_20)
        }
        return [R_5, R_10, R_20, NDCG_5, NDCG_10, NDCG_20, MRR_5, MRR_10, MRR_20], str(post_fix)

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        for k in [5, 10, 15, 20,100]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HIT@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "HIT@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "HIT@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3]),
            "HIT@100": '{:.4f}'.format(recall[4]), "NDCG@100": '{:.4f}'.format(ndcg[4]),
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3],recall[4], ndcg[4]], str(post_fix)
    def get_full_sort_score_user_avg(self, epoch, answers, pred_list, user_list):
 
        user_metrics = defaultdict(list)

        for i in range(len(user_list)):
            u = user_list[i]
            pred = pred_list[i:i+1]
            ans = answers[i:i+1]

            for k in [5, 10, 20,100]:
                r = recall_at_k(ans, pred, k)
                n = ndcg_k(ans, pred, k)
                user_metrics[(u, k)].append((r, n))

        recall_user_avg = {}
        ndcg_user_avg = {}

        for k in [5, 10, 20,100]:
            recalls = []
            ndcgs = []
            users = set(user_list)

            for u in users:
                vals = user_metrics[(u, k)]
                if len(vals) == 0:
                    continue
                r_u = np.mean([v[0] for v in vals])
                n_u = np.mean([v[1] for v in vals])
                recalls.append(r_u)
                ndcgs.append(n_u)

            recall_user_avg[k] = np.mean(recalls)
            ndcg_user_avg[k] = np.mean(ndcgs)

        post_fix = {
            "Epoch": epoch,
            "UserAvg_HIT@5": '{:.4f}'.format(recall_user_avg[5]),
            "UserAvg_NDCG@5": '{:.4f}'.format(ndcg_user_avg[5]),
            "UserAvg_HIT@10": '{:.4f}'.format(recall_user_avg[10]),
            "UserAvg_NDCG@10": '{:.4f}'.format(ndcg_user_avg[10]),
            "UserAvg_HIT@20": '{:.4f}'.format(recall_user_avg[20]),
            "UserAvg_NDCG@20": '{:.4f}'.format(ndcg_user_avg[20]),
            "UserAvg_HIT@100": '{:.4f}'.format(recall_user_avg[100]),
            "UserAvg_NDCG@100": '{:.4f}'.format(ndcg_user_avg[100]),
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return  [recall_user_avg[5], ndcg_user_avg[5], recall_user_avg[10], ndcg_user_avg[10], recall_user_avg[20], ndcg_user_avg[20],recall_user_avg[100], ndcg_user_avg[100]],post_fix
    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name))

    def cross_entropy(self,seq_out, pos_ids, neg_ids):
        # [batch seq_len hidden_size]
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)

        # [batch hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(1))
        neg = neg_emb.view(-1, neg_emb.size(1))
        seq_emb = seq_out.view(-1, self.args.hidden_size)  # [batch hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1)  # [batch]
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0)).float()  # [batch]
        loss = torch.sum(
            - torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget -
            torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget) 

        return loss
    def cross_entropy_fusion(self,seq_out, pos_ids, neg_ids):
        # [batch seq_len hidden_size]
        pos_emb = self.model.item_embeddings(pos_ids)+self.model.external_item_embs[pos_ids]
        neg_emb = self.model.item_embeddings(neg_ids)+self.model.external_item_embs[neg_ids]

        # [batch hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(1))
        neg = neg_emb.view(-1, neg_emb.size(1))
        seq_emb = seq_out.view(-1, self.args.hidden_size)  # [batch hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1)  # [batch]
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0)).float()  # [batch]
        loss = torch.sum(
            - torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget -
            torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget) 

        return loss
    def bpr_loss(self, seq_out, pos_ids, neg_ids):
  
        pos_emb = self.model.item_embeddings(pos_ids)  # [batch, hidden_size]
        neg_emb = self.model.item_embeddings(neg_ids)  # [batch, hidden_size]
        

        pos_logits = torch.sum(pos_emb * seq_out, -1)  # [batch]
        neg_logits = torch.sum(neg_emb * seq_out, -1)  # [batch]
        

        istarget = (pos_ids > 0).float()  # [batch]
        
  
        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * istarget
        
        loss = torch.sum(loss) / torch.sum(istarget)
        
        return loss

    def bpr_loss_fusion(self, seq_out, pos_ids, neg_ids):
 
        pos_emb = self.model.item_embeddings(pos_ids)+self.model.external_item_embs[pos_ids]  # [batch, hidden_size]
        neg_emb = self.model.item_embeddings(neg_ids)+self.model.external_item_embs[neg_ids]  # [batch, hidden_size]
        
       
        pos_logits = torch.sum(pos_emb * seq_out, -1)  # [batch]
        neg_logits = torch.sum(neg_emb * seq_out, -1)  # [batch]
        
    
        istarget = (pos_ids > 0).float()  # [batch]
        

        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-24) * istarget
        

        loss = torch.sum(loss) / torch.sum(istarget)
        
        return loss
    def full_softmax_ce(self, seq_out, pos_ids,neg_ids):

        batch_size = seq_out.size(0)
        device = seq_out.device


        all_item_embs = self.model.item_embeddings.weight  # [num_items, hidden_size]

        logits = torch.matmul(seq_out, all_item_embs.t())


        target = pos_ids

      
        loss = F.cross_entropy(logits, target)

        return loss

    def batch_softmax_ce(self, seq_out, pos_ids, neg_ids):

        batch_size = seq_out.size(0)
        device = seq_out.device
        all_item_embs = self.model.item_embeddings.weight  # [num_items, hidden_size]

        concat_tensor = torch.cat([pos_ids, neg_ids.flatten()], dim=0).to(device)
        unique_ids = torch.unique(concat_tensor)  
        num_unique = unique_ids.size(0)

    
        unique_embs = all_item_embs[unique_ids]  

        logits = torch.matmul(seq_out, unique_embs.t())  # [B, H] @ [H, num_unique] = [B, num_unique]

       
        pos_ids_expand = pos_ids.unsqueeze(1) 
        match_mask = (unique_ids == pos_ids_expand)  
        target = match_mask.nonzero(as_tuple=True)[1]  
        target = target.long().to(device) 


        loss = F.cross_entropy(logits, target)

        return loss

    def predict_full(self, seq_out,model=None,ids=None):
        if model is None:
            if self.args.backbone=="SASRec_Fusion":
                test_item_emb = self.model.item_embeddings.weight+self.model.external_item_embs
            else:
            # [item_num hidden_size]
                test_item_emb = self.model.item_embeddings.weight
        else:
            if self.args.backbone=="SASRec_Fusion":
                test_item_emb = model.item_embeddings.weight+model.external_item_embs
            else:
            # [item_num hidden_size]
                # print('model:')
                test_item_emb = model.item_embeddings.weight
        if ids is not None:
            test_item_emb=test_item_emb[ids]

        # [batch hidden_size ]
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))

        return rating_pred
        

def batch_min_max_normalize(tensor):


    min_vals = tensor.min(dim=1, keepdim=True)[0]
    max_vals = tensor.max(dim=1, keepdim=True)[0]

    denominator = max_vals - min_vals
    denominator = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
    

    normalized_tensor = (tensor - min_vals) / denominator
    
    return normalized_tensor

def exp_positive(tensor):
    mean_vals = tensor.mean(dim=1, keepdim=True)[0]
    pos_tensor = torch.exp(tensor - mean_vals)
    return pos_tensor





import torch
import torch.nn.functional as F



def sample_topk(
    logits: torch.Tensor,
    temperature: float = 1.0,
    num_samples: int = 1,
    use_sigmoid: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    assert logits.dim() == 2, "logits must be 2D tensor [B, L]"
    assert temperature > 0, "temperature must be greater than 0"
    assert num_samples >= 1, "num_samples must be at least 1"
    assert num_samples <= logits.shape[1], f"num_samples({num_samples}) can't exceed logits length({logits.shape[1]})"
    
    B, L = logits.shape
    logits_scaled = logits / temperature
    if use_sigmoid:
        probs = F.sigmoid(logits_scaled)
    else:
        probs = F.softmax(logits_scaled, dim=1)
    _, sampled_ids = torch.topk(probs, num_samples, dim=1)
    log_probs = torch.log(probs + 1e-20)
    sampled_log_probs = torch.gather(log_probs, dim=1, index=sampled_ids)
    
    return sampled_ids, sampled_log_probs



def sample_probabilistic(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    num_samples: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    assert logits.dim() == 2, "logits must be 2D tensor [B, L]"
    assert temperature > 0, "temperature must be greater than 0"
    assert 0.0 < top_p <= 1.0, "top_p must be in (0, 1]"
    assert num_samples >= 1, "num_samples must be at least 1"
    
    B, L = logits.shape
    logits_scaled = logits / temperature

    if top_k > 0:
        top_k = min(top_k, L)
        values, indices = torch.topk(logits_scaled, top_k, dim=1)
        filtered_logits = torch.full_like(logits_scaled, float("-inf"))
        filtered_logits.scatter_(1, indices, values)
        logits_scaled = filtered_logits

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True, dim=1)
        probs = F.softmax(sorted_logits, dim=1)
        cumulative_probs = torch.cumsum(probs, dim=1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits_scaled = torch.full_like(logits_scaled, float("-inf"))
        logits_scaled.scatter_(1, sorted_indices, sorted_logits)

    probs = F.softmax(logits_scaled, dim=1)
    sampled_ids = torch.multinomial(probs, num_samples=num_samples, replacement=False)
    log_probs = torch.log(probs + 1e-20)
    sampled_log_probs = torch.gather(log_probs, dim=1, index=sampled_ids)
    
    return sampled_ids, sampled_log_probs



def sample_mixed(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    n_sample: int = 1,
    topk_num: int = 1,
    use_sigmoid: bool = False,
    positive_items: torch.Tensor = None  
) -> tuple[torch.Tensor, torch.Tensor]:

    assert logits.dim() == 2, "logits must be 2D tensor [B, L]"
    assert temperature > 0, "temperature must be greater than 0"
    assert 0.0 < top_p <= 1.0, "top_p must be in (0, 1]"
    B, L = logits.shape
    device = logits.device


    force_sample = positive_items is not None
    if force_sample:
        assert positive_items.shape == (B,), f"positive_items must be [B], got {positive_items.shape}"
        assert (positive_items >= 0) & (positive_items < L), "positive_items elements must be valid indices [0, L-1]"
        assert n_sample > topk_num + 1, f"n_sample({n_sample}) must > topk_num({topk_num})+1 (force sample)"
        assert n_sample <= L, f"n_sample({n_sample}) can't exceed logits length({L})"
       
        positive_items = positive_items.long().to(device).unsqueeze(1)  # [B] → [B,1]
        force_num = 1  
    else:
        assert n_sample > topk_num, "n_sample(total) must be greater than topk_num(first stage)"
        assert topk_num >= 1, "topk_num must be at least 1"
        assert n_sample <= L, f"n_sample({n_sample}) can't exceed logits length({L})"
        force_num = 0

    
    logits_scaled = logits / temperature  
    if use_sigmoid:
        global_probs = F.sigmoid(logits_scaled)  
    else:
        global_probs = F.softmax(logits_scaled, dim=1) 
    global_probs = global_probs + 1e-20  

   
    sampled_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    force_log_probs = torch.tensor([], dtype=torch.float32, device=device)
    if force_sample:

        sampled_mask.scatter_(dim=1, index=positive_items, src=torch.ones_like(positive_items, dtype=torch.bool))
     
        force_log_probs = torch.log(torch.gather(global_probs, dim=1, index=positive_items))

 
    remaining_probs = global_probs.masked_fill(sampled_mask, 0.0)  
    
    topk_vals, topk_ids = torch.topk(remaining_probs, topk_num, dim=1)
    topk_log_probs = torch.log(topk_vals)

    sampled_mask.scatter_(dim=1, index=topk_ids, src=torch.ones_like(topk_ids, dtype=torch.bool))
    remaining_probs = global_probs.masked_fill(sampled_mask, 0.0)  

 
    if top_k > 0:
        top_k = min(top_k, L - force_num - topk_num)  
        if top_k > 0:
            topk_vals_remaining, topk_indices_remaining = torch.topk(remaining_probs, top_k, dim=1)
            remaining_probs = torch.zeros_like(remaining_probs)
            remaining_probs.scatter_(1, topk_indices_remaining, topk_vals_remaining)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(remaining_probs, descending=True, dim=1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=1)
        filter_mask = cumulative_probs > top_p
        filter_mask[:, 0] = False  
        sorted_probs = sorted_probs.masked_fill(filter_mask, 0.0)
        remaining_probs = torch.zeros_like(remaining_probs)
        remaining_probs.scatter_(1, sorted_indices, sorted_probs)

   
    prob_sample_num = n_sample - force_num - topk_num   
    prob_ids = torch.tensor([], dtype=torch.long, device=device)
    prob_log_probs = torch.tensor([], dtype=torch.float32, device=device)
    if prob_sample_num > 0:
        prob_ids = torch.multinomial(remaining_probs, num_samples=prob_sample_num, replacement=False)
        prob_log_probs = torch.log(torch.gather(global_probs, dim=1, index=prob_ids))

    concat_parts = []
    log_prob_parts = []
    if force_sample:
        concat_parts.append(positive_items)
        log_prob_parts.append(force_log_probs)
    concat_parts.extend([topk_ids, prob_ids])
    log_prob_parts.extend([topk_log_probs, prob_log_probs])
    
    final_sampled_ids = torch.cat(concat_parts, dim=1)
    final_sampled_log_probs = torch.cat(log_prob_parts, dim=1)

    return final_sampled_ids, final_sampled_log_probs



def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    num_samples: int = 1,
    Top_sample: bool = False,
    use_sigmoid: bool = False,
    mix_sample: bool = False,
    topk_num: int = 1,
    posive_items: torch.Tensor = None,  
):
    # 基础断言
    assert logits.dim() == 2, "logits must be [B, L]"
    assert temperature > 0
    assert 0.0 < top_p <= 1.0
    assert num_samples >= 1
    B, L = logits.shape
    device = logits.device

    positive_items = posive_items


    force_sample = positive_items is not None
    if force_sample:
     
        assert positive_items.shape == (B,), f"posive_items must be shape [B], got {positive_items.shape}"
        assert (positive_items >= 0).all() and (positive_items < L).all(), \
            f"posive_items elements must be in [0, {L-1}], got invalid indices"
        assert num_samples >= 1, "num_samples must be at least 1 when using posive_items"
      
        positive_items = positive_items.long().to(device)
    
        sampled_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
        sampled_mask.scatter_(1, positive_items.unsqueeze(1), True)
    else:
        sampled_mask = None


    if Top_sample:
        
        raw_topk_ids, raw_topk_log_probs = sample_topk(
            logits, temperature, num_samples, use_sigmoid
        )
        if not force_sample:
            return raw_topk_ids, raw_topk_log_probs
     
        positive_unsq = positive_items.unsqueeze(1)  # [B,1]
       
        is_force_in_topk = (raw_topk_ids == positive_unsq).any(dim=1, keepdim=True)
 
        final_topk_ids = torch.where(
            is_force_in_topk,
            raw_topk_ids,
            torch.cat([raw_topk_ids[:, :-1], positive_unsq], dim=1)
        )
 
        logits_scaled = logits / temperature
        probs = F.sigmoid(logits_scaled) if use_sigmoid else F.softmax(logits_scaled, dim=1)
        # probs += 1e-20
        final_topk_log_probs = torch.log(torch.gather(probs, 1, final_topk_ids))
        return final_topk_ids, final_topk_log_probs

    elif mix_sample:
        return sample_mixed(
            logits=logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            n_sample=num_samples,
            topk_num=topk_num,
            use_sigmoid=use_sigmoid,
            positive_items=positive_items
        )

 
    else:
        if not force_sample:
            return sample_probabilistic(logits, temperature, top_k, top_p, num_samples)
        

        logits_scaled = logits / temperature

        if top_k > 0:
            top_k = min(top_k, L)
            values, indices = torch.topk(logits_scaled, top_k, dim=1)
            filtered_logits = torch.full_like(logits_scaled, float("-inf"))
            filtered_logits.scatter_(1, indices, values)
            logits_scaled = filtered_logits
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True, dim=1)
            probs = F.softmax(sorted_logits, dim=1)
            cumulative_probs = torch.cumsum(probs, dim=1)
            sorted_mask = cumulative_probs > top_p
            sorted_mask[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
            logits_scaled = torch.full_like(logits_scaled, float("-inf"))
            logits_scaled.scatter_(1, sorted_indices, sorted_logits)
     
        probs = F.softmax(logits_scaled, dim=1) + 1e-20
        probs = probs.masked_fill(sampled_mask, 0.0)  
        remaining_sample_num = num_samples - 1
       
        remaining_ids = torch.multinomial(probs, num_samples=remaining_sample_num, replacement=False)

        positive_unsq = positive_items.unsqueeze(1)
        final_ids = torch.cat([positive_unsq, remaining_ids], dim=1)
        final_log_probs = torch.log(torch.gather(probs + sampled_mask * (probs.max(dim=1, keepdim=True)[0] + 1e-20), 1, final_ids))
        return final_ids, final_log_probs

def grpo_onpolicy(
    model,
    ref_model,
    sequence_output,
    pre_embs,
    item_embs,
    predict_full,
    optimizer,
    scheduler,
    batch_size=64, 
    temperature=1.0,
    top_k=50,
    top_p=0.95,
    num_samples=1,
    kl_coef=0.1,
    clip_eps=0.2,
    device='cuda',
    rec_loss=None,
    r=0.01,
    positive_items=None,
    TopK_sample=False,
    mix_sample=False,
    topk_num=0,
    use_sigmoid=False,
    use_bath_softmax=False, 
    negative_items=None,
    use_pos_reward=False,
    force_pos_sample=False,
    use_item_target=False,
    ref_reward=False,
    use_Advantage=True,
):
    """
    Off-policy GRPO update (FULL BATCH)
    - no mini-batch
    - single backward & optimizer step
    """
    B = sequence_output.size(0)

    # --------------------------------------------------
    # 1. old policy log-probs（behavior policy）
    # --------------------------------------------------
    if use_bath_softmax:
      
        unique_ids = torch.unique(positive_items)
    num_samples=min(num_samples,unique_ids.shape[0])

    if use_bath_softmax:
        logits = predict_full(sequence_output,ids=unique_ids)
        sample_ids, current_log_probs = sample_logits(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            num_samples=num_samples,
            Top_sample=TopK_sample,
            mix_sample=mix_sample,
            topk_num=topk_num,
            posive_items=positive_items  if force_pos_sample else None,
        )
    else:
        logits = predict_full(sequence_output)
        sample_ids, current_log_probs = sample_logits(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            num_samples=num_samples,
            Top_sample=TopK_sample,
            use_sigmoid=use_sigmoid,
            mix_sample=mix_sample,
            topk_num=topk_num,
            posive_items=positive_items  if force_pos_sample else None,
        )
    sample_ids = sample_ids.to(device)
    current_log_probs = current_log_probs.to(device)


    if use_bath_softmax:
        pred_item_embeddings = item_embs[unique_ids[ sample_ids]] 
    else:
        pred_item_embeddings = item_embs[sample_ids]              # [B, S, D]
    if use_item_target:
        pre_embs_exp=item_embs[positive_items.view(-1,1)] #[B,1,D]
    else:
        pre_embs_exp = pre_embs.unsqueeze(1)                      # [B, 1, D]
    reward = F.cosine_similarity(pred_item_embeddings, pre_embs_exp, dim=-1)
    

    with torch.no_grad():
        if use_bath_softmax:
            ref_logits = predict_full(sequence_output, ref_model,unique_ids)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
            ref_softmax_probs=F.softmax(ref_logits, dim=-1)
        else:
            ref_logits = predict_full(sequence_output, ref_model)
            if use_sigmoid:
                ref_log_probs=F.logsigmoid(ref_logits)
            else:
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)
            ref_softmax_probs=F.softmax(ref_logits, dim=-1)   
        ref_logp = torch.gather(ref_log_probs, dim=-1, index=sample_ids)
        ref_probs=torch.gather(ref_softmax_probs, dim=-1, index=sample_ids)
    if positive_items is not None and use_pos_reward:  
        positive_items = positive_items.unsqueeze(1)
        if use_bath_softmax: 
            reward_acc = unique_ids[sample_ids] == positive_items
        else:
            reward_acc = sample_ids == positive_items
      
        group_max_reward = reward.max(dim=1, keepdim=True)[0]
        group_max_reward = group_max_reward.repeat(1,num_samples) 
       
        reward[reward_acc] = group_max_reward[reward_acc]

    if ref_reward:
        reward=reward*ref_probs 

    r_mean = reward.mean(dim=1, keepdim=True).detach()
    r_std = reward.std(dim=1, keepdim=True).detach() + 1e-8
    A = (reward - r_mean) / r_std

    pg_loss=(-A.detach()*current_log_probs).mean()
 

    model.eval()
    if use_bath_softmax:
        model_logits = predict_full(sequence_output,model,unique_ids)
        model_log_probs = F.log_softmax(model_logits, dim=-1)
    else:
        model_logits = predict_full(sequence_output,model)
        if use_sigmoid:
            model_log_probs = F.logsigmoid(model_logits)
        else:
            model_log_probs = F.log_softmax(model_logits, dim=-1)
    model_logp = torch.gather(model_log_probs, dim=-1, index=sample_ids)
 
    ratio = torch.exp(model_logp - ref_logp)
    kl_k3 = (ratio - 1 - (model_logp - ref_logp)).mean(dim=-1)
    kl_loss = kl_k3.mean()
    model.train()
    # --------------------------------------------------
    # 7. total loss & update
    # --------------------------------------------------
    grpo_loss = pg_loss + kl_coef * kl_loss
    if rec_loss is not None:
    

        loss=rec_loss+r*grpo_loss
    else:
        loss=grpo_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()      
    return (
        loss.item(),
        pg_loss.item(),
        kl_loss.item(),
        r_mean.mean().item(),
        r_std.mean().item(),
    
     
        scheduler.get_lr()[0],
        A.mean().item(),
        A.std().mean().item(),
     
    )

class FinetuneTrainer(Trainer):
    def __init__(self, model,
                 train_dataloader, 
                 eval_dataloader,
                 test_dataloader, args,filter_data_loader=None,notfilter_data_loader=None,filter_test_loader=None,notfilter_test_loader=None):
        super(FinetuneTrainer, self).__init__(
            model,
            train_dataloader,
            eval_dataloader,
            test_dataloader, args,filter_data_loader,notfilter_data_loader,filter_test_loader,notfilter_test_loader
        )
        if self.args.loss_type=="BCE":
            self.fusion_loss=self.cross_entropy_fusion
            self.loss = self.cross_entropy
        elif self.args.loss_type=="BPR":
            self.fusion_loss=self.bpr_loss_fusion
            self.loss = self.bpr_loss
        elif self.args.loss_type=="CROSSALL":
            self.loss=self.full_softmax_ce
        elif self.args.loss_type=="CROSSBATCH":
            self.loss=self.batch_softmax_ce
            
        # add padding vector
        print('download item embedding from: ',args.items_embs_path)
        raw_item_embs = np.load(args.items_embs_path)    # shape: [N, H]

        # convert to torch tensor
        item_embs = torch.tensor(raw_item_embs, dtype=torch.float32)
        print("item_embs:", item_embs.shape)
        # create padding vector [1, H]
        pad = torch.zeros(1, item_embs.shape[1], dtype=torch.float32)

        # new item embedding matrix: [N+1, H]
        item_embs = torch.cat([pad, item_embs], dim=0)

        self.item_embs = item_embs.to(torch.cuda.current_device())
        if self.args.auxloss=="grpo":
            self.ref_model = type(self.model)(args)  
            
            self.ref_model.load_state_dict(self.model.state_dict()) 
            self.global_step=0
            self.scheduler=WarmupCosineScheduler(self.optim,self.args.lr,total_steps=self.args.total_step,warmup_steps=int(self.args.warm_up*self.args.total_step))

    def fix_model_layers(self):
       
        for param in self.model.item_embeddings.parameters():
            param.requires_grad = False

     
        for param in self.model.position_embeddings.parameters():
            param.requires_grad = False

        
        for param in self.model.LayerNorm.parameters():
            param.requires_grad = False

       
        for i, layer in enumerate(self.model.item_encoder.layer):  
           
            if i < len(self.model.item_encoder.layer) - 1:
                for param in layer.parameters():
                    param.requires_grad = False  
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = Adam([p for p in self.model.parameters() if p.requires_grad],lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)
    def ref_model_reset(self):
        self.ref_model.load_state_dict(self.model.state_dict()) 
        if self.cuda_condition:
            self.ref_model.cuda()
        for param in self.ref_model.parameters():
            param.requires_grad = False
        self.ref_model.eval()

    def early_stop_set(self):
        print('in the model,earlystoping save path:',self.args.checkpoint_path)
        self.early_stopping = EarlyStopping(self.args.checkpoint_path, patience=self.args.early_stop_step, verbose=True,decline=self.args.decline)

    def iteration(self, epoch, dataloader, full_sort=False, train=True):

        str_code = "train" if train else "test"

        # Setting the tqdm progress bar

        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}", colour="#00ff00")
        if train:
            self.model.train()
            avg_loss = 0.0
            rec_avg_loss = 0.0
            sim_avg_loss=0.0
            tar_avg_loss=0.0
            rewards=0.0
            reward_means=0.0
            reward_std=0.0
           
            for i, batch in rec_data_iter:
                # 0. batch_data will be sent into the device(GPU or CPU)
                batch = tuple(t.to(self.device) for t in batch)
                if self.args.auxloss!="ori":
                    user_id, input_ids, target_pos, target_neg, _, _,pre_embs = batch
                else:
                    user_id, input_ids, target_pos, target_neg, _, _ = batch
                # Binary cross_entropy
                if self.args.backbone == 'Narm':
                    sequence_output = self.model.finetune(input_ids)
                else :
                    sequence_output = self.model.finetune(input_ids)[:, -1, :]

                if self.args.backbone=="SASRec_Fusion":
                    # sequence_output=self.model.fusion(sequence_output,pre_embs[:,:self.args.hidden_size]
                    sequence_output=self.model.fusion_u(sequence_output,pre_embs)
                if self.args.CL_type=='Radical':
                    if self.args.neg_sampler=="DNS":
                        
                        if epoch >= self.args.start_epoch:
                            with torch.no_grad():
                                target_neg = self._DNS(target_neg, sequence_output, self.args.M)
                        else:
                            with torch.no_grad():
                                target_neg = self._random_neg_sampling(target_neg, sequence_output)
                                
                    elif self.args.neg_sampler=="Uniform":
                        target_neg = target_neg
                elif self.args.CL_type=="Gentle":
                    _, s = generate_scaled_fx(k=self.args.K, size=200)
                    topk = int(self.args.item_size * (1 - s[epoch]))   
                    if topk <= int(self.args.item_size * 0.005):
                        topk = int(self.args.item_size * 0.005)
                    rating_pred = self.predict_full(sequence_output)
                    with torch.no_grad():
                        target_neg = self._CL_Gentle(rating_pred, target_pos, input_ids, topk)

                if self.args.backbone=="SASRec_Fusion":
                    rec_loss=self.bpr_loss_fusion(sequence_output, target_pos, target_neg)
                else:    
                    # print("compuate loss...")    
                    rec_loss=self.loss(sequence_output, target_pos, target_neg)
                # print(self.args.auxloss) 

                if self.args.auxloss=="grpo":
                    

                    if self.global_step==0:
                        self.ref_model_reset()
                        self.early_stop_set()
                        # self.fix_model_layers()
                        sample_metrics, sample_log = self.valid(epoch, full_sort=True)
                        print(sample_metrics[-1:])# NDCG20
                        if self.args.both_eval:
                            sample_metrics_filter, sample_log_filter = self.valid(epoch, full_sort=True,filter=True)
                            sample_metrics_not, sample_log_not = self.valid(epoch, full_sort=True,notfilter=True)
                        # "all_data","filter_data","not_filter_data"
                        if self.args.val_dataset=='all_data':
                            self.early_stopping(np.array(sample_metrics[-1:]), self.model)
                        if self.args.val_dataset=='filter_data':
                            self.early_stopping(np.array(sample_metrics_filter[-1:]), self.model)
                        if self.args.val_dataset=='not_filter_data':
                            self.early_stopping(np.array(sample_metrics_not[-1:]), self.model)

                        if self.early_stopping.early_stop:
                            # print("Early stopping")
                            # Epoch = epoch
                            if self.args.alternate_train:
                                self.args.auxloss="train_rec"
                                self.early_stopping.counter=0
                                print("turn")
                            else:
                                print("Early stopping")
                                break
                        self.model.train()

                    avg_sim_loss, avg_pg_loss, avg_kl_loss,avg_reward,avg_reward_std,lr,a_mean,a_std=grpo_onpolicy(
                        self.model,self.ref_model,sequence_output,pre_embs,
                        self.item_embs,
                        self.predict_full,
                        self.optim,
                        self.scheduler,
                        batch_size=self.args.mini_batch,
                        temperature=self.args.temperature,
                        top_k=self.args.top_k,
                        top_p=self.args.top_p,
                        num_samples=self.args.num_samples,
                        kl_coef=self.args.kl_coef,
                        clip_eps=self.args.clip_eps,device='cuda',
                        rec_loss=rec_loss if self.args.r!=0 else None,
                        r=self.args.r,
                        positive_items=target_pos if self.args.use_pos_reward or self.args.use_batch_softmax  or self.args.force_pos_sample or self.args.use_item_target else None,
                        TopK_sample= self.args.Topk_sample,
                        mix_sample=self.args.mix_sample,
                        topk_num=self.args.topk_num,
                        use_sigmoid= self.args.use_sigmoid,
                        use_bath_softmax=self.args.use_batch_softmax,
                        negative_items=target_neg if self.args.use_batch_softmax else None,
                        use_pos_reward=self.args.use_pos_reward,
                        force_pos_sample= self.args.force_pos_sample,
                        use_item_target=self.args.use_item_target,
                        ref_reward=self.args.ref_reward,
                        use_Advantage=self.args.use_Advantage,
                        )
                    self.global_step+=1
                    
                    post_fix = {
                        "global_step":self.global_step,
                        "epoch": epoch,
                        # "loss": '{:.4f}'.format(avg_loss / len(rec_data_iter)),
                        # "rec_loss": '{:.4f}'.format(rec_avg_loss / len(rec_data_iter)),
                        "sim_loss": '{:.6f}'.format(avg_sim_loss),
                        "pg_loss": '{:.6f}'.format(avg_pg_loss),
                        "kl_loss":  '{:.6f}'.format(avg_kl_loss),
                        "reward": '{:.6f}'.format(avg_reward),
                        "reward_std": '{:.6f}'.format(avg_reward_std),
                        "advantage_mean":'{:.6f}'.format(a_mean),
                        "advantage_std":'{:.6f}'.format(a_std),
                        "lr": '{:.6f}'.format(lr),
                    }
                    if (self.global_step + 1) % self.args.log_freq == 0:
                        print(str(post_fix))
                        with open(self.args.log_file, 'a') as f:
                            f.write(str(post_fix) + '\n')
                    if self.global_step %self.args.eval_freq==0:

                        sample_metrics, sample_log = self.valid(epoch, full_sort=True)
                        print(sample_metrics[-1:])# NDCG20
                        if self.args.both_eval:
                            sample_metrics_filter, sample_log_filter = self.valid(epoch, full_sort=True,filter=True)
                            sample_metrics_not, sample_log_not = self.valid(epoch, full_sort=True,notfilter=True)
                        #"all_data","filter_data","not_filter_data"
                        if self.args.val_dataset=='all_data':
                            self.early_stopping(np.array(sample_metrics[-1:]), self.model)
                        if self.args.val_dataset=='filter_data':
                            self.early_stopping(np.array(sample_metrics_filter[-1:]), self.model)
                        if self.args.val_dataset=='not_filter_data':
                            self.early_stopping(np.array(sample_metrics_not[-1:]), self.model)

                        if self.early_stopping.early_stop:
                            # print("Early stopping")
                            # Epoch = epoch
                            if self.args.alternate_train:
                                self.args.auxloss="train_rec"
                                self.early_stopping.counter=0
                                print("turn")
                            else:
                                print("Early stopping")
                                break
                        self.model.train()
                    
                    continue
                if self.args.auxloss=="train_rec":
                    self.rec_optim.zero_grad()
                    rec_loss.backward()
                    self.rec_optim.step()
                    self.global_step+=1
                    post_fix = {
                        "global_step":self.global_step,
                        "epoch": epoch,
                        # "loss": '{:.4f}'.format(avg_loss / len(rec_data_iter)),
                        "rec_loss": '{:.4f}'.format(rec_loss.item()),
                        "sim_loss": '{:.6f}'.format(0),
                        "pg_loss": '{:.6f}'.format(0),
                        "kl_loss":  '{:.6f}'.format(0),
                        "reward": '{:.6f}'.format(0),
                        "reward_std": '{:.6f}'.format(0),
                        "lr": '{:.6f}'.format(self.args.lr),
                    }
                    if (self.global_step + 1) % self.args.log_freq == 0:
                        print(str(post_fix))
                    with open(self.args.log_file, 'a') as f:
                        f.write(str(post_fix) + '\n')


                    if self.global_step %(self.args.eval_freq*10)==0:
                        sample_metrics, sample_log = self.valid(epoch, full_sort=True)
                        print(sample_metrics[-1:])# NDCG20
                        self.early_stopping(np.array(sample_metrics[-1:]), self.model)
                        if self.early_stopping.early_stop:
                            print("turn")
                            # Epoch = epoch
                            if self.args.alternate_train:
                                self.args.auxloss="grpo"
                                self.early_stopping.counter=0
                                self.early_stopping.early_stop=False
                    continue

                if self.args.auxloss=="rl":
                    rating_pred = self.predict_full(sequence_output)  # [B, num_items]
                    topk = self.args.topk  
                    _, batch_pred_list = torch.topk(rating_pred, k=topk, dim=-1)  
                    pred_item_embeddings = self.item_embs[batch_pred_list]
                    pre_embs_exp = pre_embs.unsqueeze(1)
                
                    cos_sim = F.cosine_similarity(pred_item_embeddings, pre_embs_exp, dim=-1)
                    if self.args.topkk==0:
                       

                        action_probs = torch.gather(rating_pred, dim=1, index=batch_pred_list)
                        action_probs =F.softmax(action_probs, dim=1)
                      
                        
               
                        log_prob = torch.log(action_probs + 1e-10)  # [B, topk]
                        # print(cos_sim)
                        reward = F.softmax(cos_sim, dim=1)  # [B, K]
                        # print(reward)
                        click_matrix = log_prob * reward   # [B, K]
                        per_sample_score = click_matrix.mean(dim=1)   # [B]
                        sim_loss = - per_sample_score.mean()
                    else:
                        topkk = self.args.topkk
                        top_values, top_indices = torch.topk(cos_sim, k=topkk, dim=-1)   # [B, topkk]
                        mask = torch.zeros_like(cos_sim, dtype=torch.bool)               # [B, topk]
                        mask.scatter_(1, top_indices, True)                            
                        reward = F.softmax(cos_sim, dim=1)  # [B, K]
                        
                        action_probs = torch.gather(rating_pred, dim=1, index=batch_pred_list)
                        # action_probs =batch_min_max_normalize(action_probs)
                        action_probs =F.softmax(action_probs)
                        # action_probs =torch.sigmoid(action_probs)
                        log_prob = torch.log(action_probs + 1e-10)
                        click_matrix = log_prob * reward   # [B, K]
                        per_sample_score = (click_matrix*mask).sum(dim=1) / topkk   # [B]
                        sim_loss = - per_sample_score.mean()   

                if self.args.target_rl:
                        target_pos_last=target_pos.unsqueeze(1)
                        # target_pos_last=target_pos
                        target_item_embeddings = self.item_embs[target_pos_last]#[B,H]
                        pre_embs_exp = pre_embs.unsqueeze(1)
                        cos_sim = F.cosine_similarity(target_item_embeddings, pre_embs_exp, dim=-1)#[B,1]
                        target_probs = F.softmax(rating_pred, dim=-1)
                        target_action_probs = torch.gather(target_probs, dim=1, index=target_pos_last)#[B]
                        target_log_probs= torch.log(target_action_probs + 1e-10)
                        if self.args.target_logit:
                            target_per_sample_score= target_log_probs
                            target_loss = - target_per_sample_score.mean()
                            loss=rec_loss+self.args.target_r*target_loss
                            # loss=target_loss
                        else:
                            target_per_sample_score= target_log_probs * cos_sim
                            target_loss = - target_per_sample_score.mean()
                        # print(target_loss)
                            loss=rec_loss+self.args.r*sim_loss+self.args.target_r*target_loss
                        tar_avg_loss+=target_loss.item()
                        
                elif self.args.auxloss=="rl":
                        loss=rec_loss+self.args.r*sim_loss
                        sim_avg_loss+=sim_loss.item()
                elif self.args.auxloss=="rl_sample":
                        loss=sim_loss
                        sim_avg_loss+=sim_loss.item()
                        rewards+=reward.mean().item()
                        reward_means+=r_mean.mean().item()
                        reward_std+=r_var.mean().item()
                else:
                    loss=rec_loss
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                avg_loss += loss.item()
                rec_avg_loss+=rec_loss.item()
                rec_data_iter.set_postfix(loss=loss.item())

            post_fix = {
                "epoch": epoch,
                "loss": '{:.4f}'.format(avg_loss / len(rec_data_iter)),
                "rec_loss": '{:.4f}'.format(rec_avg_loss / len(rec_data_iter)),
                "sim_loss": '{:.4f}'.format(sim_avg_loss / len(rec_data_iter)),
                "tar_loss": '{:.4f}'.format(tar_avg_loss / len(rec_data_iter)),
                "reward": '{:.4f}'.format(rewards / len(rec_data_iter)),
                "reward_means": '{:.4f}'.format(reward_means / len(rec_data_iter)),
                "reward_std": '{:.4f}'.format(reward_std / len(rec_data_iter)),
            }

            if (epoch + 1) % self.args.log_freq == 0:
                print(str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

        else:
            self.model.eval()

            pred_list = None
            score_list = None  
            if full_sort:
                answer_list = None
                user_list = None 
                ks = [5, 10, 20, 100]
               
                if self.args.eval_sim:
                    max_sim_dict = {k: [] for k in ks}
                for i, batch in rec_data_iter:
              
                    batch = tuple(t.to(self.device) for t in batch)
                    if self.args.auxloss!="ori" and self.args.backbone=="SASRec_Fusion" and self.args.fusion:

                        user_id, input_ids, target_pos, target_neg, answers, _,pre_embs = batch
                    else:
                        user_id, input_ids, target_pos, target_neg, answers, _ = batch
                    if self.args.backbone == 'Narm':
                        recommend_output = self.model.finetune(input_ids)
                    else :
                        recommend_output = self.model.finetune(input_ids)[:, -1, :]

                    if self.args.backbone=="SASRec_Fusion" and self.args.fusion:
                      
                        recommend_output=self.model.fusion_u(recommend_output,pre_embs)
            
                    rating_pred = self.predict_full(recommend_output)

                    rating_pred=F.softmax(rating_pred,dim=-1)
            
                    batch_input_ids = input_ids.cpu().numpy()
                    rating_pred = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_id.cpu().numpy()
                    # rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                    ind = np.argpartition(rating_pred, -100)[:, -100:]
                    arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                    batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]
                    batch_pred_scores = arr_ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]
                    if i == 0:
                        pred_list = batch_pred_list
                        score_list=batch_pred_scores
                        answer_list = answers.cpu().data.numpy()
                        user_list = batch_user_index
                        
                        input_list = batch_input_ids
                    else:
                        pred_list = np.append(pred_list, batch_pred_list, axis=0)
                        score_list = np.append(score_list, batch_pred_scores, axis=0)  
                        answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)
                        user_list = np.append(user_list, batch_user_index, axis=0)
                        
                        input_list = np.append(input_list, batch_input_ids, axis=0)

                sample_metrics, sample_log = self.get_full_sort_score(epoch, answer_list, pred_list)

                
       

                if self.args.eval_sim:
                    for user_input_ids, user_pred_ids in zip(input_list, pred_list):
                     
                        user_history_ids = user_input_ids[user_input_ids != 0]
                        user_history_ids = user_history_ids[-20:]
                        if len(user_history_ids) == 0:
                            continue
                        
                      
                        user_history_ids = torch.tensor(user_history_ids, dtype=torch.long, device=self.item_embs.device)
                        user_pred_ids = torch.tensor(user_pred_ids, dtype=torch.long, device=self.item_embs.device)
                        
                    
                        history_embs = self.item_embs[user_history_ids] #[len,dim]
                        pred_embs = self.item_embs[user_pred_ids]#[pre,dim]
                        
                        cos_sim_matrix = pred_embs@ history_embs.T  #[pre,len]
                        
                      
                        for k in ks:
                            topk_pred_sim = cos_sim_matrix[:k]
                            max_sim_per_pred = topk_pred_sim.max(dim=1).values
                            # max_sim_per_pred=topk_pred_sim.mean(dim=1)
                            max_sim_dict[k].extend(max_sim_per_pred.cpu().numpy())

                   
                    avg_max_sim_dict = {k: np.mean(v) if len(v) > 0 else 0.0 for k, v in max_sim_dict.items()}
               
                sim_metrics_to_log = {}
                if self.args.eval_sim:
                    for k in ks:
                        metric_name = f'Avg_Max_History_Sim@{k}'
                        # sample_metrics[metric_name] = avg_max_sim_dict[k]
                        # sample_log += f", {metric_name}: {avg_max_sim_dict[k]:.4f}"
            
                        sim_metrics_to_log[metric_name] = float(avg_max_sim_dict[k]) 
                    print(sim_metrics_to_log)
                    log_json_obj = {
            
                        "type": "similarity_metrics",
                        "metrics": sim_metrics_to_log
                    }
                    with open(self.args.log_file, 'a') as f:
                      
                        log_json_obj = {
                            "type": "similarity_metrics",
                            "metrics": sim_metrics_to_log
                        }
                      
                        json_str = json.dumps(log_json_obj)
                        f.write(json_str + '\n')
                if  not self.args.save_eval:
                    return sample_metrics, sample_log
                
                with open(self.args.map_file, 'r', encoding='utf-8') as f:
                    map_dic = json.load(f)
                final_result = []
           
                all_top5_ids = set()   
                all_top10_ids = set()
                all_top20_ids = set()
                all_top100_ids = set()
            
                total_items = len(map_dic)
                if total_items == 0:
                    raise ValueError("Count =0")
                
                for idx in range(len(pred_list)):
                  
                    sample_pred_ids = pred_list[idx] 
                    sample_pred_scores = score_list[idx]  
                    sample_label_id = answer_list[idx][0]  
                    history_ids=[h for h in input_list[idx].tolist() if h!=0]
                    history=[
                        {
                            "title":map_dic[str(h)]["title"],
                            "categories":map_dic[str(h)]["categories"],
                            "brief":map_dic[str(h)]["prompt_response"],
                        }
                        
                        for h in history_ids]
                    
                
                    top5 = []
                    right=0
                    for top_idx in range(self.args.eval_topk):
                        item_id = sample_pred_ids[top_idx]
                        sim_score = float(sample_pred_scores[top_idx])  
                        label = 1 if item_id == sample_label_id else 0
                        
                        if item_id==0:
                            item_str=f"Unknown Item {item_id}"
                        else:
                            item_str = map_dic.get(str(item_id), f"Unknown Item {item_id}")["title"]
                        if item_id!=0:
                            top5.append({
                                "item_str": item_str,
                                "categories":map_dic[str(item_id)]["categories"],
                                "sim_score": sim_score,
                                "label": label,
                                "item_id":int(item_id),
                            })
                        if label==1:
                            right=1

                    label_str = map_dic.get(str(sample_label_id), f"Unknown Item {sample_label_id}")["title"]

                    final_result.append({
                        'index': idx,
                        "history":history,
                        "history_ids":history_ids,
                        "top5": top5,
                        "label": {
                            "title":map_dic[str(sample_label_id)]["title"],
                            "categories":map_dic[str(sample_label_id)]["categories"],
                            "brief":map_dic[str(sample_label_id)]["prompt_response"],
                        }
                        ,
                        "label_id":int(sample_label_id),
                        "right":right,
                    })

                   
                    sample_top5 = sample_pred_ids[:5]    
                    sample_top10 = sample_pred_ids[:10]
                    sample_top20 = sample_pred_ids[:20]
                    sample_top100 = sample_pred_ids[:100]
                    
           
                    all_top5_ids.update(sample_top5)     
                    all_top10_ids.update(sample_top10)
                    all_top20_ids.update(sample_top20)
                    all_top100_ids.update(sample_top100)

           
                with open(self.args.pred_save_path, "w", encoding="utf-8") as f:
                    json.dump(final_result, f, ensure_ascii=False, indent=2)

           
                diversity_top5 = len(all_top5_ids) / total_items    
                diversity_top10 = len(all_top10_ids) / total_items
                diversity_top20 = len(all_top20_ids) / total_items
                diversity_top100 = len(all_top100_ids) / total_items


                return sample_metrics, sample_log