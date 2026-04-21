import random
from typing import Any, Dict
import torch
from openrlhf.utils.agent import AgentExecutorBase, AgentInstanceBase
import numpy as np 
import re
from torch  import Tensor
import torch.nn.functional as F
import os
import json
import math
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
# A simple n-step random environment
class AgentInstance(AgentInstanceBase):
    async def __init__(self, *args, **kwargs):
        self.step_idx = 0
        self.max_steps = random.randint(1, 3)  # 1-3 steps

    async def reset(self, states: dict, **kwargs):
        """Initialize the environment and return initial observation

        Args:
            states: Dictionary containing prompt and label

        Returns:
            str: Initial observation text
        """
        return {"observation": states["observation"]}  # Return original text observation

    async def step(self, states: dict, **kwargs) -> Dict[str, Any]:
        """Execute one step of verification and return environment feedback

        Args:
            states: Dictionary containing observation_text, action_text, and label

        Returns:
            Dict[str, Any]: A dictionary containing:
                - rewards: Reward value for advantage calculation
                - scores: Reward value for dynamic filtering
                - environment_feedback: The environment feedback text
                - done: Boolean indicating if the episode is complete
                - sampling_params: Parameters for vLLM sampling
                - extra_logs: Additional logging information
        """
        print(f"step_idx: {self.step_idx}, max_steps: {self.max_steps}")

        observation_text = states["observation_text"]
        action_text = states["action_text"]
        label = states["label"]

        # Check if episode is done
        done = self.step_idx >= self.max_steps
        reward = torch.randint(0, 2, (1,)).float() if done else torch.tensor(0)

        # Generate environment feedback based on whether episode is done
        environment_feedback = (
            "\n\nHuman: [CORRECT]\n</s>"
            if done
            else "\n\nHuman: [INCORRECT]\nPlease analyze the issues and try again.\n</s>\n\nAssistant: "
        )

        self.step_idx += 1

        return {
            "rewards": reward,  # Rewards for advantage calculation
            "scores": reward,  # Scores for dynamic filtering (0-1 reward)
            "environment_feedback": environment_feedback,  # Environment feedback text
            "done": done,  # Boolean indicating if the episode is complete
            "sampling_params": states.get("sampling_params", None),  # Parameters for vLLM sampling in next step
            "extra_logs": {"dummy_scores": reward},  # Additional logging information
        }

def last_token_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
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
            device_map="auto",              # ⭐ 关键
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

        return np.concatenate(all_embeddings, axis=0)
        
def dcg_at_k(ranked_items, K):
    dcg = 0.0
    for i, x in enumerate(ranked_items[:K]):
        rel = x["label"]
        dcg += (2**rel - 1) / math.log2(i + 2)
    return dcg

def ndcg_at_k(ranked_items, K):
    dcg = dcg_at_k(ranked_items, K)
    ideal_items = sorted(ranked_items, key=lambda x: x["label"], reverse=True)
    idcg = dcg_at_k(ideal_items, K)
    return dcg / idcg if idcg > 0 else 0.0



def parse_future_preference(text: str):

    think_pattern = r"<think>(.*?)</think>"
    think_match = re.search(think_pattern, text, flags=re.DOTALL)

    if not think_match:
        return None

    think_content = think_match.group(1).strip()
    if not think_content:  
        return None

 
    future_key = "</think>"
    idx = text.find(future_key)
    if idx == -1:
        return None

    prefer_content = text[idx + len(future_key):].strip()
    if not prefer_content:
        return None

    return {
        "think": think_content,
        "future_prefer": prefer_content
    }

def get_ground_truth_item(label:str):

    items=label.split(';')
    return set(items)

def extract_titles(text: str):
    pattern = r'Title\s+"(.*?)",'
    titles = re.findall(pattern, text, flags=re.DOTALL)
    return set(titles)

def title2index(file_path):
    with open(file_path,'r',encoding="UTF-8")as f: 
        data=json.load(f)
    res={}
    for k,v in data.items():
        res[v['title']]=int(k)-1

    return res

def load_or_build_item_embs(items_embs_path, embedder, full_candidate_pool, batch_size):

   
    if os.path.exists(items_embs_path):
        print(f"[INFO] Loading item embeddings from {items_embs_path}")
        item_vecs = np.load(items_embs_path)
        return item_vecs

    print("[INFO] Item embedding file NOT found. Encoding items...")
    item_vecs = embedder.encode(full_candidate_pool, batch_size=batch_size)

    os.makedirs(os.path.dirname(items_embs_path), exist_ok=True)
    np.save(items_embs_path, item_vecs)
    print(f"[INFO] Saved item embeddings to {items_embs_path}")

    return item_vecs


def build_title_to_extract_response_map(json_file_path: str,ori=False):

    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res={}
    for key, item in data.items():
   
        res[item['title']]=int(key)-1
    return res

def get_config(file="llm_train/embedding_config.json"):
    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data
class AgentExecutor(AgentExecutorBase):
    def __init__(self, max_steps, max_length, llm_engine, hf_tokenizer, result_queue):
        super().__init__(AgentInstance, max_steps, max_length, llm_engine, hf_tokenizer, result_queue)
        config=get_config()
        self.map_file_path=config['map_file_path']
    
        self.items_embs_path=config['item_embs_path']
        self.embedding_model=config['embedding_model']
        print('embedding model:',self.embedding_model)
        self.embedder = QwenEmbedding(self.embedding_model,device=torch.cuda.current_device())
        self.map_dic = build_title_to_extract_response_map(self.map_file_path,True)
        self.full_candidate_pool =  build_title_to_extract_response_map(self.map_file_path)
        self.item_vecs=load_or_build_item_embs(self.items_embs_path,self.embedder,self.full_candidate_pool,256)
        self.K=1000

    def get_reward(self,action:str,label:str):
        response=parse_future_preference(action)
        if response is None:
            return -1
        interest_text=response["future_prefer"]

        positive_items_set=extract_titles(label)
  
        positive_items_set=set([self.map_dic[i]for i in positive_items_set]) 
     
        user_vec = self.embedder.encode([get_detailed_instruct(task,interest_text)])[0]
        sims = self.item_vecs @ user_vec  # shape [N]

    
        topk_idx = np.argpartition(-sims, self.K)[:self.K]
     
        topk_idx = topk_idx[np.argsort(-sims[topk_idx])] 
        topk_items = [i for i in topk_idx]
    
        labels = [1 if item in positive_items_set else 0 for item in topk_items]
        ranked_items_for_metrics = [
            {"item_index": item, "label": lab}
            for item, lab in zip(topk_items, labels)
        ]
        ndcg = ndcg_at_k(ranked_items_for_metrics,self.K )
        return ndcg

    async def execute(self, prompt, label, sampling_params):
      
        async with self.semaphore:
            # Create a unique agent instance for this prompt with tokenizer
            # agent_instance = self.agent_instance_cls.remote()

            # Initialize with reset function
            observation_text = prompt

            # Tokenize the initial observation
            current_obs_tokens = self.hf_tokenizer(observation_text, add_special_tokens=False, return_tensors="pt")[
                "input_ids"
            ][0].tolist()

            # Initialize tracking variables
            action_ranges = []

            if sampling_params.logprobs is not None:
                rollout_log_probs = [0.0] * len(current_obs_tokens)
            else:
                rollout_log_probs = None

            # Next sampling budget
            sampling_params.max_tokens = self.max_length - len(current_obs_tokens)
            # No budget to generate, break

            # Generate response asynchronously (input and output are token ids)
            request_output = await self.generate(current_obs_tokens, sampling_params)
            action_tokens = request_output.outputs[0].token_ids
            action_text = request_output.outputs[0].text

            # Record action range in token space
            action_start = len(current_obs_tokens)
            action_end = action_start + len(action_tokens)
            action_ranges.append((action_start, action_end))
            total_reward = self.get_reward(action_text,label)

            observation_text = observation_text + action_text
            current_obs_tokens = (current_obs_tokens+ action_tokens)
            # Store the final response when agent execution is complete
            if sampling_params.logprobs is not None:
                # action tokens logprobs
                for i, logprob in enumerate(request_output.outputs[0].logprobs):
                    rollout_log_probs.append(logprob[action_tokens[i]].logprob)
            final_response = {
                "prompt": prompt,
                "label": label,
                "observation_tokens": current_obs_tokens,
                "reward": total_reward,
                "scores": 1,
                "extra_logs": {},
                "action_ranges": action_ranges,
                "rollout_log_probs": rollout_log_probs,
            }
            await self.result_queue.put(final_response)