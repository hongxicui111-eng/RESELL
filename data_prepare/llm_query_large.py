#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import logging
import sys
import random
import argparse
from typing import List, Dict
from pathlib import Path
import os

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from vllm import LLM
from vllm.sampling_params import SamplingParams

# ------------------------------------------------------------------------------
# Args
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser("Ray multi-node | custom process count + TP size | precise GPU resource control")

parser.add_argument("--model_name", type=str, required=True)
parser.add_argument("--input_json", type=str, required=True)
parser.add_argument("--output_json", type=str, required=True)
parser.add_argument("--prompt_key", type=str, default="llm_prompt_summary")

parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--max_tokens", type=int, default=1024)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--top_p", type=float, default=0.9)
parser.add_argument("--n_sample", type=int, default=1)
parser.add_argument("--data_num", type=int, default=-1)
parser.add_argument("--shuffle", action="store_true")

parser.add_argument("--dtype", type=str, default="bfloat16")
parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
parser.add_argument("--log_file", type=str, default="gen_ray_node_vllm.log")

parser.add_argument("--tp_per_worker", type=int, required=True, 
                    help="Number of TP GPUs used by each worker process; must evenly divide the total number of GPUs on the node")
parser.add_argument("--workers_per_node", type=int, required=True, 
                    help="Number of worker processes launched per node; must satisfy tp_per_worker × workers_per_node ≤ total GPUs on the node")

args = parser.parse_args()
random.seed(42)

Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [MASTER] %(message)s",
    handlers=[logging.FileHandler(args.log_file, "w"), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger()


ray.init(address="auto", ignore_reinit_error=True)

nodes = [n for n in ray.nodes() if n["alive"]]
if not nodes:
    raise RuntimeError("No alive ray nodes")


total_workers = 0
for i, n in enumerate(nodes):
    node_gpu_num = int(n["Resources"].get("GPU", 0))
    
    if node_gpu_num % args.tp_per_worker != 0:
        raise ValueError(f"Node-{i} GPU count ({node_gpu_num}) is not divisible by tp_per_worker ({args.tp_per_worker})")
  
    if args.workers_per_node * args.tp_per_worker > node_gpu_num:
        raise ValueError(f"Node-{i} does not have enough GPUs: GPU count ({node_gpu_num}), workers_per_node ({args.workers_per_node}) × tp_per_worker ({args.tp_per_worker}) = {args.workers_per_node*args.tp_per_worker}")
    
    node_total_workers = args.workers_per_node
    total_workers += node_total_workers
    logger.info(f"Node-{i} | IP={n['NodeManagerAddress']} | Total GPUs={node_gpu_num} | TP per worker={args.tp_per_worker} | Worker processes={node_total_workers} | GPUs in use={node_total_workers*args.tp_per_worker} | Remaining GPUs={node_gpu_num - node_total_workers*args.tp_per_worker}")

logger.info(f"Total worker processes in cluster: {total_workers}")


@ray.remote(max_concurrency=1, num_cpus=64)
class ModelWorker:

    def __init__(self, node_idx: int, worker_idx_in_node: int, args):
        self.node_idx = node_idx
        self.worker_idx = worker_idx_in_node
        self.worker_global_idx = node_idx * args.workers_per_node + worker_idx_in_node
        self.args = args

     
        self.logger = logging.getLogger(f"Worker-{self.worker_global_idx}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        fh = logging.FileHandler(args.log_file, "a")
        sh = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(f"%(asctime)s [%(levelname)s] [Worker-{self.worker_global_idx}(Node-{node_idx}-{worker_idx_in_node})] %(message)s")
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        self.logger.addHandler(fh)
        self.logger.addHandler(sh)

        import torch
        self.node_gpu_total = torch.cuda.device_count()
        if self.node_gpu_total == 0:
            raise RuntimeError("No GPU visible in actor")
        
       
        if self.node_gpu_total % args.tp_per_worker != 0:
            raise ValueError(f"Worker-{self.worker_global_idx} local GPU count ({self.node_gpu_total}) is not divisible by tp_per_worker ({args.tp_per_worker})")
        
        self.tp_size = args.tp_per_worker
        self.logger.info(f"Worker initialized | Total GPUs on node={self.node_gpu_total} | TP GPUs for this worker={self.tp_size}")

       
        self.llm = LLM(
            model=args.model_name,
            tensor_parallel_size=self.tp_size,
            dtype=args.dtype,
            enable_prefix_caching=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=8192,
            seed=42,
            trust_remote_code=True,
        )

        self.sampling = SamplingParams(
            n=args.n_sample,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        self.logger.info(f"vLLM loaded | TP size={self.tp_size}")

    def process_shard(self, shard: List[Dict]) -> List[Dict]:
        prompts = [x[self.args.prompt_key] for x in shard]
        outputs = []

        for i in range(0, len(prompts), self.args.batch_size):
            batch = prompts[i:i+self.args.batch_size]
            res = self.llm.generate(batch, self.sampling)
            for r in res:
                outputs.append([o.text for o in r.outputs])
            self.logger.info(f"Processed {min(i+self.args.batch_size,len(prompts))}/{len(prompts)} items | Sample output: {outputs[-1][0]}")
        
        
        key = f"{self.args.prompt_key}_response"
        for item, o in zip(shard, outputs):
            item[key] = o

        return shard


workers = []

for node_idx, node in enumerate(nodes):
    node_id = node["NodeID"]
    node_gpu_num = int(node["Resources"].get("GPU", 0))
    

    for worker_idx_in_node in range(args.workers_per_node):
        worker = ModelWorker.options(
            num_gpus=args.tp_per_worker,  
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False),
        ).remote(node_idx, worker_idx_in_node, args)
        workers.append(worker)

logger.info(f"All workers created | Total={len(workers)}")


with open(args.input_json, "r") as f:
    data = json.load(f)

if args.data_num > 0:
    data = data[:args.data_num]

if args.shuffle:
    random.shuffle(data)

logger.info(f"Total data size: {len(data)} | Sharded across {len(workers)} workers")


for idx, item in enumerate(data):
    item["_orig_idx"] = idx


shards = [data[i::len(workers)] for i in range(len(workers))]

for i, shard in enumerate(shards):
    logger.info(f"Worker-{i} assigned shard size: {len(shard)}")


futures = [workers[i].process_shard.remote(shards[i]) for i in range(len(workers))]
results = ray.get(futures)


final = []
for s in results:
    final.extend(s)

final.sort(key=lambda x: x["_orig_idx"])

for item in final:
    del item["_orig_idx"]

with open(args.output_json, "w") as f:
    json.dump(final, f, ensure_ascii=False, indent=2)

logger.info(f"All tasks completed | Final result count: {len(final)} | Results saved to {args.output_json}")

for w in workers:
    ray.kill(w)
ray.shutdown()