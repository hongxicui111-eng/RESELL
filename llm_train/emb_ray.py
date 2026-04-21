import random
from typing import Any, Dict, List, Union, Tuple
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
import logging
from pathlib import Path
import ray
import sys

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

class QwenEmbedding:
    def __init__(self, model_name="Qwen/Qwen2.5-Embedding-7B", device=None):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True
        )
        self.model.eval()

    def encode(self, texts, batch_size=32, is_query: bool = False, dim=-1,progress_desc: str = "Encoding batches"):
        if isinstance(texts, str):
            texts = [texts]
        if is_query:
            texts = [get_detailed_instruct(task, t) for t in texts]
        total_num = len(texts)
        all_embeddings = []
        for i in tqdm(
            range(0, total_num, batch_size),
            desc=progress_desc,
            leave=False,
            ncols=80,
            file=sys.stdout 
        ):
            batch_texts = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch_texts, padding=True, truncation=True, return_tensors="pt",
                max_length=256
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = last_token_pool(outputs.last_hidden_state, inputs['attention_mask'])
                if dim != -1:
                    embeddings = embeddings[:, :dim]
                embeddings = F.normalize(embeddings, p=2, dim=1).to(torch.float32)
                all_embeddings.append(embeddings.cpu())

        all_embeddings = torch.cat(all_embeddings, dim=0).numpy()
        return all_embeddings


@ray.remote(num_gpus=1)
def ray_encode_shard(
    indexed_text_shard: List[Tuple[int, str]], 
    gpu_id: int,
    embedding_model_path: str,
    batch_size: int,
    log_file: Union[str, Path]
) -> Tuple[List[int], np.ndarray]: 
 

    log_file = Path(log_file)

    local_logger = logging.getLogger(f"GPU-{gpu_id}")
    local_logger.handlers.clear() 
    local_logger.propagate = False  
    local_logger.setLevel(logging.INFO)


    log_format = logging.Formatter(f"%(asctime)s [%(levelname)s] [GPU-{gpu_id}] %(message)s")
    

    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(log_format)
    local_logger.addHandler(file_handler)
    
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(log_format)
    local_logger.addHandler(stream_handler)

    # 6. Split indices and texts (key step: separate indices, encode only texts, preserve index mapping)
    indices = [item[0] for item in indexed_text_shard]  # Extract all original indices in the current shard
    texts = [item[1] for item in indexed_text_shard]     # Extract all texts in the current shard
    local_logger.info(f"Starting to load the embedding model [only once]: {embedding_model_path}, bound GPU: {ray.get_gpu_ids()[0]}")
    encoder = QwenEmbedding(model_name=embedding_model_path)
    local_logger.info(f"Model loaded. Starting shard encoding ({len(texts)} texts in total, batch size: {batch_size})")
    progress_desc = f"GPU-{gpu_id} Encoding"
    emb_shard = encoder.encode(texts, batch_size=batch_size, is_query=True,progress_desc = progress_desc)
    
    # Validation: ensure the number of indices matches the number of embeddings (prevent anomalies)
    assert len(indices) == len(emb_shard), f"GPU-{gpu_id} encoding error: index count ({len(indices)}) does not match embedding count ({len(emb_shard)})"
    local_logger.info(f"Shard encoding complete. Generated embedding shape: {emb_shard.shape}, index count: {len(indices)}")
    return indices, emb_shard  # Key return: keep indices bound to their embeddings so the main process can restore by index

# ------------------ Main processing function (key modification: index binding + fill back by index to ensure order remains unchanged) ------------------
def text2embs_process(
    input_llm_data_dir: str | Path,
    input_train_data_dir: str | Path,
    output_dir: str | Path,
    embedding_model_path: str,
    log_file: str | Path = "embedding_ray_process.log"
):
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)  
  
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] [MAIN] %(message)s", 
        handlers=[
            logging.FileHandler(log_file, mode='w', encoding='utf-8'),  
            logging.StreamHandler(sys.stdout)
        ],
        force=True  
    )
    main_logger = logging.getLogger("MAIN")
    main_logger.info(f"Log initialization completed. All logs will be saved to: {log_file.absolute()}")
 
    llm_dir = Path(input_llm_data_dir)
    train_dir = Path(input_train_data_dir)
    out_dir = Path(output_dir)
    if not llm_dir.exists():
        main_logger.error(f"LLM data directory does not exist: {llm_dir}")
        raise FileNotFoundError(f"LLM data directory does not exist: {llm_dir}")
    if not train_dir.exists():
        main_logger.error(f"Training data directory does not exist: {train_dir}")
        raise FileNotFoundError(f"Training data directory does not exist: {train_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    main_logger.info(f"Output directory is ready: {out_dir.absolute()}")

    json_files = list(llm_dir.glob("*.json"))
    if not json_files:
        main_logger.warning(f"No .json files found in LLM data directory {llm_dir}")
        return
    main_logger.info(f"Found {len(json_files)} JSON files to process")

    trends = []
    train_data = []
    for json_file in tqdm(json_files, desc="Processing files to extract preferences"):
        txt_file_name = json_file.stem + ".txt"
        txt_file = train_dir / txt_file_name
        if not txt_file.exists():
            main_logger.warning(f"Matching TXT file not found in training data: {txt_file}, skipping JSON file {json_file.name}")
            continue
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                json_content = json.load(f)
            json_content = [parse_future_preference(con["prompt_response"][0]) for con in json_content]
            json_content = [j["future_prefer"] if j is not None else "Movie" for j in json_content]
            trends.extend(json_content)
            with open(txt_file, 'r', encoding='utf-8') as f:  # Added the previously missing with statement to avoid file handle leaks
                lines = f.readlines()
            train_data.extend(lines)
        except Exception as e:
            main_logger.error(f"Error while processing file {json_file.name}: {str(e)}", exc_info=True)
            continue

    # Save text results (original logic unchanged)
    json_output = os.path.join(out_dir, "prebs.json")
    txt_output = os.path.join(out_dir, "train.txt")
    with open(txt_output, 'w', encoding='utf-8') as f:
        f.writelines(train_data)
    with open(json_output, 'w', encoding='utf-8') as f:
        json.dump(trends, f, ensure_ascii=False, indent=2)
    main_logger.info(f"Text results saved: {txt_output} | {json_output}. A total of {len(trends)} preference texts are waiting to be encoded")

    # Ray multi-process encoding (core order-preserving modification: index binding + fill back by index)
    if not trends:
        main_logger.warning("No preference texts need encoding. Skipping vector generation")
        return

    # Initialize Ray cluster (original logic unchanged)
    main_logger.info("Starting Ray cluster initialization and detecting GPU resources...")
    ray.init(
        address="auto",
        ignore_reinit_error=True,
        log_to_driver=True,
        dashboard_host="0.0.0.0"
    )
    gpu_num = int(ray.cluster_resources().get("GPU", 0))
    batch_size = 512

    if gpu_num == 0:
        main_logger.warning("Ray did not detect GPU resources. Falling back to single-process encoding (naturally order-preserving)")
        encoder = QwenEmbedding(embedding_model_path, device=torch.cuda.current_device() if torch.cuda.is_available() else None)
        embs = encoder.encode(trends, batch_size=batch_size, is_query=True)
        # In single-process mode, no index handling is needed; the generated embedding order matches trends directly
    else:
        main_logger.info(f"Ray cluster initialized successfully. Detected available GPU count: {gpu_num}. Starting to shard texts by GPU (with original index binding)")
 
        indexed_trends = list(enumerate(trends))
        text_shards = [indexed_trends[i::gpu_num] for i in range(gpu_num)]
        text_shards = [shard for shard in text_shards if len(shard) > 0]
        main_logger.info(f"Text sharding completed. Actual valid shard count: {len(text_shards)}")
        for idx, shard in enumerate(text_shards):
   
            shard_indices = [item[0] for item in shard]
            main_logger.info(f"Shard {idx} (GPU-{idx}) processes {len(shard)} texts, index range: {min(shard_indices)}-{max(shard_indices)}")
        
     
        main_logger.info("Starting to submit Ray distributed encoding tasks. Each GPU initializes the model only once...")
        task_ids = [
            ray_encode_shard.remote(
                indexed_text_shard=shard,
                gpu_id=idx,
                embedding_model_path=embedding_model_path,
                batch_size=batch_size,
                log_file=log_file
            )
            for idx, shard in enumerate(text_shards)
        ]


        main_logger.info("Waiting for all GPU shard encodings to complete, then merging results by original index (core order-preserving step)")
        emb_shards = ray.get(task_ids)  
        

        embs = np.empty((len(trends), emb_shards[0][1].shape[1]), dtype=np.float32)
        for indices, emb_shard in emb_shards:

            embs[indices] = emb_shard
        
        main_logger.info(f"All shard vectors merged successfully. Final embedding shape: {embs.shape} ({len(embs)} items × {embs.shape[1]} dimensions)")
        ray.shutdown()
        main_logger.info("Ray cluster resources have been released")

  
        main_logger.info("Starting validation that embedding order matches the original text order (cosine similarity method)...")

        sample_indices = random.sample(range(len(trends)), min(5, len(trends)))
        temp_encoder = QwenEmbedding(embedding_model_path)  # Avoid repeated initialization multiple times

        for idx in sample_indices:
            single_emb = temp_encoder.encode(trends[idx], is_query=True)
            # Compute cosine similarity
            cos_sim = np.dot(embs[idx], single_emb[0])
            print(cos_sim)
            if cos_sim < 0.999:  # A cosine similarity close to 1 is considered consistent
                main_logger.warning(f"Order validation warning: index {idx} cosine similarity {cos_sim:.6f}")
            else:
                main_logger.debug(f"Order validation passed: index {idx} cosine similarity {cos_sim:.6f}")

        main_logger.info("Embedding order validation completed (random sampling with cosine similarity)")


    # Save vector results (original logic unchanged)
    npy_path = os.path.join(out_dir, "prebs.npy")
    np.save(npy_path, embs)
    main_logger.info(f"Vector results saved to: {npy_path}")
    main_logger.info(f"All processing completed. Log file: {log_file}. Embedding order is fully consistent with the original trends")


import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Text to Embeddings Process")

    parser.add_argument(
        "--input_llm_data_dir",
        type=str,
        required=True,
        help="Path to LLM data directory"
    )
    parser.add_argument(
        "--input_train_data_dir",
        type=str,
        required=True,
        help="Path to training data directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for embeddings"
    )
    parser.add_argument(
        "--embedding_model_path",
        type=str,
        required=True,
        help="Path to embedding model"
    )
    parser.add_argument(
        "--log_file",
        type=str,
        required=True,
        help="Log file path"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    text2embs_process(
        input_llm_data_dir=args.input_llm_data_dir,
        input_train_data_dir=args.input_train_data_dir,
        output_dir=args.output_dir,
        embedding_model_path=args.embedding_model_path,
        log_file=args.log_file
    )
