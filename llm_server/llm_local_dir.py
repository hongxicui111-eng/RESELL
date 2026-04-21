#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import logging
import sys
import random
import argparse
from typing import List, Dict, Any
from pathlib import Path
import ray  # Ray core library
from vllm import LLM  # Local vLLM deployment
from vllm.sampling_params import SamplingParams  # vLLM sampling parameters

# ------------------ 1. Command-line arguments (fully preserved, unchanged) ------------------
parser = argparse.ArgumentParser(description="Ray single-GPU single-model reuse - built-in vLLM - batch JSON folder processing (efficient version)")
# Core required arguments
parser.add_argument("--model_name", type=str, required=True, help="Model path or name (local deployment)")
parser.add_argument("--input_dir", type=str, required=True, help="Directory containing input JSON files (traverse all .json files)")
parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output JSON files")
parser.add_argument("--log_file", type=str, default="generation_ray_vllm_eff.log", help="Log file path")
parser.add_argument("--prompt_key", type=str, default="llm_prompt_summary", help="Key of the prompt in the JSON data")
# Generation-related arguments
parser.add_argument("--batch_size", type=int, default=32, help="Batch size per iteration (batched inference on a single GPU)")
parser.add_argument("--max_tokens", type=int, default=1024, help="Maximum number of generated tokens")
parser.add_argument("--temperature", type=float, default=1.0, help="Temperature parameter")
parser.add_argument("--top_p", type=float, default=0.9, help="Top-p parameter")
parser.add_argument("--n_sample", type=int, default=1, help="Number of candidate outputs generated for each prompt")
parser.add_argument("--data_num", type=int, default=-1, help="Amount of data to process per file (-1 means all)")
parser.add_argument("--beam_search", action="store_true", help="Whether to use beam search")
parser.add_argument("--shuffle", action="store_true", help="Whether to shuffle the data in each file")
# Local vLLM deployment arguments
parser.add_argument("--dtype", type=str, default="bfloat16", help="Precision used to load the vLLM model (bfloat16/float16/float32)")
parser.add_argument("--gpu_memory_utilization", type=float, default=0.9, help="GPU memory utilization ratio (0-1, to avoid OOM)")
parser.add_argument("--enable_prefix_caching", action="store_true", default=True, help="Enable prefix caching (improves inference speed for identical prefixes)")
args = parser.parse_args()

# Fixed random seed for reproducible results
random.seed(42)

# ------------------ Automatically create output directories (preserve original logic) ------------------
output_dir = Path(args.output_dir)
log_dir = Path(args.log_file).parent
output_dir.mkdir(parents=True, exist_ok=True)
log_dir.mkdir(parents=True, exist_ok=True)

# ------------------ 2. Initialize logging (preserve original logic, logs unified to the master node) ------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(args.log_file, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logging.info("Program started (Ray single-GPU single-model reuse - built-in local vLLM deployment - efficient folder JSON processing)")
logging.info(f"Configuration arguments: {args}")

# ------------------ 3. Initialize Ray cluster (core preserved: single-GPU binding, detect GPU count) ------------------
logging.info("Starting Ray cluster initialization and detecting GPU resources...")
ray.init(
    address="auto",  # Automatically connect to an already started Ray cluster (directly starts a local cluster on a single-GPU machine)
    ignore_reinit_error=True,  # Avoid repeated initialization
    log_to_driver=True,  # Forward logs from nodes/GPU tasks to the master node
    dashboard_host="0.0.0.0"  # Expose the dashboard, accessible via master-node-IP:8265
)
# Get the total number of GPUs in the cluster as the basis for file sharding
gpu_num = int(ray.cluster_resources().get("GPU", 0))
if gpu_num == 0:
    logging.error("Ray did not detect any GPU resources. Exiting program.")
    sys.exit(1)
logging.info(f"Ray cluster initialized successfully. Detected available GPU count: {gpu_num}. Files will be sharded based on the GPU count.")

# ------------------ 4. Utility function (fully preserve original logic: extract file number and sort) ------------------
def extract_file_number(file_path: Path) -> int:
    """Extract the number after the last underscore in the file name, matching the format: xxx_number.json"""
    try:
        file_name = file_path.stem
        number_str = file_name.split("_")[-1]
        return int(number_str)
    except (ValueError, IndexError):
        logging.warning(f"File {file_path.name} has an invalid format. Could not extract a number, so it will be processed last.")
        return 99999

# ------------------ 5. Ray single-GPU remote task (core optimization: 1 GPU = 1 model, reused throughout, process all assigned files) ------------------
# Key decorator: num_gpus=1 forces a single task to exclusively occupy 1 GPU, and Ray automatically schedules idle GPUs
@ray.remote(num_gpus=1)
def process_file_shard(file_shard: List[Path], gpu_id: int, args: argparse.Namespace) -> None:
    """
    Core Ray single-GPU task (optimized version):
    1. Exclusively occupies 1 GPU and initializes the vLLM model only once (reused throughout)
    2. Processes all JSON files assigned to this GPU without repeatedly loading the model
    3. Preserves all original file processing and inference logic
    :param file_shard: List of all JSON files assigned to the current GPU (a shard)
    :param gpu_id: GPU index (used for log labeling and easier debugging)
    :param args: Global command-line arguments
    """

    # ================================= Added: independently initialize logging in subprocesses (core fix) =================================
    # 1. Create a logger tagged with the GPU ID, consistent with the original logic
    local_logger = logging.getLogger(f"GPU-{gpu_id}")
    # 2. Clear any invalid existing handlers (avoid interference from default handlers)
    local_logger.handlers.clear()
    # 3. Set the log level, consistent with the main process
    local_logger.setLevel(logging.INFO)
    # 4. Define the log format, exactly matching the main process (ensures consistent log formatting)
    log_format = logging.Formatter(f"%(asctime)s [%(levelname)s] [GPU-{gpu_id}] %(message)s")
    
    # 5. Add a file handler: append to the log file specified by the main process (mode='a' is critical to avoid overwriting master logs)
    file_handler = logging.FileHandler(args.log_file, mode='a', encoding='utf-8')
    file_handler.setFormatter(log_format)
    local_logger.addHandler(file_handler)
    
    # 6. Add a console handler: ensure logs are also printed to the console and forwarded with ray log_to_driver=True
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(log_format)
    local_logger.addHandler(stream_handler)
    
    # 7. Prevent log propagation upward (avoids duplicate output from the main process logger and redundant logs)
    local_logger.propagate = False
    # ================================================================================================================================

    # Preserve the original log statements without changes
    local_logger.info(f"Starting to process the file shard. Total JSON files: {len(file_shard)}. Bound GPU: {ray.get_gpu_ids()[0]}")

    # The subsequent vLLM model loading and file processing logic remains unchanged...
    local_logger.info(f"GPU-{gpu_id} started loading the vLLM model [only once]: {args.model_name}, dtype: {args.dtype}, GPU memory utilization: {args.gpu_memory_utilization}")
    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=1,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=args.enable_prefix_caching,
        seed=42,
    )
    # Initialize the dedicated logger for the current GPU (with GPU label to distinguish logs from different GPUs)
    local_logger = logging.getLogger(f"GPU-{gpu_id}")
    local_logger.info(f"Starting to process the file shard. Total JSON files: {len(file_shard)}. Bound GPU: {ray.get_gpu_ids()[0]}")

    local_logger.info(f"GPU-{gpu_id} finished loading the vLLM model [only once] and is now setting sampling parameters")

    # Set sampling parameters only once (reused for all files and all batches)
    if args.beam_search:
        local_logger.info(f"GPU-{gpu_id} is using Beam Search with beam count: {args.n_sample}")
        sampling_params = SamplingParams(
            max_tokens=args.max_tokens,
            num_beams=args.n_sample,
            use_beam_search=True,
            temperature=0.0,  # Beam Search uses a fixed temperature of 0 to avoid randomness
        )
    else:
        local_logger.info(f"GPU-{gpu_id} is using standard sampling, generating {args.n_sample} candidate(s) per prompt")
        sampling_params = SamplingParams(
            n=args.n_sample,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    # ================================================================================================================================

    # Batched inference function on a single GPU (reuses the loaded llm and sampling parameters with no extra overhead)
    def generate_batch(prompts: List[str]) -> List[List[str]]:
        """Batch-process prompts on a single GPU, reusing the global llm and sampling_params, and return the candidate outputs for each prompt."""
        results = llm.generate(prompts, sampling_params=sampling_params)
        batch_outputs = []
        for r in results:
            outputs = [o.text for o in r.outputs]  # Extract multiple candidate outputs
            # Ensure the number of outputs is strictly equal to n_sample (pad with empty strings to avoid length mismatch)
            while len(outputs) < args.n_sample:
                outputs.append("")
            batch_outputs.append(outputs[:args.n_sample])
        return batch_outputs

    # ================================= Traverse all assigned files (reuse the loaded model without repeated initialization) =================================
    total_processed_files = 0  # Count the total number of files processed by the current GPU
    for json_file in file_shard:
        # Output file path: output directory + original file name
        output_file = Path(args.output_dir) / json_file.name
       Skip if the file already exists,preserving the original logic
        if output_file.exists():
            local_logger.info(f"GPU-{gpu_id} output file {output_file.name} already exists. Skipping.")
            continue

        try:
            # 1. Read a single JSON file
            local_logger.info(f"GPU-{gpu_id} [{total_processed_files+1}/{len(file_shard)}] Starting to process file: {json_file.name}")
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if len(data) == 0:
                local_logger.warning(f"GPU-{gpu_id} file {json_file.name} contains no data. Skipping.")
                continue

            # 2. Truncate and shuffle data (fully preserve original logic)
            if args.data_num > 0:
                data = data[:args.data_num]
                local_logger.info(f"GPU-{gpu_id} file {json_file.name} truncated to the first {args.data_num} records")
            if args.shuffle:
                random.shuffle(data)
                local_logger.info(f"GPU-{gpu_id} file {json_file.name} data order has been shuffled")
            local_logger.info(f"GPU-{gpu_id} file {json_file.name} final data size to process: {len(data)}")

            # 3. Extract all prompts and run local batched inference (reuse model, pure inference flow, maximum efficiency)
            all_prompts = [item[args.prompt_key] for item in data]
            all_outputs = []
            total_prompts = len(all_prompts)
            local_logger.info(f"GPU-{gpu_id} file {json_file.name} started batched inference. Total samples: {total_prompts}, batch size: {args.batch_size}")

            for i in range(0, total_prompts, args.batch_size):
                batch_prompts = all_prompts[i: i + args.batch_size]
                batch_outputs = generate_batch(batch_prompts)
                all_outputs.extend(batch_outputs)

                # Print per-file processing progress
                processed = i + len(batch_prompts)
                local_logger.info(f"GPU-{gpu_id} file {json_file.name} progress: {processed}/{total_prompts}")

                # Print sample output only for the first batch of the first file to avoid log redundancy (optimization: reduce repeated logs)
                if total_processed_files == 0 and i == 0:
                    local_logger.info("*" * 80)
                    local_logger.info(f"GPU-{gpu_id} sample output (first prompt of the first batch in the first file):")
                    for j, o in enumerate(batch_outputs[0]):
                        show_o = o[:200] + "..." if len(o) > 200 else o
                        local_logger.info(f"Candidate {j+1}: {show_o}")
                    local_logger.info("*" * 80)

            # 4. Write back to the JSON file (fully preserve original logic, keep output format consistent)
            response_key = f"{args.prompt_key}_response"
            for item, outputs in zip(data, all_outputs):
                item[response_key] = outputs  # Save candidate outputs as a list

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            total_processed_files += 1
            local_logger.info(f"GPU-{gpu_id} file {json_file.name} processed successfully. Processed {total_processed_files}/{len(file_shard)} files. Output saved to: {output_file.name}")

        except Exception as e:
            local_logger.error(f"GPU-{gpu_id} encountered an error while processing file {json_file.name}: {str(e)}", exc_info=True)
            continue
    # ================================================================================================================================

    local_logger.info(f"GPU-{gpu_id} finished processing all assigned files. Total files assigned: {len(file_shard)}. Successfully generated: {total_processed_files}. The model was reused throughout without repeated loading.")

# ------------------ 6. Main logic: traverse folder + shard files by GPU count + submit Ray tasks (fully preserved) ------------------
if __name__ == "__main__":
    # Check whether the input directory exists
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logging.error(f"Input directory does not exist: {input_dir}")
        sys.exit(1)

    # Traverse all JSON files, preserving the original logic
    json_files = list(input_dir.glob("*.json"))
    if not json_files:
        logging.warning(f"No .json files were found in the input directory {input_dir}. Exiting program.")
        sys.exit(0)
    logging.info(f"Found a total of {len(json_files)} JSON files to process")

    # Sort by the numeric part of the file name in descending order, fully preserving the original logic
    json_files_sorted = sorted(json_files, key=extract_file_number, reverse=True)
    sorted_file_names = [f.name for f in json_files_sorted]
    logging.info(f"Files have been sorted in descending numeric order:\n{sorted_file_names}")

    # Core: shard files by GPU count for load balancing (1 GPU = 1 file shard)
    file_shards = [json_files_sorted[i::gpu_num] for i in range(gpu_num)]
    # Filter out empty shards (when the number of files is smaller than the number of GPUs)
    file_shards = [shard for shard in file_shards if len(shard) > 0]
    logging.info(f"Files have been sharded across {gpu_num} GPUs. Actual valid shard count: {len(file_shards)}")
    for idx, shard in enumerate(file_shards):
        logging.info(f"Shard {idx} (GPU-{idx}) processes files: {[f.name for f in shard]}")

    # Submit Ray single-GPU tasks: assign 1 GPU to each file shard and execute asynchronously (model initialized only once per GPU)
    logging.info("Submitting Ray single-GPU parallel tasks. All GPUs will process file shards simultaneously [each GPU loads the model only once]...")
    logging.info(f"You can monitor GPU status and task progress via the Ray Dashboard at http://master-node-IP:8265")
    task_ids = [
        process_file_shard.remote(file_shard=shard, gpu_id=idx, args=args)
        for idx, shard in enumerate(file_shards)
    ]

    # Block until all GPU tasks finish (ensures all files are processed)
    ray.get(task_ids)

    # Release Ray resources
    ray.shutdown()
    logging.info("All GPU tasks have completed. Ray resources have been released.")
    logging.info(f"All {len(json_files)} JSON files have been processed. Each GPU initialized the vLLM model only once for maximum efficiency. Program exited normally.")
