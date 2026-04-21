# RESELL

Official reproduction code for the paper **Improving Sequential Recommendation through Reinforced Serendipitous Guidance from LLMs**.

## Overview

![RESELL framework](figure/framework.png)

RESELL is a framework for improving sequential recommendation with serendipitous guidance . The project follows the paper's training pipeline and combines LLM-based intent modeling with a lightweight sequential recommender.

The overall workflow includes:

a. **Serendipitous Intent Reasoning**: a teacher LLM infers user-specific serendipitous intents from interaction history and target serendipitous items.  
b. **Serendipitous Intent Distillation**: a student LLM is trained to infer potential serendipitous intents only from historical sequences.  
c. **Intent-Enhanced Representation Learning**: semantic item representations are learned for item recall and serendipitous reward computation.  
d.**Intent Alignment via Reinforcement Learning**: reinforcement learning is used to align generated intents with recommendation utility.  
e. **Serendipitous Intent-Guided Recommender Fine-Tuning**: a lightweight sequential recommender is fine-tuned with inferred intents for serendipitous recommendation.  

f. During serving, only the fine-tuned lightweight sequential recommender is used, which keeps inference efficient and computationally economical.

## Project Structure

```text
RESELL/
├── data_prepare/      # data preprocessing, prompt construction, teacher-LLM querying
├── llm_train/         # student LLM SFT, embedding generation, RL-related functions
├── llm_server/        # local inference scripts for distilled student LLM
├── rec_model/         # sequential recommender training and evaluation
├── scripts/           # end-to-end runnable pipeline scripts
└── figure/            # figures or visual assets
```

## Dependencies

The main packages used in this project are:

- `openrlhf==0.8.9.post1`
- `vllm==0.10.0`
- `torch==2.7.1`
- `numpy==2.2.6`
- `transformers==4.54.1`
- `ray==2.48.0`
- `accelerate==1.12.0`
- `deepspeed==0.17.4`

## Core Pipeline

### 1. Data preparation

Script: `scripts/00_data_split_prepare.sh`

This step prepares the dataset split and initial metadata used by the later stages.

Main configurable variables include:

- `DATA_SOURCE_DIR`: raw dataset directory
- `DATA_SPLIT_DIR`: processed output directory
- `DATA_TYPE`: dataset name
- `CUTTING_TIME`: split timestamp
- `EMBEDDING_MODEL`: embedding model used in preprocessing
- `TEACHER_MODEL`: teacher LLM name
- `THRESHOLD`: filtering threshold
- `WINDOW_SIZE`: historical window size

### 2. Serendipitous Intent Reasoning

Script: `scripts/01_Sere_Intent_Reasoning.sh`

This stage uses a teacher LLM to generate serendipitous intent reasoning chains for training data construction.

Main inputs and outputs:

- Input: filtered training JSON under `${DATA_SPLIT_DIR}/filter_data/`
- Output: reasoning result JSON and corresponding log file
- Entry script: `data_prepare/llm_query_large.py`

### 3. Intent-Enhanced representation data construction

Script: `scripts/02_Intent_Enhance.sh`

This step builds training data for downstream student LLM distillation and representation learning.

Entry script:

- `data_prepare/data_process_part2.py`

### 4. Serendipitous Intent Distillation

Script: `scripts/03_Sere_Intent_Distillation.sh`

This stage performs supervised fine-tuning of the student LLM.

Entry script:

- `llm_train/sft_train.py`

Implementation notes:

- Training is launched with `accelerate`
- Optional LoRA training is supported through `USE_LORA`
- DeepSpeed config: `llm_train/ds_config_zero2.json`
- Output checkpoints are saved under `sft_results/`

### 5. Intent Alignment via Reinforcement Learning

Script: `scripts/04_Intent_Alignment.sh`

This stage aligns the student LLM with recommendation utility using RL.

Entry components:

- `openrlhf.cli.train_ppo_ray`
- `llm_train/agent_fuc.py`

Implementation notes:

- Uses `openrlhf` and `vllm`
- Relies on Ray-based distributed training
- Saves RL checkpoints under `stage1/RL/GRPO_Toys_Results/`

### 6. Intent-Guided sequential recommender fine-tuning

Script: `scripts/05_Itent_Guided_Rec_FineTuning.sh`

This stage includes three parts:

1. Use the distilled or RL-aligned student LLM to infer intents for the full dataset
2. Embed the inferred intent results
3. Fine-tune the sequential recommender with auxiliary intent signals

Entry components:

- LLM inference: `llm_server/llm_local_dir.py`
- Embedding generation: `llm_train/emb_ray.py`
- Recommender training: `rec_model/run_finetune_full.py`

Supported recommender backbones in the script include:

- `SASRec`
- `Mamba4Rec`
- `TTT4Rec`
- `LightSANs`

### 7. Recommendation serving / evaluation

Script: `scripts/06_Rec_Servering.sh`

This script is used for final recommender evaluation and serving-style inference on saved checkpoints.

Entry script:

- `rec_model/run_finetune_full.py`

## Running Order

A typical execution order is:

```bash
bash scripts/00_data_split_prepare.sh
bash scripts/01_Sere_Intent_Reasoning.sh
bash scripts/02_Intent_Enhance.sh
bash scripts/03_Sere_Intent_Distillation.sh
bash scripts/04_Intent_Alignment.sh
bash scripts/05_Itent_Guided_Rec_FineTuning.sh
bash scripts/06_Rec_Servering.sh
```

## Notes

- The provided scripts currently use the `Toys` dataset as an example.
- Many paths, checkpoints, model names, and GPU settings are hard-coded in the shell scripts; you should adjust them to match your local environment before running.
- Distributed training parameters in RL and SFT scripts assume access to multi-GPU or multi-node resources.
- Some script variables are chained across stages, so it is recommended to keep dataset naming, threshold values, and window sizes consistent across the full pipeline.

## Citation

If you find this repository useful, please cite the original paper:

```bibtex
@inproceedings{resell,
  title={Improving Sequential Recommendation through Reinforced Serendipitous Guidance from LLMs},
  author={Unknown},
  booktitle={Unknown},
  year={Unknown}
}
```

Please replace the BibTeX entry above with the official publication information of the paper.
