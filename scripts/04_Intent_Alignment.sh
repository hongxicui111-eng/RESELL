RUN_NAME="Toys_071"

OUTPUT_DIR="sft_results/${RUN_NAME}"
AGENT_PATH="llm_train/agent_fuc.py"
CHECKPOINT_PATH="stage1/RL/GRPO_Toys_Results/${RUN_NAME}"
PROMPT_DATA="${TRAIN_DATA_DIR}/rl_train.jsonl"
LOG_DIR="stage1/RL/GRPO_Toys_Results/logs"
LOG_FILE="stage1/RL/GRPO_Toys_Results/logs/${RUN_NAME}.log"
TEMSORBOARD="stage1/RL/GRPO_Results_Toys/tensorboard"
mkdir -pv "${CHECKPOINT_PATH}"
mkdir -pv "${LOG_DIR}"


python3 -u -m openrlhf.cli.train_ppo_ray \
   --ref_num_nodes 2 \
   --ref_num_gpus_per_node 8 \
   --actor_num_nodes 2 \
   --actor_num_gpus_per_node 8 \
   --vllm_num_engines 16 \
   --vllm_tensor_parallel_size 1 \
   --vllm_gpu_memory_utilization 0.5 \
   --colocate_all_models \
   --init_kl_coef 1e-3 \
   --gamma 1.0 \
   --use_kl_loss \
   --kl_estimator k3 \
   --advantage_estimator group_norm \
   --pretrain ${OUTPUT_DIR} \
   --agent_func_path ${AGENT_PATH} \
   --save_path ${CHECKPOINT_PATH}  \
   --ckpt_path ${CHECKPOINT_PATH} \
   --save_hf_ckpt \
   --micro_train_batch_size 16 \
   --train_batch_size 256 \
   --micro_rollout_batch_size 16 \
   --rollout_batch_size 256 \
   --n_samples_per_prompt 8 \
   --max_epochs 2 \
   --num_episodes 2 \
   --prompt_max_len 2048 \
   --max_samples 10000000 \
   --generate_max_len 1024 \
   --zero_stage 3 \
   --bf16 \
   --actor_learning_rate 5e-7 \
   --critic_learning_rate 9e-6 \
   --prompt_data ${PROMPT_DATA} \
   --input_key prompt \
   --label_key label \
   --normalize_reward \
   --packing_samples \
   --vllm_sync_backend nccl \
   --enforce_eager \
   --use_tensorboard  ${TEMSORBOARD}\
   --save_steps 200 \
   --seed 42 \
   --gradient_checkpointing \
   --vllm_enable_sleep \
   --deepspeed_enable_sleep \
   --enable_prefix_caching \
   --load_checkpoint \
   --wandb_run_name ${RUN_NAME} 2>&1 | tee ${LOG_FILE}