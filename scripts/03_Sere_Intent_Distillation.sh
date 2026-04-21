export WANDB_DISABLED=true

MODEL_DIR="Qwen3-4B-Thinking-2507"



TRAIN_DATA_DIR="${DATA_SPLIT_DIR}/filter_data/Train_Data"
TRAIN_DATA="${TRAIN_DATA_DIR}/train.parquet"
VAL_DATA="${TRAIN_DATA_DIR}/test.parquet"
RUN_NAME="Toys_071"
SFT_PY="llm_train/sft_train.py"
OUTPUT_DIR="sft_results/${RUN_NAME}"
LOG_DIR="logs/${RUN_NAME}"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"
USE_LORA=false
mkdir -pv "${OUTPUT_DIR}"
mkdir -pv "${LOG_DIR}"


ACCELERATE_CMD=(
    accelerate launch
    $SFT_PY
    --model_name_or_path "${MODEL_DIR}"
    --train_data_path "${TRAIN_DATA}"
    --val_data_path "${VAL_DATA}"
)

if [ "${USE_LORA}" = "true" ]; then
    ACCELERATE_CMD+=(
        --use_lora True
        --lora_r 128
        --lora_alpha 128
        --lora_dropout 0.05
        --lora_target_modules "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    )
else
    ACCELERATE_CMD+=(--use_lora False)
fi

ACCELERATE_CMD+=(
    --per_device_train_batch_size 8
    --num_train_epochs 10
    --gradient_checkpointing True
    --bf16 True
    --deepspeed /llm_train/ds_config_zero2.json
    --output_dir $OUTPUT_DIR
    --logging_dir $LOG_DIR
    --logging_steps 10
    --eval_strategy epoch
    --eval_on_start False
    --save_strategy epoch
    --save_total_limit 1
    --metric_for_best_model eval_loss
    --greater_is_better False
    --load_best_model_at_end True
    --optim adamw_torch
    --learning_rate 1e-5
    --warmup_ratio 0.1
    --weight_decay 0.01
    --adam_beta1 0.9
    --adam_beta2 0.999
    --adam_epsilon 1e-8
    --max_grad_norm 1.0
    --dataloader_num_workers 16
    --remove_unused_columns False
)

${ACCELERATE_CMD[@]} >>${LOG_FILE} 2>&1 &
wait