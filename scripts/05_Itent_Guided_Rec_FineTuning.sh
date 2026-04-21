#!/bin/bash


# student LLM infer
RUN_NAME="Toys_071"


CHECKPOINT_PATH="stage1/RL/GRPO_Toys_Results/${RUN_NAME}"

MODEL_PATH="/home/cuihongxi/stage1/RL/GRPO_Movie_Results/movielens_065_ori_item"
QUERY_PY="llm_server/llm_local_dir.py"
INPUT_JSON="data/Toys/all_data/all_data"
OUTPUT_JSON="data/Toys/all_data/all_data_res_065_ori_item/"
OUTPUT_LOG="data/Toys/all_data/all_data_same_T=0_sampe1.log"

echo "运行 Python 脚本..."
python3   $QUERY_PY \
  --model_name $CHECKPOINT_PATH \
  --input_dir $INPUT_JSON \
  --output_dir $OUTPUT_JSON \
  --log_file $OUTPUT_LOG \
  --prompt_key "prompt" \
  --batch_size 128 \
  --data_num  -1 \
  --max_tokens 1024 \
  --temperature 0 \
  --top_p 0.9 \  
  --n_sample 1 \





# embedding the infer result

python llm_train/emb_ray.py \
  --input_llm_data_dir data/Toys/all_data/all_data_res_065_ori_item/ \
  --input_train_data_dir data/Toys/all_data/all_data \
  --output_dir data/Toys/Toys_071/all_data_same_genres_T=0_embs/ \
  --embedding_model_path Qwen3-Embedding-8B \
  --log_file data/Toys/Toys_071/all_data_same_genres_T=0_embs/all_data_T=0_embs.log




# Fine-tunig

export CUDA_VISIBLE_DEVICES=0

DATA_DIR="data/Toys/flowdata_070"
EVAL_DATA="data/Toys/flowdata_070/filter_data/test_data_threshold0.71_window20.txt"
NOT_EVAL_DATA="data/Toys/flowdata_070/filter_data/test_data_threshold0.71_window20notfilter.txt"

TRAIN_DATA="data/Toys/Toys_071/all_data_same_genres_T=0_embs/train.txt"
DEV_DATA="data/Toys/flowdata_070/filter_data/val_data_threshold0.71_window20.txt"
NOT_DEV_DATA="data/Toys/flowdata_070/filter_data/val_data_threshold0.71_window20notfilter.txt"
CHECPOINT="results/Toys/SASRec/ori/dr=0.5_lr=1e-3_bs=128_Top5_CROSSBATCH_earlystop30/SASRec-Toys-01776503147.7076898.pt"
PRED_SAVE_PARH="${OUTPUT_DIR}/top5.json"
MAP_FILE_PATH="data/Toys/Train_Data/meta_des.json"
AUXLOSS="grpo"
# AUXLOSS="ori"

if [ "${AUXLOSS}" = "grpo" ]; then
    LOG_FREQ=100
    EVAL_FREQ=1000
else 
    LOG_FREQ=1
    EVAL_FREQ=1
fi


echo "LOG_FREQ: ${LOG_FREQ}"
echo "EVAL_FREQ: ${EVAL_FREQ}"


ITEMS_EMBSPATH="data/Toys/flowdata_070/filter_data/Train_Data/meta_des.npy"
PREB_EMD_PATH="data/Toys/Toys_071/all_data_same_genres_T=0_embs/prebs.npy"
NUM_SAMPLES=10
TOPK_NUM=50
LR=1e-4
BATCH_SIZE=128
Total_Step=10000
WARMUP=0.05
# BACKBONE="Mamba4Rec"
BACKBONE="SASRec"
# BACKBONE="GRU4Rec"
# BACKBONE="TTT4Rec"
# BACKBONE="LightSANs"
ITEMSIZE=11924
R=1
EARLY_STOP_STEP=10

VAL_DATA_SET="all_data" 
LOSS_TYPE="CROSSBATCH" # BCE,BPR,CROSSALL,CROSSBATCH
DECLINE="" 

SAVE_ITEM_EMBS="" 

HIDDEN_DROPOUT_PROB=0.5
ATTENTION_PROBS_DROPOUT_PROB=0.5

SEED=42

OUTPUT_DIR="/recmodel/results/Toys/${BACKBONE}/Toys_071/dr=${HIDDEN_DROPOUT_PROB}_lr=${LR}_bs=${BATCH_SIZE}_Top${NUM_SAMPLES}_${LOSS_TYPE}_earlystop${EARLY_STOP_STEP}${DECLINE}_R=${R}_seed=${SEED}_valdata=${VAL_DATA_SET}_eavlfreq=${EVAL_FREQ}"

TARGET_EPOCH=110

DATA_NAME="Toys"
NUM_SPLIT=6
CKP=0
DO_EVAL=""   


HIDDEN_SIZE=64
NUM_HIDDEN_LAYERS=2
HIDDEN_ACT="gelu"
# HIDDEN_DROPOUT_PROB=0.5
INITIALIZER_RANGE=0.02
MAX_SEQ_LENGTH=50

# Attention block
NUM_ATTENTION_HEADS=2
# ATTENTION_PROBS_DROPOUT_PROB=0.5

# Mamba block
D_STATE=32
D_CONV=4
EXPAND=2

# GRU block
EMBEDDING_SIZE=64

# TTT block
NUM_TTT_HEADS=4
MINI_BATCH_SIZE=16
ROPE_THETA=10000


# LR=1e-5
# BATCH_SIZE=128
EPOCHS=500

WEIGHT_DECAY=0.0
ADAM_BETA1=0.9
ADAM_BETA2=0.999
GPU_ID="0"
NO_CUDA=""  


N=200
M=10
NEG_SAMPLER="Uniform"

CL_TYPE="Radical"
START_EPOCH=30
K=0.05

TOPK=50
TOPKK=0
TARGET_R=0.0
logfile="$OUTPUT_DIR/${BACKBONE}.log"

python rec_model/run_finetune_full.py \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_DIR \
    --data_name $DATA_NAME \
    --num_split $NUM_SPLIT \
    --ckp $CKP \
    $DO_EVAL \
    \
    --hidden_size $HIDDEN_SIZE \
    --num_hidden_layers $NUM_HIDDEN_LAYERS \
    --hidden_act $HIDDEN_ACT \
    --hidden_dropout_prob $HIDDEN_DROPOUT_PROB \
    --initializer_range $INITIALIZER_RANGE \
    --max_seq_length $MAX_SEQ_LENGTH \
    --backbone $BACKBONE \
    \
    --num_attention_heads $NUM_ATTENTION_HEADS \
    --attention_probs_dropout_prob $ATTENTION_PROBS_DROPOUT_PROB \
    \
    --d_state $D_STATE \
    --d_conv $D_CONV \
    --expand $EXPAND \
    \
    --embedding_size $EMBEDDING_SIZE \
    \
    --num_TTT_heads $NUM_TTT_HEADS \
    --mini_batch_size $MINI_BATCH_SIZE \
    --rope_theta $ROPE_THETA \
    \
    --lr $LR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --log_freq $LOG_FREQ \
    --seed $SEED \
    --weight_decay $WEIGHT_DECAY \
    --adam_beta1 $ADAM_BETA1 \
    --adam_beta2 $ADAM_BETA2 \
    --gpu_id $GPU_ID \
    $NO_CUDA \
    \
    --N $N \
    --M $M \
    --neg_sampler $NEG_SAMPLER \
    --loss_type $LOSS_TYPE \
    --CL_type $CL_TYPE \
    --start_epoch $START_EPOCH \
    --K $K \
    --r $R \
    --auxloss $AUXLOSS \
    --topk $TOPK \
    --topkk $TOPKK \
    --target_r $TARGET_R \
    --items_embs_path $ITEMS_EMBSPATH \
    --pre_emd_path $PREB_EMD_PATH \
    --item_size $ITEMSIZE \
    --checkpoint_path $CHECPOINT \
    --num_samples $NUM_SAMPLES \
    --total_step $Total_Step \
    --warm_up $WARMUP \
    --eval_freq $EVAL_FREQ\
    --pred_save_path $PRED_SAVE_PARH \
    --map_file $MAP_FILE_PATH \
    --dev_data_path $DEV_DATA \
    --eval_data_path $EVAL_DATA \
    --notdev_data_path $NOT_DEV_DATA \
    --noteval_data_path $NOT_EVAL_DATA \
    --val_dataset $VAL_DATA_SET\
    --Topk_sample \
    $DECLINE \
    --use_batch_softmax \
    --early_stop_step  $EARLY_STOP_STEP\
    --both_eval \
    $SAVE_ITEM_EMBS \
    --item_embs_save_path  $ITEM_SAVE_PATH \
    --continue_train \
    --train_data_path $TRAIN_DATA 

