#!/bin/bash

# ================= GPU 设置 =================
export CUDA_VISIBLE_DEVICES=1

# ================= 基本路径 =================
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

OUTPUT_DIR="$(dirname "$CHECPOINT")/all_eval_ids"

EAVL_Topk=100
PRED_SAVE_PARH="${OUTPUT_DIR}/top${EAVL_Topk}.json"
MAP_FILE_PATH="/data/Toys/flowdata_070/filter_data/Train_Data/meta_des.json"

AUXLOSS="ori"

if [ "${AUXLOSS}" = "grpo" ]; then
    LOG_FREQ=100
    EVAL_FREQ=1000
else 
    LOG_FREQ=1
    EVAL_FREQ=1
fi



ITEMS_EMBSPATH="data/Toys/flowdata_070/filter_data/Train_Data/meta_des.npy"
PREB_EMD_PATH="recmodel/data/Toys/Toys_071/all_data_same_genres_T=0_embs/prebs.npy"
NUM_SAMPLES=5
TOPK_NUM=40
LR=1e-3
BATCH_SIZE=128
Total_Step=10000
WARMUP=0.05
# BACKBONE="Mamba4Rec"
# BACKBONE="LightSANs"
# BACKBONE="TTT4Rec"
BACKBONE="SASRec"
# BACKBONE="GRU4Rec"
ITEMSIZE=11924
R=0.5
EARLY_STOP_STEP=30

VAL_DATA_SET="all_data" 
LOSS_TYPE="CROSSBATCH" # BCE,BPR,CROSSALL,CROSSBATCH
DECLINE="" 

SAVE_ITEM_EMBS="" 

HIDDEN_DROPOUT_PROB=0.5
ATTENTION_PROBS_DROPOUT_PROB=0.5
ITEM_SAVE_PATH="results/ori/bs=128_lr=1e-3_early30stop/SASRec-Toys-itemembs.npy"

TARGET_EPOCH=110

DATA_NAME="Sports"
NUM_SPLIT=6
CKP=0
DO_EVAL="--do_eval"   


HIDDEN_SIZE=64
NUM_HIDDEN_LAYERS=2
HIDDEN_ACT="gelu"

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
SEED=42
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
    --Topk_sample \
    $DECLINE \
    --use_batch_softmax \
    --early_stop_step  $EARLY_STOP_STEP\
    $SAVE_ITEM_EMBS \
    --item_embs_save_path  $ITEM_SAVE_PATH \
    --train_data_path $TRAIN_DATA \
    --save_eval \
    --eval_sim \
    --eval_topk $EAVL_Topk 