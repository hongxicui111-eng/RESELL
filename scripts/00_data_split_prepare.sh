

DATA_PY="data_prepare/data_process_part1.py"

DATA_SOURCE_DIR="data/Toys"
DATA_SPLIT_DIR="data/Toys/flowdata_070"
DATA_TYPE="Toys"
CUTTING_TIME="2001-01"
EMBEDDING_MODEL="Qwen3-Embedding-8B"
TEACHER_MODEL="Qwen3-30B-A3B-Instruct-2507"
THRESHOLD=0.71 
WINDOW_SIZE=20

python3 $DATA_PY \
    --data_source_dir "$DATA_SOURCE_DIR" \
    --data_split_dir "$DATA_SPLIT_DIR" \
    --data_type "$DATA_TYPE" \
    --cutting_time "$CUTTING_TIME" \
    --embedding_model "$EMBEDDING_MODEL" \
    --teacher_model "$TEACHER_MODEL" \
    --threshold "$THRESHOLD" \
    --window_size "$WINDOW_SIZE"