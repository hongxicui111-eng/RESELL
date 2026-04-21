DATA2_PY="data_prepare/data_process_part2.py"

DATA_SPLIT_DIR="data/Toys/flowdata_070"
THRESHOLD=0.71 
WINDOW_SIZE=20
TEST_JSON_FILE="${DATA_SPLIT_DIR}/filter_data/test_data_threshold${THRESHOLD}_window${WINDOW_SIZE}.json"
USER_DATA="${DATA_SPLIT_DIR}/filter_data/train_data_threshold${THRESHOLD}_window${WINDOW_SIZE}.txt"
MEAT_FILE="${DATA_SPLIT_DIR}/id_meta_data_des.json"
TOPK=20
TRAIN_DATA_DIR="${DATA_SPLIT_DIR}/filter_data/Train_Data"



python3 $DATA2_PY \
    --info_file "$OUTPUT_JSON" \
    --test_json_file "$TEST_JSON_FILE" \
    --user_data "$USER_DATA" \
    --meta_file "$MEAT_FILE" \
    --embedding_model "$EMBEDDING_MODEL" \
    --window_size "$WINDOW_SIZE" \
    --topk "$TOPK" \
    --save_dir "$TRAIN_DATA_DIR"