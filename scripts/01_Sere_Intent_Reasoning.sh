
MODEL_PATH="Qwen3-235B-A22B-Instruct-2507"

QUERY_PY="data_prepare/llm_query_large.py"

DATA_SOURCE_DIR="data/Toys"
DATA_SPLIT_DIR="data/Toys/flowdata_070"
DATA_TYPE="Toys"
THRESHOLD=0.71 
WINDOW_SIZE=20

INPUT_JSON="${DATA_SPLIT_DIR}/filter_data/train_data_threshold${THRESHOLD}_window${WINDOW_SIZE}.json"
OUTPUT_JSON="${DATA_SPLIT_DIR}/filter_data/train_data_threshold${THRESHOLD}_window${WINDOW_SIZE}_res.json"
OUTPUT_LOG="${DATA_SPLIT_DIR}/filter_data/train_data_threshold${THRESHOLD}_window${WINDOW_SIZE}_res.log"
python3   $QUERY_PY \
  --model_name $MODEL_PATH \
  --input_json $INPUT_JSON \
  --output_json $OUTPUT_JSON \
  --log_file $OUTPUT_LOG \
  --prompt_key "prompt" \
  --batch_size 128 \
  --max_tokens 20480 \
  --temperature 0.6 \
  --top_p 0.9 \
  --tp_per_worker 8 \
  --workers_per_node 1 \
