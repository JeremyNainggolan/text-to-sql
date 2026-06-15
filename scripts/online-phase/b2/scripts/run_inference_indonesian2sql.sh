DATA_CONFIG_PATH="./configs/data_config_indonesian2sql.json"
INPUT_PATH="../eval-indonesian2sql/outputs/qwen_rag_indonesian2sql.json"
OUTPUT_DIR="../eval-indonesian2sql/outputs/indonesian2sql/v2"

BAM_PATH="./models/bam/"
SAM_PATH="./models/sam/"
LOM_PATH="./models/lom/"

CUDA_VISIBLE_DEVICES=6 python -m src.infer.run \
    --data_config_path $DATA_CONFIG_PATH \
    --output_dir $OUTPUT_DIR \
    --bam_model_path $BAM_PATH \
    --sam_model_path $SAM_PATH \
    --lom_model_path $LOM_PATH \
    --input_sql_path $INPUT_PATH \
    --resume_from bam
