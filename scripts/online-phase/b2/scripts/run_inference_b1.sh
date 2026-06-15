DATA_CONFIG_PATH="./configs/data_config.json"
INPUT_PATH="../dataset/rag_w_think.json"
OUTPUT_DIR="../eval-result"

BAM_PATH="./models/bam/"
SAM_PATH="./models/sam/"
LOM_PATH="./models/lom/"

python -m src.infer.run \
    --data_config_path $DATA_CONFIG_PATH \
    --output_dir $OUTPUT_DIR \
    --bam_model_path $BAM_PATH \
    --sam_model_path $SAM_PATH \
    --lom_model_path $LOM_PATH \
    --input_sql_path $INPUT_PATH \
    --resume_from generator
