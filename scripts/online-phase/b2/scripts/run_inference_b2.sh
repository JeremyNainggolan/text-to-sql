DATA_CONFIG_PATH="./configs/data_config.json"
INPUT_PATH="../eval-result/tasi113_baseline/tasi113_baseline.json"
OUTPUT_DIR="../eval-result/tasi113_eval_b2"

BAM_PATH="./models/bam/"
SAM_PATH="./models/sam/"
LOM_PATH="./models/lom/"
REFERENCE_PATH="../../../dataset/dev/final-relabelled/dev.json"

python -m src.infer.run \
    --data_config_path $DATA_CONFIG_PATH \
    --output_dir $OUTPUT_DIR \
    --bam_model_path $BAM_PATH \
    --sam_model_path $SAM_PATH \
    --lom_model_path $LOM_PATH \
    --input_sql_path $INPUT_PATH \
    --resume_from generator \
    --complexity_reference_path=$REFERENCE_PATH \
    --debug_max_show 5 \
    --debug
