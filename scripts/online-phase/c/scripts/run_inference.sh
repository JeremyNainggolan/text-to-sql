  python -m src.infer.run \
      --data_config_path  ./configs/data_config.json \
      --bam_model_path    ./models/bam \
      --sam_model_path    ./models/sam \
      --lom_model_path    ./models/lom \
      --output_dir        ./outputs/ \
      --debug