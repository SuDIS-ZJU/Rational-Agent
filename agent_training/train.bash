#!/bin/bash

echo "--- 1. Exporting environment variables ---"
export CUDA_DEVICE_MAX_CONNECTIONS="1"
export WANDB_PROJECT="rational_agent_qwensmall_vl_lora"
export WANDB_MODE="offline"
export WANDB_DIR="./agent_training/fintune"
# export CUDA_VISIBLE_DEVICES=0

echo "--- 2. Launching torch.distributed.run ---"

/home4/can/miniconda3/envs/tongqwen/bin/python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=1 \
    ./agent_training/finetune_qwensmall.py \
    \
    --model_name_or_path ./Qwen2.5-VL-3B-Instruct \
    --data_path ./data/sft_qwensmall.json \
    --bf16 True \
    --fix_vit True \
    --output_dir ./agent_training/sft_output \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --eval_strategy no \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 1 \
    --learning_rate 1e-5 \
    --weight_decay 0.1 \
    --adam_beta2 0.95 \
    --warmup_ratio 0.01 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --report_to wandb \
    --model_max_length 10240 \
    --lazy_preprocess True \
    --use_lora \
    --q_lora \
    --gradient_checkpointing \
    --deepspeed ./agent_training/ds_config_zero2.json \
    --lora_target_modules "model\..*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"

echo "--- 3. Task launch complete ---"
