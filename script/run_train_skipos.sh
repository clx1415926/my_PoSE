#!/bin/bash
# PoSE + PI 训练脚本: 4k -> 64k
# 用法: bash run_train_skipos.sh

# 激活虚拟环境
source /root/paddlejob/workspace/env_run/venv310/bin/activate

# 配置参数
factor=16                    # 缩放因子: 64k / 4k = 16
rope_type=linear             # PI 位置编码 (linear scaling)

prefix=/root/paddlejob/workspace/env_run

# debug_mode="-m debugpy --listen 127.0.0.1:6679 --wait-for-client"
# python -m torch.distributed.run --nproc_per_node=1 ${debug_mode} src/train_pose.py \
deepspeed src/train_pose.py \
    --model_name_or_path ${prefix}/Llama-2-7b-hf \
    --train_data_path ${prefix}/data/pose_format/slim_4k_train.jsonl \
    --valid_data_path ${prefix}/data/pose_format/slim_4k_valid.jsonl \
    --test_data_path ${prefix}/data/pose_format/slim_4k_test.jsonl \
    --output_dir ${prefix}/ckpts/pose_pi_4k-64k/1_epoch_2 \
    --num_train_epochs 1 \
    --model_max_position_embeddings 4096 \
    --rope_scaling_type ${rope_type} \
    --rope_scaling_factor ${factor} \
    --inference_length 65536 \
    --per_device_train_batch_size 28 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --do_train True \
    --do_eval True \
    --do_predict True \
    --save_strategy "steps" \
    --save_steps 88 \
    --learning_rate 2e-5 \
    --warmup_steps 10 \
    --logging_steps 5 \
    --report_to "tensorboard" \
    --gradient_checkpointing True \
    --bf16 True \
    --deepspeed src/configs/deepspeed_config.json \
    --dataloader_num_workers 8 \
    --dataloader_pin_memory True \
