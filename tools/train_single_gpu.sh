#!/bin/bash
# 单卡训练/评估，不启动 paddle.distributed.launch，避免 NCCL 多卡通信错误。
# 用法：./tools/train_single_gpu.sh  或  bash tools/train_single_gpu.sh
# 指定 GPU：CUDA_VISIBLE_DEVICES=1 ./tools/train_single_gpu.sh

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
python "$(dirname "$0")/train.py" "$@"
