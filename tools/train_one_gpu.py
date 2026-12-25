#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
单卡训练入口：不经过 paddle.distributed.launch，避免多卡时的 NCCL 报错。
用法：python tools/train_one_gpu.py --eval
      或指定 GPU：CUDA_VISIBLE_DEVICES=1 python tools/train_one_gpu.py --eval
"""
import os
import sys
import subprocess

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    train_py = os.path.join(script_dir, 'train.py')

    env = os.environ.copy()
    if not env.get('CUDA_VISIBLE_DEVICES', '').strip():
        env['CUDA_VISIBLE_DEVICES'] = '0'
    # 去掉分布式相关环境变量，使 train.py 以单进程运行
    for key in list(env.keys()):
        if key.startswith('PADDLE_') and key in (
            'PADDLE_TRAINER_ID', 'PADDLE_TRAINERS_NUM', 'PADDLE_MASTER',
            'PADDLE_GLOBAL_SIZE', 'PADDLE_LOCAL_SIZE', 'PADDLE_GLOBAL_RANK',
            'PADDLE_LOCAL_RANK', 'PADDLE_NNODES', 'PADDLE_TRAINER_ENDPOINTS',
            'PADDLE_CURRENT_ENDPOINT'
        ):
            del env[key]

    cmd = [sys.executable, '-u', train_py] + sys.argv[1:]
    sys.exit(subprocess.run(cmd, env=env, cwd=root_dir).returncode)

if __name__ == '__main__':
    main()
