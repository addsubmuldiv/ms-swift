# Qwen3-VL GPU DeepSpeed MFU

在每台机器准备 CUDA 版 PyTorch、兼容的 FlashAttention 2、DeepSpeed 和 BF16 GPU。两台机器使用同一分支、相同路径和相同卡数。无需 Ascend 镜像。

```bash
cd /path/to/ms-swift
python -m pip install -e . deepspeed qwen-vl-utils
python -m pip install flash-attn --no-build-isolation
cd examples/train/qwen3_vl_deepspeed
export MODEL_PATH=/path/to/model
export DATASET_PATH=/path/to/shared-cache/train
```

已有 VisualWebInstruct 共享 Arrow 缓存可直接训练。首次生成时只需在一台机器执行，确保两台机器均可读取缓存。

```bash
export RAW_DATA_PATH=/path/to/visualwebinstruct
export CACHE_ROOT=/path/to/shared-cache
bash prepare.sh sample  # ModelScope 下载全部分片，抽取 5% 预处理
# 全量改用 bash prepare.sh full，使用新的 CACHE_ROOT
```

| 训练 | 单机 | 双机 | 默认 packing | DeepSpeed |
|---|---|---|---|---|
| 8B 全参 | train_8b_full_1node.sh | train_8b_full_2node.sh | 16K | ZeRO-2 |
| 8B LoRA | train_8b_lora_1node.sh | train_8b_lora_2node.sh | 16K | ZeRO-2 |
| 32B 全参 | train_32b_full_1node.sh | train_32b_full_2node.sh | 12K | ZeRO-3 |
| 32B LoRA | train_32b_lora_1node.sh | train_32b_lora_2node.sh | 12K | ZeRO-3 |

```bash
# 单机
MAX_STEPS=20 bash train_8b_full_1node.sh

# 双机均设置主节点可达 IP
export MASTER_ADDR=主节点IP
# 仅主节点
NODE_RANK=0 MAX_STEPS=20 bash train_8b_full_2node.sh
# 仅从节点
NODE_RANK=1 MAX_STEPS=20 bash train_8b_full_2node.sh
```

默认每机 8 卡、端口 29500，可设置 `NPROC_PER_NODE`、`MASTER_PORT`、`PACKING_LENGTH`、`MBS`、`GRAD_ACCUM`、`OUTPUT_DIR`。超长样本会在每台机器的 `TMPDIR` 生成临时缓存，需预留空间。默认跑一轮，仅记录性能，不保存权重。每次测试建议指定新的输出目录。GPU 配置为起测值，尚未实卡测速。
