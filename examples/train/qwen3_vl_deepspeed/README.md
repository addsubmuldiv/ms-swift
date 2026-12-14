# Qwen3-VL GPU DeepSpeed MFU

交付分支 `delivery/qwen3-vl-deepspeed` 基于原版 [ms-swift `9a1155e53a0ba136c4cbeebf4dd9fb7e9b80b541`](https://github.com/modelscope/ms-swift/commit/9a1155e53a0ba136c4cbeebf4dd9fb7e9b80b541)。

在每台机器准备 CUDA 版 PyTorch、兼容的 FlashAttention 2、DeepSpeed 和 BF16 GPU。两台机器使用同一分支、相同路径和相同卡数。无需 Ascend 镜像。

```bash
cd /path/to/workspace
git clone https://github.com/addsubmuldiv/ms-swift.git
cd ms-swift
git checkout delivery/qwen3-vl-deepspeed
git rev-parse HEAD^  # 核对原版 SWIFT commit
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
| 8B LoRA dahua | train_8b_lora_1node_dahua.sh | train_8b_lora_2node_dahua.sh | 16K | [ZeRO-2](configs/dahua_zero2.json) |
| 32B LoRA dahua | train_32b_lora_1node_dahua.sh | train_32b_lora_2node_dahua.sh | 12K | [ZeRO-3](configs/dahua_zero3.json) |

默认 LoRA 使用 rank 16、alpha 32、dropout 0。`dahua` 使用 rank 64、alpha 128、dropout 0.05，两份配置均开启 `overlap_comm`。对比时为两组指定不同的 `OUTPUT_DIR`。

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

数据下载和校验工具位于 `scripts/visualweb/`，数据集格式转换见 `swift/dataset/dataset/visualweb.py`。启动脚本在每台机器上调用一次 `swift.dataset.qwen3_vl_cache`，只对超过 Packing 长度的样本重算长度，原始缓存保持不变。
