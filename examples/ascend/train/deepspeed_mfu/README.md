# ms-swift DeepSpeed 复现指南

环境：ARM64、Ascend 950DT/A5、Docker；单机8卡，双机各8卡。以下命令均在宿主机执行，`/path/to/...` 替换为本机真实路径。

## 1. 拉取镜像

```bash
# Qwen3-VL 8B / 32B
docker pull ccr.ccs.tencentyun.com/addsubmuldiv/ms-swift:qwen3-vl-20261205-arm64
# Qwen3.5-35B-A3B
docker pull ccr.ccs.tencentyun.com/addsubmuldiv/ms-swift:20261203-arm64
npu-smi info

cd /path/to/workspace
git clone --branch feat/ascend-deepspeed-mfu --single-branch https://github.com/addsubmuldiv/ms-swift.git
cd ms-swift/examples/ascend/train/deepspeed_mfu
```

后续均在该目录执行。脚本将当前仓库的 swift 源码和插件只读挂载到容器，CANN、FLA 和 Ascend C 算子库由镜像提供。原验证环境需要 `--privileged`，仅限可信且获授权的机器。

## 2. 获取数据并预处理

模型权重：[Qwen3-VL-8B](https://modelscope.cn/models/Qwen/Qwen3-VL-8B-Instruct)、[Qwen3-VL-32B](https://modelscope.cn/models/Qwen/Qwen3-VL-32B-Instruct)、[Qwen3.5-35B-A3B](https://modelscope.cn/models/Qwen/Qwen3.5-35B-A3B)，使用完整官方 BF16 权重。

数据集：[ModelScope — TIGER-Lab/VisualWebInstruct](https://modelscope.cn/datasets/TIGER-Lab/VisualWebInstruct)，60个Parquet分片与原实验数据SHA256完全一致。修改 `download_data.sh` 中的 `RAW_DATA_PATH` 后执行：

```bash
bash download_data.sh
```

任选 `prepare_full.sh` 或 `prepare_sample.sh`，修改脚本顶部：

```bash
MODEL_PATH=/path/to/vl-model
RAW_DATA_PATH=/path/to/visualwebinstruct
CACHE_ROOT=/path/to/shared-cache
```

```bash
# 全量：360781条
bash prepare_full.sh
# 或 5%：18039条
bash prepare_sample.sh
```

若同时生成两种缓存，使用不同的 `CACHE_ROOT`。**两个 VL 模型共用同一份缓存，预处理不设置单样本长度上限。** 结果为 `/path/to/shared-cache/train`。Qwen3.5 历史最佳使用独立 mock 数据，修改 `prepare_mock.sh` 的 `MODEL_PATH`、`CACHE_ROOT` 后执行 `bash prepare_mock.sh`（需自行将获授权的 `mock-data.tar.gz` 放在本目录，包含 `mock-data/mock-dataset.jsonl` 和 `mock-data/mock-image.jpg`）。

## 3. 启动训练

打开对应训练脚本，只修改两个路径：

```bash
MODEL_PATH=/path/to/model
DATASET_PATH=/path/to/shared-cache/train
```

`DATASET_PATH` 填预处理生成的 `train` 目录；脚本中的 `PACKING_LENGTH`、`MBS`、`GRAD_ACCUM` 已设好。**默认 `MAX_STEPS=-1`、`NUM_TRAIN_EPOCHS=1`，按所填缓存训练一轮，而非仅跑历史 MFU 短测的几步。**需要调整序列长度时只改 `PACKING_LENGTH`（超长样本在训练时按 Packing 长度处理，公共缓存不变）。

| 模型/训练 | 单机脚本 | Packing | 双机脚本 | Packing |
|---|---|---:|---|---:|
| VL 8B 全参 | `train_small_full.sh` | 16K | `train_small_full_dual.sh` | 16K |
| VL 32B 全参 | `train_large_full.sh` | 48K | `train_large_full_dual.sh` | 12K |
| VL 8B LoRA | `train_small_lora.sh` | 16K | `train_small_lora_dual.sh` | 16K |
| VL 32B LoRA | `train_large_lora.sh` | 16K | `train_large_lora_dual.sh` | 16K |
| Qwen3.5 全参 mock | `train_moe_full.sh` | 32K | `train_moe_full_dual.sh` | 80K |

**单机示例：**

```bash
cd /path/to/workspace/ms-swift/examples/ascend/train/deepspeed_mfu
bash train_small_full.sh
# 只测 MFU（可选，跑 100 个 optimizer step）
MAX_STEPS=100 bash train_small_full.sh
# 或训练两轮
NUM_TRAIN_EPOCHS=2 bash train_small_full.sh
```

**双机示例（两台都执行同一脚本）：**

```bash
cd /path/to/workspace/ms-swift/examples/ascend/train/deepspeed_mfu
export MASTER_ADDR='主节点真实IP'
export MASTER_PORT=29711
export HCCL_SOCKET_IFNAME='实际通信网卡名'
export NODE_RANK=0  # 主节点填0，从节点填1
bash train_small_full_dual.sh
```

路径对应：脚本目录 → `/repro`，`MODEL_PATH` → `/models/<模型名>`，`DATASET_PATH` → `/data/train`，预处理输出 → `/cache/train`，训练输出 → `/output`。

结果保存在终端打印的 `Output:` 目录下，查看 `output/args.json`（实际步数上限、epoch 等）和 `output/logging.jsonl`（进度及 MFU）。这些性能预设仍不保存 checkpoint；Qwen3.5 mock 只有 640 条样本，一轮本身就较短。计算稳态 MFU（以8B单机全参为例）：

```bash
python3 mfu_summary.py /path/to/experiment-output/output/logging.jsonl --devices 8 --start 3 --end 12
```

历史MFU：8B全参单双机60.82%/47.19%，32B全参60.04%/52.13%，8B LoRA 55.20%/55.48%，32B LoRA 52.95%/52.32%，Qwen3.5 mock 33.40%/39.44%。统一缓存后的实际MFU以重新实测为准。

测试环境说明：`tests/mfu` 在 PEFT 0.18.0 下通过。PEFT 0.22.0 下有两项 MoE 专家参数 LoRA FLOPs 对照失败，使用 `target_parameters` 时请单独核验 MFU。
