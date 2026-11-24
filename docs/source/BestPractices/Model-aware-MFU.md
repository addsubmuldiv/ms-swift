# 模型结构 MFU：模型算量与芯片峰值

## 模型结构与算量（公式版本 1）

通过 `--callbacks perf_log_model` 启用，无需新增参数。按模型配置中的实际 `model_type` 和逐层结构解析，不按商品名或总参数量近似估算。与旧 `perf_log` 互斥，且不修改 `total_flos`。

### 当前支持范围与边界

| 模型族 / 代表型号 | 算量覆盖 | 支持边界 |
|---|---|---|
| Llama、Qwen2/3、Mistral、Gemma 1/2/3、Phi/Phi3、GPT2/GPT-NeoX、OLMo2、GLM-4 | 实际 Q/K/V/O 维度、GQA/MHA、滑窗、两矩阵或门控三矩阵 MLP | Gemma3 仅支持 `gemma3_text` 文本配置；训练后端须有对应模型实现 |
| Qwen2/3-MoE、Mixtral、GLM-4-MoE、GPT-OSS、MiniMax-M2、OLMoE | 激活 top-k、router、共享专家、逐层 dense/MoE 分布 | 不按全部存储专家参数计数；不支持会改变 token 分配算量的 capacity/drop/padding 配置 |

当前版本聚焦 **Transformers 全参文本 `causal_lm` SFT**（含 `padding_free` 与 Transformers 序列并行）：

- **Transformers 序列并行**：在模型切分序列前读取完整批次，仅 SP/ring 组的代表设备贡献分子；分母仍包含全部训练设备。
- **明确拒绝（fail-closed）**：以下路径会显式报错，而不是静默产出失真的 MFU 数值：
  - 非 `Seq2SeqTrainer` 训练器（例如 RLHF）或非 `causal_lm` 任务；
  - LoRA / 非全参 tuner，或语言模型包含冻结参数；
  - 量化模型、FP8/FP4 低精度、`use_liger_kernel` / `unsloth` 融合算子；
  - 多模态输入/结构、`n_gpu > 1`（DataParallel）、多卡 `hf_device_map` 以及自定义 `compute_sft_loss`；
  - 未注册的特殊架构（如 MLA、DSA、GDN 等）将在后续迭代中补齐。

### 公式与约定

令 `T` 为有效 token 数，`A=Σ S_i(S_i+1)/2` 为样本内的因果配对数。全参训练的线性层按实际矩阵形状统计 `6×T×矩阵元素数`；LM head 按实际选择的输出位置（支持 `logits_to_keep`）。MoE 使用激活 top-k、router 投影和共享专家（含 Qwen2-MoE 共享专家 gate），embedding lookup 不按稠密 GEMM 计算。

- **滑窗注意力**：支持基于 `layer_types` 或 `max_window_layers` 的混合全注意力与滑窗层，滑窗层按窗口内实际有效因果配对计数。
- **有效模型 FLOPs 口径**：eager/SDPA 即使物理上计算完整方阵，也按有效 causal 配对计数。Padding、梯度检查点重计算、通信与优化器增加窗口时间但不增加分子。Norm、softmax 与逐元素操作不包含在内。
- **窗口与指标**：训练窗口覆盖取数、前后向、通信和参数更新，在日志、评估和同步保存阶段暂停并在窗口边界同步设备。全局汇总后输出 `perf/model_flops`、`perf/model_tflops_per_device`、`perf/padding_ratio`、`perf/train_seconds`、`perf/mfu` 和累计 `perf/mfu_avg`；若任意 rank 统计不完整，全局共同告警并省略该窗口。

### 代码结构

- `swift/mfu/estimator.py`：纯 Python 结构解析、分项公式和窗口累计（`WindowAccumulator`），不导入 Torch、Trainer 或设备 API。
- `swift/mfu/peaks.py`：纯 Python 芯片峰值表与型号匹配逻辑。
- `swift/mfu/session.py`：批次有效 token/配对采集（`capture_workload`）、分布式归约（`TorchMfuRuntime`）、训练窗口状态机（`MfuSession`）与边界校验。
- `swift/mfu/hf.py`：Transformers `Seq2SeqTrainer` 适配（计算精度识别、序列并行代表设备选择与输入边界检查）。

## 芯片峰值

`--callbacks perf_log_model` 使用下表选择单个运行时训练设备（910C 按单 die 计）的 FP16/BF16 非稀疏矩阵算力，单位 TFLOPs/s。910C/950 资料核验日期：2026-11-17；其他型号沿用 2026-11-16 核验。

每条记录包含数值、型号匹配、来源和说明；纯表及匹配逻辑在 `swift/mfu/peaks.py`，设备查询在 `swift/mfu/session.py`。旧 `perf_log` 的行为保持不变。

| 设备 | 单卡 FP16/BF16 峰值 | 来源等级 | 来源与换算 |
|---|---:|---|---|
| A100 | 312 | 厂商规格 | [Source](https://www.nvidia.com/en-us/data-center/a100/): FP16/BF16 dense Tensor Core; full PCIe or SXM GPU. |
| H100 SXM | 989.4 | 厂商规格 | [Source](https://resources.nvidia.com/en-us-hopper-architecture): Hopper whitepaper v1.04, Table 1: explicit dense FP16/BF16 value. |
| H100 PCIe | 756 | 厂商规格 | [Source](https://resources.nvidia.com/en-us-hopper-architecture): Hopper whitepaper v1.04, Table 1; distinct from H100 NVL. |
| H100 NVL | 835.5 | 厂商规格 | [Source](https://www.nvidia.com/en-us/data-center/h100/): Per GPU, not a pair: published sparse 1671 / 2; rounded specification. |
| H200 SXM | 989.5 | 厂商规格 | [Source](https://www.nvidia.com/en-us/data-center/h200/): Published sparse 1979 / 2; rounded specification. |
| H200 NVL | 835.5 | 厂商规格 | [Source](https://www.nvidia.com/en-us/data-center/h200/): Per GPU: published sparse 1671 / 2; rounded specification. |
| B200 | 2200 | 厂商规格 | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 3: explicit dense 2.2 PFLOPs/s per GPU, rounded. |
| B300 | 2200 | 厂商规格 | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 3: explicit dense 2.2 PFLOPs/s per GPU, rounded. |
| GB200 GPU | 2500 | 厂商规格 | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 2: dense 180 PFLOPs/s / 72 GPUs; not per superchip. |
| GB300 GPU | 2500 | 厂商规格 | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 2: dense 180 PFLOPs/s / 72 GPUs; not per superchip. |
| L40S | 362.05 | 厂商规格 | [Source](https://www.nvidia.com/en-us/data-center/l40s/): Explicit dense FP16/BF16 entry; do not halve the separately rounded sparse value. |
| MI300X | 1307.4 | 厂商规格 | [Source](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf): Full OAM GPU, 304 CUs; excludes partitioned devices. |
| MI325X | 1307.4 | 厂商规格 | [Source](https://ir.amd.com/news-events/press-releases/detail/1220/amd-delivers-leadership-ai-performance-with-amd-instinct-mi325x-accelerators): Full OAM GPU, 304 CUs; excludes partitioned devices. |
| MI350X | 2300 | 厂商规格 | [Source](https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-arch/mi350.html): Full OAM GPU, 256 CUs; published rounded dense 2.3 PFLOPs/s. |
| MI355X | 2500 | 厂商规格 | [Source](https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-arch/mi350.html): Full OAM GPU, 256 CUs; published rounded dense 2.5 PFLOPs/s. |
| Ascend 910B1 | 378.88 | 厂商参考，近似值 | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification. |
| Ascend 910B2 | 353.89 | 厂商参考，近似值 | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification. |
| Ascend 910B3 | 294.91 | 厂商参考，近似值 | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; Atlas FP16 313/376 specifications have a different scope. |
| Ascend 910B4 | 270 | 厂商参考，近似值 | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification. |
| Ascend 910C (24-Cube die) | 376 | 论文配置参考 | [Source](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1): CloudMatrix384 section 3.3.1: ~376 per die, ~752 per two-die package; requires 24 visible Cube cores. |
| Ascend 950DT (36 Cube) | 486 | 架构能力档 | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 36-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950DT (32 Cube) | 432 | 架构能力档 | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 32-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950DT (28 Cube) | 378 | 架构能力档 | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 28-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950PR (32 Cube) | 432 | 架构能力档 | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 32-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950PR (28 Cube) | 378 | 架构能力档 | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 28-Cube profile; Cube only, not a verified board/clock SKU. |

## 选择与边界

- 仅匹配 FP16/BF16，分母不使用 FP8、INT8 TOPS 或结构化稀疏宣传值。MoE 激活专家少，也不等同于硬件 2:4 稀疏。
- H100/H200 必须能区分 SXM、PCIe、NVL。H100 的 `80GB HBM3` 名称可识别为 SXM。H200 SXM 和 NVL 都有 141 GB HBM3e，峰值查询需要明确的制式。只有家族名、同时匹配多个型号或未知型号时省略 MFU，保留吞吐。
- Transformers 混合精度训练按运行时计算精度选择峰值。
- GB200/GB300 的数值按单个 GPU 归一化，不按双 GPU Superchip 或整个 NVL72 机架计数。B200/B300 使用当前 Technical Brief v2.1 直接列出的 2.2 PFLOPs/s，保留发布值的舍入精度，不与其他资料的 2250 混为精确同一规格。
- H100 SXM 的 989.4 来自白皮书直接列出的 dense 值；H200 SXM 的 989.5、NVL 的 835.5 来自网页 sparse 值除以 2，原资料有舍入。L40S 使用直接公布的 362.05，不从另一项舍入的 sparse 733 反推。
- 显式 MIG/vGPU/AMD 分区名称不套用整卡数值；ROCm 运行时还核对可见 CU 数是否为完整 GPU。其他隐藏式虚拟化/资源限制无法仅靠设备名称穷尽识别，已知此类部署应显式提供对应资源的峰值。
- A800/H800/H20、RTX 和其他芯片尚未在此表启用：未取得足够明确的匹配型号及精度资料时不从相近型号推断。

## Ascend 参考值的限制

910B1/B2/B3/B4 的数值来自华为云公开仓库的 MFU 计算参考，原文明确标为近似值，**不等于对应板卡的已核实硬件规格**。自动匹配后在启动日志输出 `source=vendor_reference`、来源 URL 和数值，并提示其参考性质。

[Atlas 800T A2 技术白皮书 16](https://e.huawei.com/cn/documents/products/computing/b0b253c4d5da4e05ba80a39e3dc65fd2)，PDF 第 45 页/文档第 36 页，按采购配置列出单处理器 313/376 TFLOPs/s 的稳定峰值稠密 FP16 算力；没有在该表提供 BF16 或直接列出 B1/B2/B3/B4 映射。它与华为云参考表的适用口径不同，不能用来证明本机 BF16 峰值就是 313、376 或旧代码的 354。

## 910C、950 DT 与 950 PR

- **910C**：[华为参与的 CloudMatrix384 论文 §3.3.1](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1)给出单 die 约 376、双 die 封装约 752 TFLOPs/s 的稠密 FP16/BF16 算力。自动匹配要求设备名称明确为 910C 且可见 Cube 核数为 24，使用 376；48 核整封装或缺少核数时不猜测。8 个封装以 16 个 die 分别训练时，集群分母为 16×376=6016，而不是 16×752。日志标记 `source=research_profile`。尚未验证 `Ascend910_93xx` 等内部型号映射，继续保留未知设备处理。
- **950 DT/PR**：[华为官方架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)表 3-1、PDF 第 13–14 页，区分 Cube 与 Cube+Vector 总算力。950 DT 的 36/32/28 Cube 档对应 486/432/378 TFLOPs/s；950 PR 的 32/28 Cube 档对应 432/378。该 MFU 分子主要统计矩阵运算，因此选择 Cube 栏，不使用包含 Vector 的总数，也不从 FP8 宣传值折半推断。
- `torch.npu.get_device_properties(...).cube_core_num` 提供可见 Cube 核数；不能用 `multi_processor_count` 替代。新档位缺少 Cube 元信息、核数不在已公开档位中时不输出 MFU。950 支持明确的 DT/PR 家族名及 `_95...` 后缀，仍须满足核数条件；不能只凭 `Ascend950` 选择分母。
- 950 自动值属于架构能力档，日志标记 `source=architecture_profile`，不等于对应订货板卡/频率的最终核定值。

## 人工覆盖与对比

已有 `DEVICE_TFLOPS` 优先于表，单位为单个设备的 TFLOPs/s，要求正且有限；不需要新增开关。覆盖值的适用精度及设备资源由使用者核实。

```bash
swift sft ... --callbacks perf_log_model
# 已确认单卡峰值后，可沿用现有覆盖方式：
DEVICE_TFLOPS=312 swift sft ... --callbacks perf_log_model
```

比较旧/新公式时，应保持模型、输入、精度、设备数和峰值分母一致。旧版默认用 GEMM 实测吞吐作分母；直接比较各自默认 MFU 会同时混入分子、计时和分母变化。固定同一窗口时间、用旧/新 FLOPs 分别换算，可单独观察分子差异。仅换表或按另一芯片峰值换算，不是该芯片上的性能实测。
