# 模型结构 MFU：模型算量与芯片峰值

## 模型结构与算量（公式版本 7）

启用方式仍为 `--callbacks perf_log_model`，不增加开关。按配置中的实际 `model_type` 和逐层结构解析，不用商品名或总参数量推断。

### LoRA 的梯度计划

支持文本 SFT 的普通线性/参数 LoRA、DoRA、embedding LoRA、AdaLoRA，以及 bitsandbytes 4-bit QLoRA。沿用已有 tuner、量化参数和 `--callbacks perf_log_model`，不增加开关。公式版本 7 增加压缩、索引器、gate-only 梯度计划和实际执行阶段计数。训练后端仍须实现相应适配器；当前 mcore-bridge 并行 LoRA 层明确拒绝 DoRA，不能用 MFU 支持替代训练功能支持。

| 执行路径 | 计数 |
|---|---|
| 冻结基座矩阵，输入需要梯度 | 前向 + dX，即 `4TW`；冻结权重不等于跳过输入梯度 |
| 冻结基座矩阵，输入不需要梯度 | 仅前向，即 `2TW` |
| 可训练基座副本，例如 `modules_to_save=lm_head` | 另计 dW；与输入梯度组合为 `4TW` 或 `6TW` |
| 激活上的 LoRA A/B | 分别按实际矩阵及梯度路径计数；A 的输入无需梯度时是 `4TW_A`，B 通常为 `6TW_B` |
| PEFT `target_parameters` 的权重 LoRA | 实际先构造 `BA`，再执行完整权重乘法；计入有效权重梯度，并按每微批次计权重重建的前反向，不能套用按 token 的 A/B 公式 |
| DoRA | 另计每微批次的 detached 方向矩阵计算；兼容直接 `BA` 和 PEFT 的 `B(A(eye))` 路径；非零 dropout 无法复用基座输出时另计矩阵乘 |
| embedding LoRA | A 查表不算稠密 GEMM，B 按有效 token、实际 rank 和梯度路径计数；embedding DoRA 另计方向矩阵 |
| AdaLoRA | 按实际 A/B 张量尺寸计数。E 的零值掩码不跳过稠密矩阵乘。正交正则每次执行时计 Gram 矩阵前向，正则项参与反向时再计相应梯度 |
| bitsandbytes 4-bit QLoRA | 用解量化后的逻辑矩阵尺寸计数，按 FP16/BF16 compute dtype 选择峰值；不以 packed storage 元素数或 INT4 TOPS 计数；解量化开销不计入分子 |

矩阵维度、激活 adapter、冻结状态与 rank 均来自已加载模块，支持层间 rank 差异及 LM head 输出裁剪。MoE 沿用同构专家的 top-k 计数，要求各路由专家的适配器布置一致；不同专家的异构 rank/选择性适配需要逐步的专家分配统计。

`swift/mfu/lora.py` 与 `swift/mfu/adapters.py` 在首个完整训练微批次观察输入/输出梯度标记及方向矩阵调用尺寸，不保存激活值；梯度检查点的有梯度重计算优先于无梯度前向。成功反向后移除探针、归约逻辑计划，再计算首个窗口，首步仍打印 MFU。后续不保留逐层统计 hook，仅在首个解码层保留输入梯度路径校验。adapter 集合、冻结状态和输入梯度路径须保持固定；后续路径变化时明确省略窗口，初始微批次或数据副本混用不同路径时拒绝生成混合计划。Megatron 另按 TP/EP 参数分片与 DP/CP 副本归一化；PP 汇总各阶段，不能直接累加本地可训练参数数量。

LoRA 验证包含真实 CPU 前反向矩阵计数、NPU Transformers SFT/FSDP2 和 MCore 0.19 的普通 LoRA 训练。DoRA、embedding LoRA、AdaLoRA 增加独立算量对照。当前量化支持限于 bitsandbytes 4-bit FP16/BF16 计算，不包含 AWQ/GPTQ、LLM.int8 或 FP8。路由专家 DoRA 的方向重建依赖每微批次实际命中的专家数，尚未覆盖；在 MoE 非专家投影上使用 DoRA 不受该限制。DeepSeek-V4 压缩投影的前向使用全部有效 token，反向使用完整压缩块的 token；分别观察基座和 A/B 梯度，并区分滑窗、CSA/HCA 注意力及 mHC 混合。DSA 辅助索引器独立处理 detached 输入、冻结权重和实际 A/B 梯度。上述压缩投影和索引器专项目前限普通 A/B LoRA；DoRA、AdaLoRA、参数重建组合仍明确拒绝。GDN 只训练 gate 时，递推按 9KVD 计数（全反向 15KVD、纯前向 5KVD）；这是同一 delta-rule 分析口径，不是具体 chunk kernel 的指令计数。MLA 的 LoRA 使用后端提供输入梯度的正常训练路径，例如 Swift 的梯度检查点路径。混合精度 LoRA 仍按训练精度（QLoRA 使用解量化 compute dtype）的设备峰值归一化，不是逐精度硬件指令计数。

| 模型族 / 代表型号 | 新增计数 | 支持边界 |
|---|---|---|
| Llama、Qwen2/3、Mistral、Gemma 1/2/3、Phi/Phi3、GPT2/GPT-NeoX、OLMo2 | 实际 Q/K/V/O 维度、GQA/MHA、滑窗、两矩阵或门控三矩阵 MLP | Gemma3 只解析文本子配置；训练后端须有对应模型实现 |
| Qwen2/3-MoE、Mixtral、GPT-OSS、MiniMax-M2、OLMoE | 激活 top-k、router、共享专家、逐层 dense/MoE 分布 | 不按全部存储专家参数计数；不支持会改变 token 分配算量的 capacity/drop/padding 配置 |
| GLM-4 / GLM-4.5、4.6、4.7 | `glm4` 的 GQA；`glm4_moe` 的 dense 前缀、激活专家、共享专家和 router | 全参文本 SFT；旧 ChatGLM remote-code 结构不自动映射 |
| GLM-4.7-Flash | `glm4_moe_lite` 的 MLA 与逐层 dense/MoE 分布 | 不把它当作 GLM-4.7 的普通 GQA |
| GLM-5 / 5.1 / 5.2 / 5.3 | `glm_moe_dsa` 的 MLA、稀疏主 Attention、轻量索引器；识别实际索引复用与 Megatron 的 latent Attention | Transformers LM loss；Megatron 另计索引器辅助训练与 teacher QK |
| DeepSeek-V2 / V3 / V3.1 | MLA、激活专家、共享专家和 dense/MoE 分布 | 保留已有支持；以实际配置类型为准 |
| DeepSeek-V3.2 | `deepseek_v32` 的 DSA 与索引器 | 原发布权重含 FP8 量化配置时仍拒绝；需实际的非量化训练模型及匹配实现 |
| Qwen3-Next / Qwen3.5 dense、MoE | Gated Attention 的额外 Q gate；逐层 GDN、投影、深度卷积、递推状态；MoE/shared gate | 包含 `qwen3_5[_moe]` 外层配置的文本执行和下述视觉执行适配 |
| Qwen3.8-Flash-Next | 实际类型 `qwen4_exp[_text]`；GDN、压缩块 QSA 索引、可配置分支残差门控、N-gram PLE 投影与卷积 | 完整 Transformers 小模型已做 910B3 文本训练；Megatron 验证需要对应 GDN/QSA runtime |
| DeepSeek-V4 | 共享 KV、分组输出投影、CSA/HCA 压缩与索引、滑窗、mHC、激活专家与共享 MLP | HF 小模型 CPU/H20 前反向 GEMM 及 H20 BF16 LoRA 三步验证；本次 Megatron 最高固定 0.19，没有可用的 V4 训练实现，不能据此声明 Megatron V4 已验收 |

上表是算量覆盖，不是训练后端支持承诺。两套后端通过 `FlopsExecution` 提供实际执行信息，不依赖具体 Python 类名；Megatron 通过 PP 组汇总全局层号，每层只计一次。使用当前 MegatronAdaptor 的兼容版本，验证固定 MCore 0.19.0，不为支持新模型升级到 0.20。支持标准布局的 Megatron VPP/MTP；HF 配置带 MTP 描述不代表标准 causal-LM forward 执行了 MTP。

### 公式与约定

令 `T` 为有效 token 数，`A=Σ S_i(S_i+1)/2` 为样本内的因果配对数。全参训练的线性层按实际矩阵形状统计 `6×T×矩阵元素数`；LM head 按实际选择的输出位置。MoE 使用激活 top-k，embedding lookup 不按稠密 GEMM 计算。

- **GDN**：令 `K=key_head_dim`、`V=value_head_dim`、`H_v=value_heads`，递推项沿用 [verl 的约定](https://github.com/verl-project/verl/blob/main/verl/utils/flops_counter.py)，为每个 GDN 层 `15 K V H_v T`。卷积另计 `6×kernel×channels×T`。这不是逐算子的精确计数：chunk 转换、状态衰减和逐元素操作不包含在内。
- **DSA**：主 Attention 的配对为 `Σ_i Σ_{t=1..S_i} min(t, index_topk)`。索引器仍扫描因果前缀。仅 LM loss 时，整数 top-k 不传梯度，索引投影计 `2TW`。Megatron 开启索引器辅助损失时，实际实现将输入 detach，投影只有 forward 和 dW，计 `4TW`；另计 score 反向及无梯度 teacher QK，区分 dense/sparse 辅助损失。索引复用层不重复计算 indexer。
- **MLA 执行维度**：HF 展开的 QK/AV 每配对为 `6×heads×(qk_nope+qk_rope+v_dim)`；MCore 0.19 absorbed MLA 使用 latent KV，为 `6×heads×(2×kv_rank+qk_rope)`，teacher QK 维度也相应变化。仅靠同一份模型配置不能辨别这两条路径。
- **QSA**：压缩比 `r`，预算 `B` 须为 `r` 的倍数。第 `t` 个前缀计 `r×min(floor(t/r),B/r)+(t mod r)` 个选中 token；尾块必须保留。索引打分面对 `floor(t/r)` 个完整压缩块；PLE embedding lookup 不等同于其巨大的词表参数量参与矩阵乘。
- 这些都是**有效模型 FLOPs**：eager/SDPA 即使物理上计算完整方阵，也按有效 causal/sparse 配对计数。Padding、重计算、通信与优化器增加时间但不增加分子。混合精度、FP32 router/index scores 和未计入的逐元素操作也限制“绝对精确”的说法。

### 代码接入

`swift/mfu/estimator.py` 只负责结构解析、分项公式和累积指标，不导入 Torch、Trainer 或设备 API。`Workload.sequence_lengths` 可保留设备上的长度张量，用闭式公式计算稀疏配对，不将 token 复制回 CPU。`swift/mfu/execution.py` 负责从已加载模块提取全局层分布、索引器梯度模式和 MLA 执行维度；不包含 FLOPs 公式。`swift/mfu/session.py` 负责有效长度、padding/packing、媒体和训练梯度路径校验；`swift/mfu/hf.py` 与 `swift/mfu/megatron.py` 分别适配 Transformers 和 Megatron（含 PP 层信息汇总、数据代表选择与 MTP）。两个后端复用同一个 estimator。

Qwen 复合模型的语言部分解析 `text_config`。支持的视觉编码器按实际图像和视频调用采集。纯文本批次的占位视觉调用只计入耗时。其余媒体结构会使整个采样窗口无效，分布式各设备共同省略该窗口。

### 训练执行路径（版本 7）

| 路径 | 接入与计数 |
|---|---|
| Transformers 序列并行 | 在模型切分序列前读取完整批次，仅 SP/ring 组的代表设备贡献分子；分母仍包含全部训练设备 |
| Megatron VPP | 每个逻辑微批次只由 chunk 0 采集一次；层与 LoRA 元数据包含所有 chunk，防止重复计算模型副本 |
| Megatron MTP | 从实际 MTP 层提取 attention/MLP/indexer 类型，额外计拼接投影、每个预测深度的解码层和共享输出头。支持普通 LoRA，区分 detached 输出头。自定义 pipeline layout、DeepSeek-V4 和 Qwen3.8-Flash-Next 的 MTP 需要单独适配 |
| Transformers RLHF | DPO、KTO、ORPO、RM、GRPO、GKD、PPO 使用实际模型 forward：有梯度的策略/价值模型计前反向，no-grad 参考/教师模型计前向；RM/PPO 使用实际分类头宽度 |
| Megatron RLHF | DPO、KTO、RM、GRPO、GKD 在 CP 切分前建立输入统计，关联实际策略/参考 forward；KTO 的额外 KL forward 单独计数。独立 reference adapter 尚需专门计划 |
| Qwen 图像/视频 | Qwen3-VL、Qwen3.5 及兼容 Qwen 视觉编码器按实际 patch、每个 `grid_thw` 时间块的空间配对、patch Conv3d、Linear、merger/deepstack 执行计数；在首个媒体日志窗口汇总边界完成梯度观察后移除逐层 hook，仅保留编码器入口采集 |

RLHF 指标覆盖**训练优化窗口**。生成、reward 和准备阶段的旧策略/参考分数预计算不计入该窗口的时间与分子；窗口内实际执行的参考/教师 forward 则计入。Transformers GRPO/GKD 在复用缓存批次时保持计时，GRPO 的异步评估等待时间排除。PPO 从每轮首个优化微批次计到末个，覆盖其间的优化开销。比较两个后端的 MFU 时，需要对齐预计算阶段的位置。

多轮 GRPO 为对齐跨进程分块而执行的占位批次计入耗时。有效算量只累加实际样本。Megatron 按运行时配置读取因果滑窗及其逐层调度、路由专家数和 DSA 查询选中的 token 数。标准 MTP 层复用 DSA 索引时仍计稀疏注意力，索引器只在执行它的层计数。MFU 要求运行时解码层数与模型配置一致。

全局汇总后的无效窗口会告警并省略。Megatron 若在常规日志周期之外结束训练，末尾剩余窗口单独输出 MFU。

视觉塔支持全参、冻结和普通线性 LoRA；不支持视觉 DoRA/AdaLoRA、embedding/参数 LoRA、原生 TP 分片的视觉编码器、任意音频或远程多模态结构。图像/视频按 `grid_thw` 的时间块计算空间全配对，不按文本 causal 三角计数。视觉检查点重计算不重复增加分子；后端强制输入梯度产生的额外反向按实际路径计数。冻结视觉塔仍实际执行的前向必须计入。优化窗口内关闭适配器的参考前向会排除视觉 A/B 计算；同一策略上切换 `ref_adapter_name` 仍需独立计划，两个后端均明确拒绝，独立参考模型则使用自己的计划。

验证覆盖独立 Torch 前反向矩阵计数、910B3 的上述路径小模型训练，以及 H20 容器中的 DeepSeek-V4 检查；小模型用于验算，不是性能基准。TP2+PP2+VPP2+MTP1 的三步计数与单卡一致，但该环境在最终 checkpoint 保存时触发 MCore 输出权重断言；此保存组合未通过。Megatron RM 的 TP2 在本环境出现梯度 Inf，关闭 MFU 的对照也复现；RM 单卡已通过。自定义 MTP 布局、动态适配器切换及非 Qwen 媒体仍不应视为已覆盖。

### 结构依据与验证边界

2026-11-17 核验了 Swift 的模型注册、ModelScope 的实际配置，以及 Transformers 对应实现：

- [GLM-5.3 BF16 配置](https://modelscope.cn/models/ZhipuAI/GLM-5.3-BF16/files)、[索引器与跨层复用实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py)。旧 Transformers 忽略复用时，按实际加载的 indexer 层数计费；这不代表 MFU adapter 会补齐旧 runtime 缺少的索引复用功能。
- [Qwen3.5-35B-A3B](https://modelscope.cn/models/Qwen/Qwen3.5-35B-A3B)、[Qwen3.8-Flash-Next](https://modelscope.cn/models/Qwen/Qwen3.8-Flash-Next)、[Qwen3.8 实际模型实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)。不能把 3.8-Flash-Next 直接当作 3.5 的别名。
- [DeepSeek-V3.2](https://modelscope.cn/models/deepseek-ai/DeepSeek-V3.2)、[DSA 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v32/modeling_deepseek_v32.py)。Megatron DSA 另核对安装的 0.19.0 `absorbed_mla.py`、`dsa.py` 和实际辅助损失前反向。

自动化测试包含手算、packing/padding 边界、跨层索引复用、CPU 上真实 Transformers 的投影前反向计数与分布式窗口归约。实机验证使用 910B3、小尺寸随机初始化模型和有 padding 的数据，证明执行路径与日志可用；不代表完整发布权重、大规模并行训练或真实性能已验收。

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
- Transformers 混合精度训练按运行时计算精度选择峰值，QLoRA 按解量化计算精度选择峰值。
- GB200/GB300 的数值按单个 GPU 归一化，不按双 GPU Superchip 或整个 NVL72 机架计数。B200/B300 使用当前 Technical Brief v2.1 直接列出的 2.2 PFLOPs/s，保留发布值的舍入精度，不与其他资料的 2250 混为精确同一规格。
- H100 SXM 的 989.4 来自白皮书直接列出的 dense 值；H200 SXM 的 989.5、NVL 的 835.5 来自网页 sparse 值除以 2，原资料有舍入。L40S 使用直接公布的 362.05，不从另一项舍入的 sparse 733 反推。
- 显式 MIG/vGPU/AMD 分区名称不套用整卡数值；ROCm 运行时还核对可见 CU 数是否为完整 GPU。其他隐藏式虚拟化/资源限制无法仅靠设备名称穷尽识别，已知此类部署应显式提供对应资源的峰值。
- A800/H800/H20、RTX 和其他芯片尚未在此表启用：本次未取得足够明确的匹配型号及精度资料，不从相近型号推断。

## Ascend 参考值的限制

910B1/B2/B3/B4 的数值来自华为云公开仓库的 MFU 计算参考，原文明确标为近似值，**不等于对应板卡的已核实硬件规格**。自动匹配后在启动日志输出 `source=vendor_reference`、来源 URL 和数值，并提示其参考性质。

[Atlas 800T A2 技术白皮书 16](https://e.huawei.com/cn/documents/products/computing/b0b253c4d5da4e05ba80a39e3dc65fd2)，PDF 第 45 页/文档第 36 页，按采购配置列出单处理器 313/376 TFLOPs/s 的稳定峰值稠密 FP16 算力；没有在该表提供 BF16 或直接列出 B1/B2/B3/B4 映射。它与华为云参考表的适用口径不同，不能用来证明本机 BF16 峰值就是 313、376 或旧代码的 354。

当前 910B3 BF16 日志采用 294.91 时，MFU 应解读为“按华为云参考峰值归一化的估算”，仍有芯片/板卡配置误差。这个误差不会因更换分子公式而消失。

## 910C、950 DT 与 950 PR

- **910C**：[华为参与的 CloudMatrix384 论文 §3.3.1](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1)给出单 die 约 376、双 die 封装约 752 TFLOPs/s 的稠密 FP16/BF16 算力。自动匹配要求设备名称明确为 910C 且可见 Cube 核数为 24，使用 376；48 核整封装或缺少核数时不猜测。8 个封装以 16 个 die 分别训练时，集群分母为 16×376=6016，而不是 16×752。日志标记 `source=research_profile`。尚未验证 `Ascend910_93xx` 等内部型号映射，继续保留未知设备处理。
- **950 DT/PR**：[华为官方架构白皮书](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)表 3-1、PDF 第 13–14 页，区分 Cube 与 Cube+Vector 总算力。950 DT 的 36/32/28 Cube 档对应 486/432/378 TFLOPs/s；950 PR 的 32/28 Cube 档对应 432/378。该 MFU 分子主要统计矩阵运算，因此选择 Cube 栏，不使用包含 Vector 的总数，也不从 FP8 宣传值折半推断。
- `torch.npu.get_device_properties(...).cube_core_num` 提供可见 Cube 核数；不能用 `multi_processor_count` 替代，后者在本机 910B3 返回的是 40，而 Cube 为 20。新档位缺少 Cube 元信息、核数不在已公开档位中时不输出 MFU。950 支持明确的 DT/PR 家族名及 `_95...` 后缀，仍须满足核数条件；不能只凭 `Ascend950` 选择分母。
- 950 自动值属于架构能力档，日志标记 `source=architecture_profile`。它不等于对应订货板卡/频率的最终核定值。本机 CANN 9.1.1 平台文件还包含 4/8 核裁剪配置、以及不同频率的型号；不按文件名推断或通过倍率补齐这些档位。
- 本次对新型号完成来源与匹配测试；没有 910C/950 实机，未声称完成这些芯片的训练验收。

## 人工覆盖与对比

已有 `DEVICE_TFLOPS` 优先于表，单位为单个设备的 TFLOPs/s，要求正且有限；不需要新增开关。覆盖值的适用精度及设备资源由使用者核实。

```bash
swift sft ... --callbacks perf_log_model
# 已确认单卡峰值后，可沿用现有覆盖方式：
DEVICE_TFLOPS=312 swift sft ... --callbacks perf_log_model
```

比较旧/新公式时，应保持模型、输入、精度、设备数和峰值分母一致。旧版默认用 GEMM 实测吞吐作分母；直接比较各自默认 MFU 会同时混入分子、计时和分母变化。固定同一窗口时间、用旧/新 FLOPs 分别换算，可单独观察分子差异。仅换表或按另一芯片峰值换算，不是该芯片上的性能实测。
