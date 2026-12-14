# Model-aware MFU: model FLOPs and device peaks

## Model structures and FLOPs (formula version 7)

Keep using `--callbacks perf_log_model`; no additional flag is required. Structures are read from actual configuration types and per-layer schedules, rather than marketing names or total parameter counts.

### LoRA gradient plans

Text SFT supports ordinary linear/parameter LoRA, DoRA, embedding LoRA, AdaLoRA and bitsandbytes 4-bit QLoRA. Keep the existing tuner/quantization arguments and `--callbacks perf_log_model`; no new flag is introduced. Formula version 7 adds compression, indexer and gate-only gradient plans and actual execution-stage accounting. The training backend must implement the adapter: current mcore-bridge parallel LoRA layers explicitly reject DoRA, independently of MFU accounting.

| Execution | Accounting |
|---|---|
| Frozen base matrix with input gradients | Forward + dX, or `4TW`; frozen weights still propagate gradients |
| Frozen base matrix without input gradients | Forward only, or `2TW` |
| Trainable base copy, such as `modules_to_save=lm_head` | Add dW, giving `4TW` or `6TW` depending on input gradients |
| Activation-space LoRA A/B | Count actual factor shapes and gradient paths separately; A without input gradients uses `4TW_A`, while B usually uses `6TW_B` |
| PEFT weight-space `target_parameters` | Actually composes `BA` before applying the full weight; count the effective-weight gradient and per-microbatch weight composition, rather than applying token-scaled A/B arithmetic |
| DoRA | Add the detached direction computation per microbatch, supporting direct `BA` and PEFT's `B(A(eye))`; nonzero dropout may require an additional base projection |
| Embedding LoRA | A is a lookup, excluded from dense GEMMs; count B using valid tokens, actual rank and gradient paths. Embedding DoRA adds direction materialization |
| AdaLoRA | Use actual A/B tensor dimensions. Zero masking E still executes dense GEMMs. Count Gram matrix forwards when orthogonal regularization runs and count gradients when the regularized loss participates in backward |
| bitsandbytes 4-bit QLoRA | Use dequantized logical matrix dimensions and FP16/BF16 compute-dtype peaks, rather than packed storage elements or INT4 TOPS; dequantization overhead is excluded from the numerator |

Shapes, active adapters, frozen states and ranks come from loaded modules, including per-layer rank differences and selected LM-head positions. MoE retains homogeneous-expert top-k accounting and requires matching adapter layouts across routed experts; heterogeneous per-expert ranks or selective expert adaptation need per-step assignment statistics.

`swift/mfu/lora.py` and `swift/mfu/adapters.py` observe gradient flags and direction-matrix call dimensions during the first complete training microbatch, retaining no activation values. Gradient-enabled checkpoint recomputation takes priority over no-grad forwards. After successful backward, it removes the probes, reduces a logical plan and computes the first window, including first-step MFU. No per-layer accounting hooks remain afterward; the first decoder layer retains an input-gradient validation hook. Adapter sets, frozen states and input-gradient paths must stay fixed. Later path changes invalidate the window, while mixed initial microbatch/replica paths are rejected rather than averaged into an incorrect plan. Megatron normalizes TP/EP shards and DP/CP replicas and combines PP stages; local trainable parameter counts cannot be summed directly.

Validation includes actual CPU matrix-operation counts, NPU Transformers SFT/FSDP2 and MCore 0.19 ordinary LoRA training. DoRA, embedding LoRA and AdaLoRA add independent FLOPs references. Quantization support is limited to bitsandbytes 4-bit with FP16/BF16 compute; AWQ/GPTQ, LLM.int8 and FP8 are excluded. Routed-expert DoRA direction materialization depends on per-microbatch expert hits and remains unsupported; DoRA on non-expert projections in MoE models is unaffected. DeepSeek-V4 compressor forwards use all valid tokens while useful backward uses complete blocks, with separate base/A/B gradients, sliding/CSA/HCA attention and mHC mixing. DSA auxiliary indexers separately account for detached inputs, frozen weights and actual A/B gradients. These compressor/indexer combinations currently require ordinary activation A/B LoRA; DoRA, AdaLoRA and parameter-composition variants remain rejected. Gate-only GDN recurrence uses 9KVD, compared with 15KVD for full backward and 5KVD for forward only; this follows the same analytical delta-rule convention rather than literal chunk-kernel instructions. MLA LoRA uses the backend's normal input-gradient training path, such as Swift gradient checkpointing. Mixed-precision LoRA is normalized against the training-dtype peak (dequantized compute dtype for QLoRA), rather than per-dtype hardware instruction counts.

| Family | Added arithmetic | Boundary |
|---|---|---|
| Llama, Qwen2/3, Mistral, Gemma 1/2/3, Phi/Phi3, GPT2/GPT-NeoX, OLMo2 | Actual Q/K/V/O dimensions, GQA/MHA, sliding windows, two-matrix or gated three-matrix MLPs | Gemma3 text configuration only; the training backend must implement the model |
| Qwen2/3-MoE, Mixtral, GPT-OSS, MiniMax-M2, OLMoE | Active top-k, routers, shared experts and dense/MoE layer schedules | Stored inactive experts are excluded; capacity/drop/padding modes that change expert work are rejected |
| GLM-4; GLM-4.5/4.6/4.7 | `glm4` GQA; `glm4_moe` dense prefix, routed/shared experts and routers | Full text SFT; legacy ChatGLM remote code is not implicitly mapped |
| GLM-4.7-Flash | `glm4_moe_lite` MLA and dense/sparse MLP schedule | Not an alias for GLM-4.7 GQA |
| GLM-5/5.1/5.2/5.3 | `glm_moe_dsa` MLA, sparse attention, actual indexer reuse and Megatron latent attention | Transformers LM loss; Megatron also counts indexer auxiliary training and teacher QK |
| DeepSeek-V2/V3/V3.1 | Existing MLA and routed/shared expert arithmetic | Actual configuration type determines support |
| DeepSeek-V3.2 | `deepseek_v32` DSA and indexers | Quantized FP8 releases remain rejected; requires a nonquantized training model and matching implementation |
| Qwen3-Next; Qwen3.5 dense/MoE | Gated Q projection, per-layer GDN projections, depthwise convolution, recurrence and shared-expert gate | Includes composite `qwen3_5[_moe]` text execution and the vision adapter below |
| Qwen3.8-Flash-Next | Actual `qwen4_exp[_text]`: GDN, compressed-block QSA, configurable gated residual branches, N-gram PLE projections/convolution | Full tiny Transformers text training on 910B3; Megatron validation also requires its GDN/QSA runtime |
| DeepSeek-V4 | Shared KV, grouped output projection, CSA/HCA compression/indexing, sliding windows, mHC and routed/shared MLPs | Tiny HF CPU/H20 GEMM checks and three-step H20 BF16 LoRA training; this run is capped at MCore 0.19, which has no usable V4 training implementation, so Megatron V4 is not validated |

Arithmetic coverage does not guarantee backend model support. Both backends provide actual execution metadata through `FlopsExecution`, without concrete Python class-name matching. Megatron gathers global layer numbers across the PP group and counts each layer once. Validation follows the installed MegatronAdaptor compatibility range and is fixed to MCore 0.19.0; it does not upgrade to 0.20 for new models. Standard-layout Megatron VPP/MTP are supported. MTP metadata in an HF configuration alone does not imply that standard causal-LM forward executes these heads.

### Counting conventions

Let `T` be valid tokens and `A=Σ S_i(S_i+1)/2` useful causal pairs. Linear projections use `6TW`, selected LM-head positions have their own token count, and MoE uses active top-k assignments. Embedding lookups are not dense GEMMs over the stored vocabulary.

- GDN recurrence follows [verl](https://github.com/verl-project/verl/blob/main/verl/utils/flops_counter.py): `15×key_dim×value_dim×value_heads×T` per GDN layer. Depthwise convolution adds `6×kernel×channels×T`. This analytical convention excludes chunk transforms, state decay and pointwise operations; it is not an exact instruction count.
- DSA attention counts `Σ_i Σ_t min(t,index_topk)` pairs. Index scoring still scans the causal prefix. For LM loss only, integer top-k disconnects indexer gradients and projections use `2TW`. With Megatron indexer auxiliary loss, the actual implementation detaches its inputs, so projections execute forward and dW, using `4TW`. Score backward and gradient-free teacher QK are separate terms, with dense/sparse auxiliary modes. Reused indexers are not charged twice.
- MLA dimensions depend on execution. Expanded HF QK/AV costs `6×heads×(qk_nope+qk_rope+v_dim)` per pair; MCore 0.19 absorbed MLA uses latent KV and costs `6×heads×(2×kv_rank+qk_rope)`. Teacher QK dimensions change accordingly. The model configuration alone cannot distinguish these paths.
- QSA uses compression ratio `r` and token budget `B` divisible by `r`. A prefix of length `t` selects `r×min(floor(t/r),B/r)+(t mod r)` tokens, retaining the incomplete tail. Index scoring sees `floor(t/r)` complete blocks. N-gram vocabulary size does not imply a dense GEMM over all embedding parameters.
- These are useful-model FLOPs, including when eager/SDPA physically computes a full square. Padding, recomputation, communication and optimizer overhead remain in elapsed time. Mixed precision, FP32 routers/index scores and excluded pointwise work limit claims of absolute accuracy.

### Integration and evidence

The pure `swift/mfu/estimator.py` module parses structures and computes arithmetic without Torch, trainer or device dependencies. `Workload.sequence_lengths` retains device-side lengths and supports closed-form sparse-pair statistics without CPU token transfers. `swift/mfu/execution.py` reads loaded modules to identify global layer schedules, indexer gradient modes and MLA execution dimensions; it contains no FLOPs formulas. `swift/mfu/session.py` owns input, padding/packing, media and gradient-path validation, while `swift/mfu/hf.py` and `swift/mfu/megatron.py` adapt Transformers and Megatron (including PP layer metadata, data representatives, and MTP). Both backends share one estimator.

The language component of composite Qwen models uses `text_config`. Supported vision encoders are measured for actual images and videos. Placeholder vision calls on text-only batches contribute elapsed time only. Other unsupported media structures invalidate the entire distributed sampling window.

### Training execution paths (version 7)

| Path | Integration and accounting |
|---|---|
| Transformers sequence parallelism | Capture complete inputs before model sequence partitioning; only an SP/ring representative contributes work, while all training devices remain in the denominator |
| Megatron VPP | Capture each logical microbatch only on chunk 0; layer and LoRA metadata include every chunk |
| Megatron MTP | Read actual attention/MLP/indexer types and count concatenation projections, every prediction depth and the shared output head. Includes ordinary LoRA and detached heads. Custom pipeline layouts and MTP for DeepSeek-V4 or Qwen3.8-Flash-Next require dedicated support |
| Transformers RLHF | DPO, KTO, ORPO, RM, GRPO, GKD and PPO count actual model calls: policy/value forward and backward, no-grad reference/teacher forward, and actual RM/PPO classifier width |
| Megatron RLHF | DPO, KTO, RM, GRPO and GKD associate pre-CP statistics with actual policy/reference calls, including additional KTO KL forwards; distinct reference adapters still require a dedicated plan |
| Qwen images/video | Qwen3-VL, Qwen3.5 and compatible Qwen vision encoders count actual patches, spatial pairs per `grid_thw` temporal block, patch Conv3d, Linear, mergers and deepstack; per-layer gradient probes are removed at the logging summary boundary after the first media window, retaining encoder-entry workload hooks |

RLHF metrics cover the **optimization window**. Generation, rewards and preparation-stage old-policy/reference precomputation are excluded from both work and time. Reference/teacher forwards actually executed inside optimization are included. Transformers GRPO/GKD keep the timer running when reusing cached batches, and GRPO excludes the wait for asynchronous evaluation. PPO measures the interval from the first to the last optimization microbatch after each rollout, including the optimization overhead in between. Compare stage boundaries before comparing metrics across backends.

Multi-turn GRPO includes the elapsed time of placeholder chunks used to align execution across ranks. Useful FLOPs include only real samples. Megatron reads the runtime causal window and layer schedule as well as the top-k for expert routing and DSA token selection. A standard MTP layer that reuses DSA indices still counts sparse attention, with indexer work counted only where the indexer runs. MFU requires the runtime decoder depth to match the model configuration.

Invalid windows emit a warning and are omitted after global reduction. If Megatron finishes between regular training logs, it reports the remaining MFU window separately.

Vision supports full training, frozen encoders and ordinary linear LoRA. Vision DoRA/AdaLoRA, embedding/parameter LoRA, native TP-sharded vision encoders, arbitrary audio and remote multimodal implementations remain unsupported. Vision attention counts full spatial pairs per `grid_thw` temporal block rather than a text causal triangle. Checkpoint recomputation does not duplicate useful work; additional backward caused by backend-forced input gradients follows the observed gradient path, and frozen vision forwards are included when executed. Reference forwards with adapters disabled exclude vision A/B work. Switching `ref_adapter_name` on the policy requires a separate plan and is rejected by both backends; a separate reference model uses its own plan.

Validation includes independent Torch forward/backward matrix counts, tiny 910B3 training runs and DeepSeek-V4 checks in an H20 container. These are arithmetic/execution checks, not performance benchmarks. TP2+PP2+VPP2+MTP1 produces the same three-step work as the single-device control, but its final checkpoint save hits a MCore output-weight assertion; that save combination has not passed. Megatron RM TP2 hits gradient Inf in this environment even with MFU disabled; single-device RM passed. Custom MTP layouts, dynamic adapter changes and non-Qwen media should not be treated as covered.

Sources checked on 2026-11-17 include Swift registrations, actual ModelScope configurations and Transformers implementations: [GLM-5.3 BF16](https://modelscope.cn/models/ZhipuAI/GLM-5.3-BF16/files), [GLM DSA](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py), [Qwen3.5](https://modelscope.cn/models/Qwen/Qwen3.5-35B-A3B), [Qwen3.8](https://modelscope.cn/models/Qwen/Qwen3.8-Flash-Next), [Qwen4Exp implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py), and [DeepSeek-V3.2](https://modelscope.cn/models/deepseek-ai/DeepSeek-V3.2). For old Transformers versions without index sharing, the estimator counts the loaded indexers; it does not implement missing runtime sharing. Megatron DSA was also checked against installed 0.19.0 `absorbed_mla.py`, `dsa.py` and actual auxiliary-loss forward/backward.

Tests cover hand calculations, packing/padding, indexer sharing, CPU operation counts of real Transformers forward/backward, and distributed window reduction. Device checks use tiny random-initialized models with padding on Ascend 910B3. They establish execution and logging, not released-weight or large-scale parallel training validation.

`--callbacks perf_log_model` selects per-runtime-device (one die for 910C), non-sparse FP16/BF16 matrix peaks in TFLOPs/s from the table below. 910C/950 sources checked on 2026-11-17; other entries retain the 2026-11-16 audit.

Records contain a value, model match, source and note. The pure table/matcher lives in `swift/mfu/peaks.py`; device queries live in `swift/mfu/session.py`. Legacy `perf_log` behavior is unchanged.

| Device | Per-device FP16/BF16 peak | Source kind | Source and conversion |
|---|---:|---|---|
| A100 | 312 | specification | [Source](https://www.nvidia.com/en-us/data-center/a100/): FP16/BF16 dense Tensor Core; full PCIe or SXM GPU. |
| H100 SXM | 989.4 | specification | [Source](https://resources.nvidia.com/en-us-hopper-architecture): Hopper whitepaper v1.04, Table 1: explicit dense FP16/BF16 value. |
| H100 PCIe | 756 | specification | [Source](https://resources.nvidia.com/en-us-hopper-architecture): Hopper whitepaper v1.04, Table 1; distinct from H100 NVL. |
| H100 NVL | 835.5 | specification | [Source](https://www.nvidia.com/en-us/data-center/h100/): Per GPU, not a pair: published sparse 1671 / 2; rounded specification. |
| H200 SXM | 989.5 | specification | [Source](https://www.nvidia.com/en-us/data-center/h200/): Published sparse 1979 / 2; rounded specification. |
| H200 NVL | 835.5 | specification | [Source](https://www.nvidia.com/en-us/data-center/h200/): Per GPU: published sparse 1671 / 2; rounded specification. |
| B200 | 2200 | specification | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 3: explicit dense 2.2 PFLOPs/s per GPU, rounded. |
| B300 | 2200 | specification | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 3: explicit dense 2.2 PFLOPs/s per GPU, rounded. |
| GB200 GPU | 2500 | specification | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 2: dense 180 PFLOPs/s / 72 GPUs; not per superchip. |
| GB300 GPU | 2500 | specification | [Source](https://resources.nvidia.com/en-us-blackwell-architecture): Technical Brief v2.1, Table 2: dense 180 PFLOPs/s / 72 GPUs; not per superchip. |
| L40S | 362.05 | specification | [Source](https://www.nvidia.com/en-us/data-center/l40s/): Explicit dense FP16/BF16 entry; do not halve the separately rounded sparse value. |
| MI300X | 1307.4 | specification | [Source](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf): Full OAM GPU, 304 CUs; excludes partitioned devices. |
| MI325X | 1307.4 | specification | [Source](https://ir.amd.com/news-events/press-releases/detail/1220/amd-delivers-leadership-ai-performance-with-amd-instinct-mi325x-accelerators): Full OAM GPU, 304 CUs; excludes partitioned devices. |
| MI350X | 2300 | specification | [Source](https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-arch/mi350.html): Full OAM GPU, 256 CUs; published rounded dense 2.3 PFLOPs/s. |
| MI355X | 2500 | specification | [Source](https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-arch/mi350.html): Full OAM GPU, 256 CUs; published rounded dense 2.5 PFLOPs/s. |
| Ascend 910B1 | 378.88 | vendor_reference | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification. |
| Ascend 910B2 | 353.89 | vendor_reference | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification. |
| Ascend 910B3 | 294.91 | vendor_reference | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; Atlas FP16 313/376 specifications have a different scope. |
| Ascend 910B4 | 270 | vendor_reference | [Source](https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md): Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification. |
| Ascend 910C (24-Cube die) | 376 | research_profile | [Source](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1): CloudMatrix384 section 3.3.1: ~376 per die, ~752 per two-die package; requires 24 visible Cube cores. |
| Ascend 950DT (36 Cube) | 486 | architecture_profile | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 36-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950DT (32 Cube) | 432 | architecture_profile | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 32-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950DT (28 Cube) | 378 | architecture_profile | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 28-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950PR (32 Cube) | 432 | architecture_profile | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 32-Cube profile; Cube only, not a verified board/clock SKU. |
| Ascend 950PR (28 Cube) | 378 | architecture_profile | [Source](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf): Architecture whitepaper Table 3-1, PDF pp.13-14: 28-Cube profile; Cube only, not a verified board/clock SKU. |

## Selection and limits

- Matches only FP16/BF16; FP8, INT8 TOPS and structured-sparse marketing peaks are not used. MoE routing does not imply hardware 2:4 sparsity.
- H100/H200 require an identifiable SXM/PCIe/NVL variant. H100 `80GB HBM3` identifies SXM. Both H200 SXM and NVL have 141 GB HBM3e, so peak lookup requires an explicit form factor. Ambiguous, conflicting or unknown names omit MFU while retaining throughput.
- Transformers mixed-precision training selects the peak using the runtime compute precision. QLoRA uses its dequantized compute precision.
- GB200/GB300 values are per GPU, not per two-GPU Superchip or NVL72 rack. B200/B300 use the explicit, rounded 2.2 PFLOPs/s in Technical Brief v2.1; do not silently substitute 2250 from another publication.
- H100 SXM uses the explicit dense 989.4 value. H200 SXM 989.5 and NVL 835.5 are derived by halving rounded published sparse figures. L40S uses the explicit dense 362.05 rather than halving the separately rounded sparse 733.
- Explicit MIG/vGPU/AMD partition names do not use full-device peaks. ROCm also checks visible CU count against the full GPU. Names cannot identify every hidden virtualization/resource limit; such deployments should supply a verified peak for the allocated resources.
- A800/H800/H20, RTX and other devices remain unregistered: sufficiently specific precision/variant evidence was not obtained in this update.

## Ascend reference limitation

910B1/B2/B3/B4 values come from Huawei Cloud's public MFU reference, which labels them approximate. They are **not verified board-specific hardware specifications**. Startup logs use `source=vendor_reference` and include the reference URL, value and qualification.

The [Atlas 800T A2 Technical White Paper v16](https://e.huawei.com/cn/documents/products/computing/b0b253c4d5da4e05ba80a39e3dc65fd2), PDF page 45/document page 36, lists stable dense FP16 peaks of 313/376 TFLOPs/s per processor according to purchased configuration. That table does not specify BF16 or map B1/B2/B3/B4 directly. It cannot verify this host's BF16 peak as 313, 376 or the old code's 354.

For a 910B3 BF16 run using 294.91, MFU means an estimate normalized against Huawei Cloud's reference peak. Board/configuration uncertainty remains regardless of numerator accuracy.

## 910C, 950 DT and 950 PR

- **910C:** The [Huawei-coauthored CloudMatrix384 paper, section 3.3.1](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1), specifies approximately 376 dense FP16/BF16 TFLOPs/s per die and 752 per two-die package. An explicit 910C name with 24 visible Cube cores selects 376. Missing metadata or a 48-core package is not guessed. Eight packages exposed as 16 training dies yield 16×376=6016, not 16×752. Logs use `source=research_profile`. Internal `Ascend910_93xx` aliases remain unverified and unregistered.
- **950 DT/PR:** The [official architecture whitepaper](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf), Table 3-1, PDF pages 13–14, distinguishes Cube from Cube+Vector throughput. DT profiles with 36/32/28 Cube cores provide 486/432/378 TFLOPs/s; PR profiles with 32/28 Cube cores provide 432/378. The matrix-oriented numerator uses Cube peaks, not combined totals or inferred halves of FP8 marketing numbers.
- Read visible Cube cores from `torch.npu.get_device_properties(...).cube_core_num`, not `multi_processor_count`. On this 910B3, the latter is 40 while Cube count is 20. Profiles require Cube metadata and a published count. Explicit DT/PR names and `_95...` suffixes are supported subject to this check; generic `Ascend950` is insufficient.
- Logs mark 950 entries `source=architecture_profile`. These are capability profiles rather than verified ordering-SKU/clock-specific peaks. Local CANN 9.1.1 platform files also contain 4/8-core reductions and differing clocks; these are not inferred or extrapolated into the table.
- New devices have source/matcher verification only. No 910C/950 hardware training was performed.

## Override and comparisons

The existing `DEVICE_TFLOPS` takes precedence. Its unit is TFLOPs/s per device and its value must be finite and positive. No new flag is required. The user must verify the precision/resource scope of an override.

```bash
swift sft ... --callbacks perf_log_model
# After verifying the per-device peak:
DEVICE_TFLOPS=312 swift sft ... --callbacks perf_log_model
```

Keep model, input, precision, device count and peak denominator identical when comparing formulas. Legacy defaults use a measured GEMM baseline, so comparing both defaults mixes numerator, timing and denominator changes. Recalculate both numerators with one window duration to isolate their difference. Applying a different chip's denominator is not a performance measurement on that chip.
