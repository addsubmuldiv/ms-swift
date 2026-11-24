# Model-aware MFU: model FLOPs and device peaks

## Model structures and FLOPs (formula version 1)

Enable with `--callbacks perf_log_model`; no additional flag is required. Structures are read from actual configuration `model_type` and per-layer schedules rather than marketing names or total parameter counts. Mutually exclusive with legacy `perf_log`, and does not modify `total_flos`.

### Supported scope and boundaries

| Family | Added arithmetic | Boundary |
|---|---|---|
| Llama, Qwen2/3, Mistral, Gemma 1/2/3, Phi/Phi3, GPT2/GPT-NeoX, OLMo2, GLM-4 | Actual Q/K/V/O dimensions, GQA/MHA, sliding windows, two-matrix or gated three-matrix MLPs | Gemma3 supports `gemma3_text` only; the training backend must implement the model |
| Qwen2/3-MoE, Mixtral, GLM-4-MoE, GPT-OSS, MiniMax-M2, OLMoE | Active top-k, routers, shared experts and dense/MoE layer schedules | Stored inactive experts are excluded; capacity/drop/padding modes that change expert work are rejected |

This initial version targets **Transformers full-parameter text `causal_lm` SFT** (including `padding_free` and Transformers sequence parallelism):

- **Transformers sequence parallelism**: Capture complete inputs before model sequence partitioning; only an SP/ring representative contributes work, while all training devices remain in the denominator.
- **Fail-closed boundaries**: The following paths raise an explicit error rather than silently reporting misleading MFU values:
  - Non-`Seq2SeqTrainer` trainers (e.g., RLHF) or non-`causal_lm` tasks;
  - LoRA / non-full tuners or frozen language-model parameters;
  - Quantized models, FP8/FP4 low-precision training, or `use_liger_kernel` / `unsloth` fused kernels;
  - Multimodal inputs/structures, `n_gpu > 1` (DataParallel), multi-device `hf_device_map`, or custom `compute_sft_loss`;
  - Specialized architectures not yet registered (e.g., MLA, DSA, GDN) will be added in follow-up updates.

### Counting conventions

Let `T` be valid tokens and `A=Σ S_i(S_i+1)/2` useful causal pairs. Full-training linear projections use `6TW`, selected LM-head positions (`logits_to_keep`) have their own token count, and MoE uses active top-k assignments, routers, and shared experts (including the Qwen2-MoE shared-expert gate). Embedding lookups are not dense GEMMs over the stored vocabulary.

- **Sliding-window attention**: Supports mixed full/sliding layers via `layer_types` or `max_window_layers`, counting window-specific useful causal pairs.
- **Useful-model FLOPs**: Even when eager/SDPA physically computes a full square, only useful causal pairs are counted. Padding, gradient-checkpointing recomputation, communication and optimizer overhead remain in elapsed time without inflating the numerator. Norms, softmax and pointwise operations are excluded.
- **Windows and metrics**: Training windows cover data fetching, forward/backward, communication and parameter updates; pause for logging, evaluation and synchronous saving, synchronizing devices at window boundaries. Global reduction reports `perf/model_flops`, `perf/model_tflops_per_device`, `perf/padding_ratio`, `perf/train_seconds`, `perf/mfu`, and cumulative `perf/mfu_avg`. Any incomplete rank omits the window across all ranks with a warning.

### Package layout

- `swift/mfu/estimator.py`: Pure-Python structure parsing, analytical formulas and window accumulation (`WindowAccumulator`) without Torch, trainer or device dependencies.
- `swift/mfu/peaks.py`: Pure-Python device peak table and model matcher.
- `swift/mfu/session.py`: Batch workload capture (`capture_workload`), distributed reduction (`TorchMfuRuntime`), training window state machine (`MfuSession`) and validation checks.
- `swift/mfu/hf.py`: Transformers `Seq2SeqTrainer` integration (compute precision detection, sequence-parallel representative selection, and boundary checks).

## Device peaks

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
- Transformers mixed-precision training selects the peak using the runtime compute precision.
- GB200/GB300 values are per GPU, not per two-GPU Superchip or NVL72 rack. B200/B300 use the explicit, rounded 2.2 PFLOPs/s in Technical Brief v2.1; do not silently substitute 2250 from another publication.
- H100 SXM uses the explicit dense 989.4 value. H200 SXM 989.5 and NVL 835.5 are derived by halving rounded published sparse figures. L40S uses the explicit dense 362.05 rather than halving the separately rounded sparse 733.
- Explicit MIG/vGPU/AMD partition names do not use full-device peaks. ROCm also checks visible CU count against the full GPU. Names cannot identify every hidden virtualization/resource limit; such deployments should supply a verified peak for the allocated resources.
- A800/H800/H20, RTX and other devices remain unregistered: sufficiently specific precision/variant evidence was not obtained.

## Ascend reference limitation

910B1/B2/B3/B4 values come from Huawei Cloud's public MFU reference, which labels them approximate. They are **not verified board-specific hardware specifications**. Startup logs use `source=vendor_reference` and include the reference URL, value and qualification.

The [Atlas 800T A2 Technical White Paper v16](https://e.huawei.com/cn/documents/products/computing/b0b253c4d5da4e05ba80a39e3dc65fd2), PDF page 45/document page 36, lists stable dense FP16 peaks of 313/376 TFLOPs/s per processor according to purchased configuration. That table does not specify BF16 or map B1/B2/B3/B4 directly. It cannot verify a host's BF16 peak as 313, 376 or the old code's 354.

## 910C, 950 DT and 950 PR

- **910C:** The [Huawei-coauthored CloudMatrix384 paper, section 3.3.1](https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1), specifies approximately 376 dense FP16/BF16 TFLOPs/s per die and 752 per two-die package. An explicit 910C name with 24 visible Cube cores selects 376. Missing metadata or a 48-core package is not guessed. Eight packages exposed as 16 training dies yield 16×376=6016, not 16×752. Logs use `source=research_profile`. Internal `Ascend910_93xx` aliases remain unverified and unregistered.
- **950 DT/PR:** The [official architecture whitepaper](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf), Table 3-1, PDF pages 13–14, distinguishes Cube from Cube+Vector throughput. DT profiles with 36/32/28 Cube cores provide 486/432/378 TFLOPs/s; PR profiles with 32/28 Cube cores provide 432/378. The matrix-oriented numerator uses Cube peaks, not combined totals or inferred halves of FP8 marketing numbers.
- Read visible Cube cores from `torch.npu.get_device_properties(...).cube_core_num`, not `multi_processor_count`. Profiles require Cube metadata and a published count. Explicit DT/PR names and `_95...` suffixes are supported subject to this check; generic `Ascend950` is insufficient.
- Logs mark 950 entries `source=architecture_profile`. These are capability profiles rather than verified ordering-SKU/clock-specific peaks.

## Override and comparisons

The existing `DEVICE_TFLOPS` takes precedence. Its unit is TFLOPs/s per device and its value must be finite and positive. No new flag is required. The user must verify the precision/resource scope of an override.

```bash
swift sft ... --callbacks perf_log_model
# After verifying the per-device peak:
DEVICE_TFLOPS=312 swift sft ... --callbacks perf_log_model
```

Keep model, input, precision, device count and peak denominator identical when comparing formulas. Legacy defaults use a measured GEMM baseline, so comparing both defaults mixes numerator, timing and denominator changes. Recalculate both numerators with one window duration to isolate their difference. Applying a different chip's denominator is not a performance measurement on that chip.
