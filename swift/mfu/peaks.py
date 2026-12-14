# Copyright (c) ModelScope Contributors. All rights reserved.
"""Published per-runtime-device, non-sparse FP16/BF16 matrix peaks in TFLOPs/s.

GPU/B-series sources checked on 2026-11-16; 910C/950 profiles on 2026-11-17.
Keep capability profiles and vendor references distinguishable from hardware
specifications. None of these values is a measured GEMM throughput baseline.
"""
import re
from dataclasses import dataclass
from typing import Optional

_HOPPER = 'https://resources.nvidia.com/en-us-hopper-architecture'
_BLACKWELL = 'https://resources.nvidia.com/en-us-blackwell-architecture'
_AMD_MI300 = ('https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/'
              'data-sheets/amd-instinct-mi300x-data-sheet.pdf')
_AMD_MI325 = ('https://ir.amd.com/news-events/press-releases/detail/1220/'
              'amd-delivers-leadership-ai-performance-with-amd-instinct-mi325x-accelerators')
_AMD_MI350 = 'https://rocm.docs.amd.com/en/docs-10.0.0/reference/gpu-arch/mi350.html'
_ASCEND = ('https://github.com/huaweicloud/huaweicloud-skills/blob/master/skills/ai/modelarts/'
           'huawei-cloud-ascend-op-mfu-calculator/references/mfu-calculation-methodology.md')
_ASCEND_950 = ('https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/'
               '%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf')
_CLOUDMATRIX = 'https://arxiv.org/html/2506.12708v1#S3.SS3.SSS1'


@dataclass(frozen=True)
class DevicePeak:
    name: str
    device_type: str
    pattern: str
    tflops: float
    source: str
    note: str
    source_kind: str = 'specification'
    compute_units: Optional[int] = None


DEVICE_PEAKS = (
    DevicePeak('A100', 'cuda', r'\bA100\b', 312, 'https://www.nvidia.com/en-us/data-center/a100/',
               'FP16/BF16 dense Tensor Core; full PCIe or SXM GPU.'),
    DevicePeak('H100 SXM', 'cuda', r'\bH100\b.*(?:\bSXM\w*\b|\bHBM3\b)', 989.4, _HOPPER,
               'Hopper whitepaper v1.04, Table 1: explicit dense FP16/BF16 value.'),
    DevicePeak('H100 PCIe', 'cuda', r'\bH100\b.*\bPCIE\b', 756, _HOPPER,
               'Hopper whitepaper v1.04, Table 1; distinct from H100 NVL.'),
    DevicePeak('H100 NVL', 'cuda', r'\bH100\b.*\bNVL\b', 835.5, 'https://www.nvidia.com/en-us/data-center/h100/',
               'Per GPU, not a pair: published sparse 1671 / 2; rounded specification.'),
    DevicePeak('H200 SXM', 'cuda', r'\bH200\b.*\bSXM\w*\b', 989.5, 'https://www.nvidia.com/en-us/data-center/h200/',
               'Published sparse 1979 / 2; rounded specification.'),
    DevicePeak('H200 NVL', 'cuda', r'\bH200\b.*\bNVL\b', 835.5, 'https://www.nvidia.com/en-us/data-center/h200/',
               'Per GPU: published sparse 1671 / 2; rounded specification.'),
    DevicePeak('B200', 'cuda', r'\bB200\b', 2200, _BLACKWELL,
               'Technical Brief v2.1, Table 3: explicit dense 2.2 PFLOPs/s per GPU, rounded.'),
    DevicePeak('B300', 'cuda', r'\bB300\b', 2200, _BLACKWELL,
               'Technical Brief v2.1, Table 3: explicit dense 2.2 PFLOPs/s per GPU, rounded.'),
    DevicePeak('GB200 GPU', 'cuda', r'\bGB200\b', 2500, _BLACKWELL,
               'Technical Brief v2.1, Table 2: dense 180 PFLOPs/s / 72 GPUs; not per superchip.'),
    DevicePeak('GB300 GPU', 'cuda', r'\bGB300\b', 2500, _BLACKWELL,
               'Technical Brief v2.1, Table 2: dense 180 PFLOPs/s / 72 GPUs; not per superchip.'),
    DevicePeak('L40S', 'cuda', r'\bL40S\b', 362.05, 'https://www.nvidia.com/en-us/data-center/l40s/',
               'Explicit dense FP16/BF16 entry; do not halve the separately rounded sparse value.'),
    DevicePeak(
        'MI300X',
        'cuda',
        r'\bMI300X\b',
        1307.4,
        _AMD_MI300,
        'Full OAM GPU, 304 CUs; excludes partitioned devices.',
        compute_units=304),
    DevicePeak(
        'MI325X',
        'cuda',
        r'\bMI325X\b',
        1307.4,
        _AMD_MI325,
        'Full OAM GPU, 304 CUs; excludes partitioned devices.',
        compute_units=304),
    DevicePeak(
        'MI350X',
        'cuda',
        r'\bMI350X\b',
        2300,
        _AMD_MI350,
        'Full OAM GPU, 256 CUs; published rounded dense 2.3 PFLOPs/s.',
        compute_units=256),
    DevicePeak(
        'MI355X',
        'cuda',
        r'\bMI355X\b',
        2500,
        _AMD_MI350,
        'Full OAM GPU, 256 CUs; published rounded dense 2.5 PFLOPs/s.',
        compute_units=256),
    DevicePeak('Ascend 910B1', 'npu', r'\b(?:ASCEND[\s-]*)?910B1\b', 378.88, _ASCEND,
               'Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification.',
               'vendor_reference'),
    DevicePeak('Ascend 910B2', 'npu', r'\b(?:ASCEND[\s-]*)?910B2\b', 353.89, _ASCEND,
               'Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification.',
               'vendor_reference'),
    DevicePeak(
        'Ascend 910B3', 'npu', r'\b(?:ASCEND[\s-]*)?910B3\b', 294.91, _ASCEND,
        'Approximate Huawei Cloud FP16/BF16 reference; Atlas FP16 313/376 specifications have a different scope.',
        'vendor_reference'),
    DevicePeak('Ascend 910B4', 'npu', r'\b(?:ASCEND[\s-]*)?910B4\b', 270, _ASCEND,
               'Approximate Huawei Cloud FP16/BF16 reference; not a board-specific hardware specification.',
               'vendor_reference'),
    DevicePeak('Ascend 910C (24-Cube die)', 'npu', r'\b(?:ASCEND[\s-]*)?910C\b', 376, _CLOUDMATRIX,
               'CloudMatrix384 section 3.3.1: ~376 per die, ~752 per two-die package; requires 24 visible Cube cores.',
               'research_profile', 24),
    DevicePeak(
        'Ascend 950DT (36 Cube)', 'npu', r'\b(?:ASCEND[\s-]*)?950[\s-]*DT(?:_95[A-Z0-9]+)?\b', 486, _ASCEND_950,
        'Architecture whitepaper Table 3-1, PDF pp.13-14: 36-Cube profile; Cube only, not a verified board/clock SKU.',
        'architecture_profile', 36),
    DevicePeak(
        'Ascend 950DT (32 Cube)', 'npu', r'\b(?:ASCEND[\s-]*)?950[\s-]*DT(?:_95[A-Z0-9]+)?\b', 432, _ASCEND_950,
        'Architecture whitepaper Table 3-1, PDF pp.13-14: 32-Cube profile; Cube only, not a verified board/clock SKU.',
        'architecture_profile', 32),
    DevicePeak(
        'Ascend 950DT (28 Cube)', 'npu', r'\b(?:ASCEND[\s-]*)?950[\s-]*DT(?:_95[A-Z0-9]+)?\b', 378, _ASCEND_950,
        'Architecture whitepaper Table 3-1, PDF pp.13-14: 28-Cube profile; Cube only, not a verified board/clock SKU.',
        'architecture_profile', 28),
    DevicePeak(
        'Ascend 950PR (32 Cube)', 'npu', r'\b(?:ASCEND[\s-]*)?950[\s-]*PR(?:_95[A-Z0-9]+)?\b', 432, _ASCEND_950,
        'Architecture whitepaper Table 3-1, PDF pp.13-14: 32-Cube profile; Cube only, not a verified board/clock SKU.',
        'architecture_profile', 32),
    DevicePeak(
        'Ascend 950PR (28 Cube)', 'npu', r'\b(?:ASCEND[\s-]*)?950[\s-]*PR(?:_95[A-Z0-9]+)?\b', 378, _ASCEND_950,
        'Architecture whitepaper Table 3-1, PDF pp.13-14: 28-Cube profile; Cube only, not a verified board/clock SKU.',
        'architecture_profile', 28),
)


def lookup_device_peak(device_type, device_name, precision, compute_units=None):
    """Return a uniquely identified device profile, or None rather than guess.

    NPU profiles with a core count require runtime Cube metadata. In particular,
    910C package throughput must not be multiplied by a count of individual dies.
    """
    if precision not in ('float16', 'bfloat16'):
        return None
    name = device_name.upper()
    if re.search(r'\b(?:MIG|CPX|DPX|QPX|NVL72|VGPU)\b|\b\d+G\.\d+GB\b', name):
        return None
    matches = [
        p for p in DEVICE_PEAKS if p.device_type == device_type and re.search(p.pattern, name) and (
            p.compute_units is None or p.compute_units == compute_units or
            (device_type != 'npu' and compute_units is None))
    ]
    if len(matches) != 1:
        return None
    return matches[0]
