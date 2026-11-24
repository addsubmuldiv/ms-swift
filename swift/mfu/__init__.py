# Copyright (c) ModelScope Contributors. All rights reserved.
"""Model-aware MFU estimation package.

Keep this package root lightweight so pure-math modules (`estimator`, `peaks`)
can be imported without pulling in Torch, NPU patches, or Megatron-Core.
"""
