#!/usr/bin/env python3
"""Compute historical model-aware weighted MFU from SWIFT JSONL (no extra deps)."""
import argparse
import json
import math
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('log', type=Path)
p.add_argument('--devices', type=int, required=True)
p.add_argument('--start', type=int, required=True)
p.add_argument('--end', type=int, required=True)
p.add_argument('--device-tflops', type=float, default=432)
a = p.parse_args()
if not (a.devices > 0 and 1 <= a.start <= a.end and a.device_tflops > 0):
    p.error('Invalid device count, step window or peak')
rows = {}
for line in a.log.read_text().splitlines():
    r = json.loads(line)
    if 'perf/model_flops' not in r or 'perf/train_seconds' not in r:
        continue
    step = int(str(r['global_step/max_steps']).split('/')[0])
    if step in rows:
        raise SystemExit(f'Duplicate step {step}: select one run log')
    rows[step] = r
window = []
for step in range(a.start, a.end + 1):
    if step not in rows:
        raise SystemExit(f'Missing step {step}')
    r = rows[step]
    for name in ('loss', 'grad_norm', 'perf/model_flops', 'perf/train_seconds'):
        if name not in r or not math.isfinite(float(r[name])):
            raise SystemExit(f'Non-finite or missing {name} at step {step}')
    if r['perf/train_seconds'] <= 0:
        raise SystemExit(f'Invalid time at step {step}')
    window.append(r)
flops = sum(r['perf/model_flops'] for r in window)
seconds = sum(r['perf/train_seconds'] for r in window)
mfu = flops / (seconds * a.devices * a.device_tflops * 1e12)
print(f'Steps {a.start}–{a.end}; devices={a.devices}; training seconds={seconds:.3f}')
print(f'Weighted steady MFU: {mfu:.4%}')
if 'num_input_tokens_seen' in window[-1] and (a.start == 1 or a.start - 1 in rows):
    prev = 0 if a.start == 1 else rows[a.start - 1]['num_input_tokens_seen']
    tokens = window[-1]['num_input_tokens_seen'] - prev
    print(f'Global tokens/s: {tokens / seconds:,.1f}')
