import os
from datasets import load_from_disk

d = load_from_disk(os.environ.get('SWIFT_CHECK_CACHE', '/cache/train'))
expected = int(os.environ['EXPECTED_ROWS'])
if len(d) != expected:
    raise SystemExit(f'Row count mismatch: {len(d)} != {expected}; do not use this cache')
lengths = [sum(x) if isinstance(x, list) else x for x in d['lengths']]
print(f'Cache ready: {len(d)} rows, measured lengths {min(lengths)}–{max(lengths)} tokens; no sample-length filtering')
