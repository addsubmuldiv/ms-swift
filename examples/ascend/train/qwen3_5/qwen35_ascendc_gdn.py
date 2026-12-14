"""Opt-in AscendC GDN test backend; leave other SWIFT models unchanged."""
import os
from ascendc_gdn import chunk_gated_delta_rule

from swift.model.models import qwen

if os.environ.get('SWIFT_ASCENDC_GROUPED_QK') == '1':
    chunk_gated_delta_rule._swift_native_grouped_qk = True
    print('[qwen35] AscendC native grouped Q/K enabled', flush=True)
qwen.chunk_gated_delta_rule = chunk_gated_delta_rule
print('[qwen35] using experimental AscendC GDN backend', flush=True)
