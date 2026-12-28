#!/usr/bin/env python3
"""Fix ⑬ for /dockerdata/vllm_main_ab: VLLM_SHARED_EXPERTS_BEFORE_ROUTED=1.

With the shared experts on the aux stream, the runner launches them after the
routed experts and joins the streams only at the end, so in the captured graph
the shared chain (w13 -> act -> w2) races the routed chain (gate -> top-k ->
align -> quant -> w13 -> act -> w2). From batch 68 on (L6 Humming D) the shared
w2 GEMM starts within ~1 us of the routed w13 kernel, and calls that overlap it
run 25-35 us longer in some layers. With the flag the shared experts are
launched right after top-k and joined before the routed kernels: they overlap
only the gate and top-k. Idempotent; keeps moe_runner.py.orig_fix13.
Usage: apply_shared_order_fix.py [TREE]
"""

import shutil
import sys
from pathlib import Path

tree = Path(sys.argv[1] if len(sys.argv) > 1 else '/dockerdata/vllm_main_ab')
path = tree / 'vllm/model_executor/layers/fused_moe/runner/moe_runner.py'
MARK = 'VLLM_SHARED_EXPERTS_BEFORE_ROUTED'
EDITS = [
    ('''from contextlib import nullcontext
''', '''import os
from contextlib import nullcontext
'''),
    ('''        (shared_expert_output, fused_expert_output).
        """
        self._maybe_apply_shared_experts(
            shared_experts_input, SharedExpertsOrder.NO_OVERLAP
        )
''', '''        (shared_expert_output, fused_expert_output).
        """
        self._maybe_apply_shared_experts(
            shared_experts_input, SharedExpertsOrder.NO_OVERLAP
        )
        shared_launched = False
'''),
    ('''                input_ids=input_ids,
            )

            fused_out = self.routed_experts.forward_modular(
''', '''                input_ids=input_ids,
            )

            if os.environ.get("VLLM_SHARED_EXPERTS_BEFORE_ROUTED", "0") == "1":
                # Join the shared-expert stream before the routed kernels: the
                # shared GEMMs then overlap only the gate and top-k instead of
                # competing with the routed expert GEMMs for SMs.
                self._maybe_apply_shared_experts(
                    shared_experts_input,
                    SharedExpertsOrder.MULTI_STREAM_OVERLAPPED,
                )
                shared_launched = True

            fused_out = self.routed_experts.forward_modular(
'''),
    ('''        self._maybe_apply_shared_experts(
            shared_experts_input,
            SharedExpertsOrder.MULTI_STREAM_OVERLAPPED,
        )

        return (
''', '''        if not shared_launched:
            self._maybe_apply_shared_experts(
                shared_experts_input,
                SharedExpertsOrder.MULTI_STREAM_OVERLAPPED,
            )

        return (
'''),
]

src = path.read_text()
if MARK in src:
    print(f'{path}: already patched')
    sys.exit(0)
for old, new in EDITS:
    assert src.count(old) == 1, f'{path}: unexpected source:\n{old}'
    src = src.replace(old, new)
backup = path.with_name(path.name + '.orig_fix13')
if not backup.exists():
    shutil.copy2(path, backup)
path.write_text(src)
print(f'{path}: patched')
