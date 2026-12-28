#!/usr/bin/env python3
"""Fix ⑫ for /dockerdata/vllm_main_ab: swap-AB FP8 block-scaled GEMM for the
(N, K, M) in VLLM_FP8_SWAPAB_TABLE (unset: no change).

Installs fp8_swapab.py next to vLLM's DeepGEMM linear kernel and makes the
fp8_gemm_nt_op custom op try it before DeepGEMM. Idempotent; keeps
deep_gemm.py.orig_swapab. Usage: install_swapab.py [TREE]
"""

import shutil
import sys
from pathlib import Path

tree = Path(sys.argv[1] if len(sys.argv) > 1 else '/dockerdata/vllm_main_ab')
pkg = tree / 'vllm/model_executor/kernels/linear/scaled_mm'
shutil.copy2(Path(__file__).with_name('fp8_swapab.py'), pkg / 'fp8_swapab.py')

EDITS = [
    ('''from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
''', '''from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from .fp8_swapab import swapab_fp8_gemm_nt, use_swapab
'''),
    ('''    use_deep_gemm_e8m0: bool,
) -> None:
    fp8_gemm_nt(
''', '''    use_deep_gemm_e8m0: bool,
) -> None:
    if use_swapab(
        q_input.shape[0], weight.shape[0], weight.shape[1]
    ) and swapab_fp8_gemm_nt(q_input, input_scale, weight, weight_scale, output):
        return
    fp8_gemm_nt(
'''),
]

path = pkg / 'deep_gemm.py'
src = path.read_text()
if 'swapab_fp8_gemm_nt' in src:
    print(f'{path}: already patched')
    sys.exit(0)
for old, new in EDITS:
    assert src.count(old) == 1, f'{path}: unexpected source'
    src = src.replace(old, new)
backup = path.with_name(path.name + '.orig_swapab')
if not backup.exists():
    shutil.copy2(path, backup)
path.write_text(src)
print(f'{path}: patched')
