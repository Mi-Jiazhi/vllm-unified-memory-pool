#!/usr/bin/env python3
"""Probe-only logging for PLAN_agentx_64card_mtp_humming.md §7 (not a fix).

With VLLM_DEBUG_PREFIX_HIT=1 the hybrid KV-cache coordinator logs its
attention groups once, and for every find_longest_cache_hit the candidate
length each group was asked for and the length it returned, per fixed-point
iteration. Applied to a copy of /dockerdata/vllm_main_ab only.

Usage: debug_prefix_hit_patch.py TREE
"""

import sys
from pathlib import Path

path = Path(sys.argv[1]) / 'vllm/v1/core/kv_cache_coordinator.py'
src = path.read_text()
if 'VLLM_DEBUG_PREFIX_HIT' in src:
    sys.exit('already patched')
edits = [
    ('from vllm import envs\n',
     'import os\n\nfrom vllm import envs\nfrom vllm.logger import init_logger\n'),
    ('class KVCacheCoordinator(ABC):\n',
     'logger = init_logger(__name__)\n_DEBUG_HIT = os.environ.get("VLLM_DEBUG_PREFIX_HIT") == "1"\n\n\n'
     'class KVCacheCoordinator(ABC):\n'),
    ('''        # Propagate the eagle bit to each manager (default to ``use_eagle=False``).
''', '''        if _DEBUG_HIT:
            logger.info(
                "prefix-hit groups (sched block %d, retention %s): %s",
                self.scheduler_block_size,
                self.retention_interval,
                [(type(g.spec).__name__, g.spec.block_size,
                  getattr(g.spec, "sliding_window", None), g.group_ids, g.use_eagle)
                 for g in self.attention_groups],
            )
        # Propagate the eagle bit to each manager (default to ``use_eagle=False``).
'''),
    ('''        eagle_verified: set[int] = set()

        while True:
''', '''        eagle_verified: set[int] = set()
        trace: list[tuple] = []

        while True:
'''),
    ('''                _new_hit_length = len(hit_blocks[0]) * spec.block_size
                if drop_eagle_block:
''', '''                _new_hit_length = len(hit_blocks[0]) * spec.block_size
                if _DEBUG_HIT:
                    trace.append((idx, int(drop_eagle_block), _max_length, _new_hit_length))
                if drop_eagle_block:
'''),
    ('''        # Uncached shared prefix detection: If any attn. group cached a longer prefix
''', '''        if _DEBUG_HIT:
            logger.info("prefix-hit max=%d hit=%d trace=%s", max_cache_hit_length, hit_length, trace)
        # Uncached shared prefix detection: If any attn. group cached a longer prefix
'''),
]
for old, new in edits:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
path.write_text(src)
print('patched', path)
