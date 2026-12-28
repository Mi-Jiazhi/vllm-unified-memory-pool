#!/usr/bin/env python3
"""Fixes ⑦ and ⑧ for /dockerdata/vllm_main_ab (cc1d020 + fixes ①–⑥).

⑦ A KV-transfer completion reported for a request the scheduler no longer
  holds is logged and skipped instead of failing `assert req_id in
  self.requests`, which takes the EngineCore down (seen on the V2 +
  MooncakeConnector D after aborted requests, stair_dspark_humming_20261106).
⑧ DSparkDeepseekV4ForCausalLM gets upstream's `draft_id_to_target_id = None`
  (full-vocab draft); without it draft_sample_method="probabilistic" fails in
  DSparkSpeculator.load_draft_model with AttributeError.
⑨ VLLM_MOONCAKE_STORE_IGNORE_EAGLE=1 makes the MooncakeStore coordinator treat
  no KV-cache group as an EAGLE group. With MTP or DSpark the drafter's layers
  join a sliding-window group flagged is_eagle_group; the store's hit search
  pops that group's last block, which moves the candidate length off the
  retention checkpoints where the other SWA groups have their windows, and
  the search never converges: 0 of 38,001 tokens hit after a GPU prefix-cache
  reset (37,888 without speculative decoding). Ignoring EAGLE can leave the
  draft KV of the last hit block stale by one position, which only affects
  draft acceptance.

⑩ fused_marlin_moe picks block_size_m from M * topk / global_num_experts
  instead of the E local experts: with EP the routed tokens spread over all
  experts, and the local count picked oversized blocks (L6 staircase above
  batch ~100). Same patch as the 2026-10-29 staircase tree (28.12.25.181).
⑪ VLLM_ENGINE_GC_FREEZE_INTERVAL=N > 0: EngineCore calls gc.freeze() after
  every N model steps, so full collections skip the running requests' token
  lists. Same patch as the 2026-10-29 staircase tree.

Idempotent; keeps <file>.orig_fix78. Usage: apply_tree_fixes.py [TREE]
"""

import shutil
import sys
from pathlib import Path

tree = Path(sys.argv[1] if len(sys.argv) > 1 else '/dockerdata/vllm_main_ab')

FIXES = [
    ('vllm/v1/core/sched/scheduler.py', 'Finished recving KV for unknown request', [
        ('''            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
''', '''            logger.debug("Finished recving KV transfer for request %s", req_id)
            if req_id not in self.requests:
                # Already freed (aborted while its KV was in flight).
                logger.warning("Finished recving KV for unknown request %s", req_id)
                continue
'''),
        ('''            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
''', '''            logger.debug("Finished sending KV transfer for request %s", req_id)
            if req_id not in self.requests:
                logger.warning("Finished sending KV for unknown request %s", req_id)
                continue
'''),
    ]),
    ('vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py',
     'VLLM_MOONCAKE_STORE_IGNORE_EAGLE', [
        ('''        use_eagle = bool(
            spec_cfg.use_eagle()
            if spec_cfg is not None and callable(getattr(spec_cfg, "use_eagle", None))
            else False
        )
''', '''        use_eagle = bool(
            spec_cfg.use_eagle()
            if spec_cfg is not None and callable(getattr(spec_cfg, "use_eagle", None))
            else False
        ) and os.environ.get("VLLM_MOONCAKE_STORE_IGNORE_EAGLE", "0") != "1"
'''),
    ]),
    ('vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/coordinator.py',
     'treat no group as EAGLE', [
        ('''        self.eagle_group_ids = {
            i for i, g in enumerate(kv_cache_groups) if g.is_eagle_group
        }
''', '''        # use_eagle=False (VLLM_MOONCAKE_STORE_IGNORE_EAGLE): treat no group as EAGLE.
        self.eagle_group_ids = {
            i for i, g in enumerate(kv_cache_groups) if g.is_eagle_group and use_eagle
        }
'''),
        ('''            if any(self.kv_cache_groups[gid].is_eagle_group for gid in group_ids)
        }
''', '''            if self.use_eagle
            and any(self.kv_cache_groups[gid].is_eagle_group for gid in group_ids)
        }
'''),
    ]),
    ('vllm/model_executor/layers/fused_moe/experts/marlin_moe.py', 'num_experts_for_block', [
        ('''    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break
''', '''    # With expert parallelism the M * topk routed tokens spread over all
    # global experts, not just the E local ones.
    num_experts_for_block = global_num_experts if global_num_experts > 0 else E
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / num_experts_for_block / block_size_m < 0.9:
            break
'''),
    ]),
    ('vllm/v1/engine/core.py', 'VLLM_ENGINE_GC_FREEZE_INTERVAL', [
        ('''        maybe_attach_gc_debug_callback()
        # Enable environment variable cache''', '''        maybe_attach_gc_debug_callback()
        # VLLM_ENGINE_GC_FREEZE_INTERVAL=N > 0: gc.freeze() after every N model
        # steps, so full collections skip the token lists of running requests
        # (their cost grows with batch x context). Cyclic garbage created
        # between freezes is never collected.
        self._gc_freeze_interval = int(
            os.environ.get("VLLM_ENGINE_GC_FREEZE_INTERVAL", "0")
        )
        self._steps_since_gc_freeze = 0
        # Enable environment variable cache'''),
        ('''    def post_step(self, model_executed: bool) -> None:
''', '''    def post_step(self, model_executed: bool) -> None:
        if model_executed and self._gc_freeze_interval > 0:
            self._steps_since_gc_freeze += 1
            if self._steps_since_gc_freeze >= self._gc_freeze_interval:
                self._steps_since_gc_freeze = 0
                gc.freeze()
'''),
    ]),
    ('vllm/models/deepseek_v4/nvidia/dspark.py', 'draft_id_to_target_id = None', [
        ('''    has_own_embed_tokens = False
    has_own_lm_head = False
''', '''    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full-vocab draft: draft ids are target ids, no remapping needed.
    draft_id_to_target_id = None
'''),
    ]),
]

for rel, mark, edits in FIXES:
    path = tree / rel
    src = path.read_text()
    if mark in src:
        print(f'{rel}: already patched')
        continue
    for old, new in edits:
        assert src.count(old) == 1, f'{rel}: unexpected source'
        src = src.replace(old, new)
    backup = path.with_name(path.name + '.orig_fix78')
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(src)
    print(f'{rel}: patched')
