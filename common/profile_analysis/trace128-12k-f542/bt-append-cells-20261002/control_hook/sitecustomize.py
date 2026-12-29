"""Control arm only: commit appended block-table columns as whole dirty rows.

With BT_APPEND_ROW_COPY=1, BlockTable.append_row marks its row dirty again, so
commit_copies_rows sees it and a deferred step retires writebacks before the
commit, exactly as before the appended-cell upload change.
"""

import importlib.abc
import importlib.util
import os
import sys

_TARGET = "vllm.v1.worker.block_table"


def _patch(module):
    def append_row(self, block_ids, row_idx):
        if not block_ids:
            return
        self._write_blocks(block_ids, row_idx)
        self.mark_dirty(row_idx, row_idx + 1)

    module.BlockTable.append_row = append_row
    print(f"bt-control: whole-row append commits pid={os.getpid()}",
          file=sys.stderr, flush=True)


class _Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


if os.environ.get("BT_APPEND_ROW_COPY") == "1":
    sys.meta_path.insert(0, _Hook())
