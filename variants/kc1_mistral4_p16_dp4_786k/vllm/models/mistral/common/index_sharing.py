# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which main attention caches one indexer's top-k selection covers.

Most sparse-MLA models run one indexer per layer, so an indexer's top-k warms
exactly its own layer's KV. Mistral Large 4 breaks that one-to-one mapping
twice over:

* **shared indexers** — only some layers run an indexer; the following layers
  reuse the top-k left in the model-wide buffer, so one selection warms a
  whole group of layers;
* **shared KV** — several layers own no KV and attend to an earlier anchor
  layer's cache, so their selection must be recorded against that anchor.

The model registers the resolved mapping here at construction and the generic
warm-page collector reads it, keeping the model-specific layout out of the
shared sparse-attention code.
"""

_INDEX_GROUP_TARGETS: dict[str, tuple[str, ...]] = {}


def register_index_group_targets(
    indexer_layer_name: str, main_layer_names: tuple[str, ...]
) -> None:
    """Declare the main caches that `indexer_layer_name`'s top-k selects for."""
    _INDEX_GROUP_TARGETS[indexer_layer_name] = tuple(main_layer_names)


def index_group_targets(indexer_layer_name: str) -> tuple[str, ...]:
    """The registered targets, or an empty tuple for one-to-one models."""
    return _INDEX_GROUP_TARGETS.get(indexer_layer_name, ())


def clear_index_group_targets() -> None:
    _INDEX_GROUP_TARGETS.clear()
