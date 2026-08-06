# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import NamedTuple


class QualifiedBlockId(NamedTuple):
    """Block identity used when an integer ID crosses pool namespaces."""

    namespace_id: int
    block_id: int
