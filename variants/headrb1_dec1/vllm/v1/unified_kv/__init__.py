# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Generic Unified KV helpers.

This package contains backend-agnostic building blocks for partial KV-cache
residency. Runtime integration with schedulers, managers, and connectors is
added incrementally outside this package.
"""
