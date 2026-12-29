# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe

NUM_SMS = 78
BASE_NUM_SMS = [78, 40, 256, 0]


def _configs():
    bounds = [(0, 8), (8, 64), (64, 4096), (4096, 1 << 30)]
    return [
        [lo, hi, {"block_shape": (8, 128, 128), "num_sms": num_sms}]
        for (lo, hi), num_sms in zip(bounds, BASE_NUM_SMS)
    ]


@pytest.mark.parametrize(
    "reserved, expected",
    [(0, BASE_NUM_SMS), (1, [77, 40, 256, 77]), (40, [38, 38, 256, 38])],
)
def test_reserve_humming_moe_sms(monkeypatch, reserved, expected):
    monkeypatch.setenv("VLLM_HUMMING_MOE_RESERVED_SMS", str(reserved))
    monkeypatch.setattr(
        fused_humming_moe.current_platform,
        "num_compute_units",
        lambda device_id=0: NUM_SMS,
    )
    monkeypatch.setattr(fused_humming_moe.torch.cuda, "current_device", lambda: 0)
    configs = _configs()

    capped = fused_humming_moe.reserve_humming_moe_sms(configs)

    assert [c["num_sms"] for _, _, c in capped] == expected
    assert [(lo, hi) for lo, hi, _ in capped] == [(lo, hi) for lo, hi, _ in configs]
    assert [c["num_sms"] for _, _, c in configs] == BASE_NUM_SMS
