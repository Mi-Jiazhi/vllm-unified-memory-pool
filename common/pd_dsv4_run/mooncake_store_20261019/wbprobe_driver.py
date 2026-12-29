"""export_driver.py with the consumer's writeback counter sampled alongside.

A background thread polls the decode engine's /unified_kv_runtime every
UKV_WBP_INTERVAL_S seconds and appends ``{"wall", "writeback_committed",
"writeback_pending", "writeback_transient_fallbacks"}`` to
``$UKV_WBP_OUT``; compare it with the put times in the UKV_MC_SHA tables to
see whether writebacks preceded a handoff export's reads.
"""

import json
import os
import runpy
import threading
import time
from pathlib import Path

import requests

DECODE = os.environ["UNIFIED_KV_PD_DECODE_URL"]
OUT = os.environ["UKV_WBP_OUT"]
INTERVAL_S = float(os.environ.get("UKV_WBP_INTERVAL_S", "0.25"))
NO_PROXY = {"http": None, "https": None}


def poll(stop: threading.Event) -> None:
    with open(OUT, "a", encoding="utf-8") as fh:
        while not stop.is_set():
            try:
                admission = requests.get(
                    f"{DECODE}/unified_kv_runtime", timeout=10, proxies=NO_PROXY
                ).json()["admission"]
                fh.write(
                    json.dumps(
                        {
                            "wall": time.time(),
                            **{
                                key: admission.get(key)
                                for key in (
                                    "writeback_committed",
                                    "writeback_pending",
                                    "writeback_transient_fallbacks",
                                )
                            },
                        }
                    )
                    + "\n"
                )
                fh.flush()
            except Exception as exc:  # noqa: BLE001
                fh.write(json.dumps({"wall": time.time(), "error": repr(exc)}) + "\n")
            stop.wait(INTERVAL_S)


stop = threading.Event()
thread = threading.Thread(target=poll, args=(stop,), daemon=True)
thread.start()
try:
    runpy.run_path(
        str(Path(__file__).with_name("export_driver.py")), run_name="__main__"
    )
finally:
    stop.set()
    thread.join(timeout=5)
