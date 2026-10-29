"""Run several drivers in one launch, in order.

Env:
    UKV_COMBO_DRIVERS: space-separated driver paths (each gets the launch env).
"""

import os
import subprocess
import sys

status = 0
for driver in os.environ["UKV_COMBO_DRIVERS"].split():
    print(f"=== driver {driver}", flush=True)
    status = subprocess.call([sys.executable, driver, *sys.argv[1:]]) or status
sys.exit(status)
