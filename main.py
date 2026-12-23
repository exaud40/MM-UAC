# -*- coding: utf-8 -*-
"""
Created on Tue Dec 22 17:08:39 2026

@author: Exaud
"""

import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

COMMANDS = {
    "data-index": "data.index", "data-geometry": "data.geometry", "data-cache": "data.cache", "data-lidar-ladder": "data.lidar_ladder",
    "data-detector": "data.detector", "data-table-check": "data.table_check", "data-ladder-check": "data.ladder_check",
    "bandwidth": "experiments.bandwidth", "sweeps": "experiments.sweeps", "online-learning": "experiments.online_learning",
    "plot-bandwidth": "plots.bandwidth", "plot-sweeps": "plots.sweeps", "plot-online-learning": "plots.online_learning",
}
EXPERIMENTS = ["bandwidth", "sweeps", "online-learning"]

def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[1]
    if cmd == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")] + argv[2:], cwd=ROOT)

    if cmd not in COMMANDS:
        print(f"unknown command '{cmd}'\n\n{__doc__}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(ROOT))
    os.chdir(os.getcwd())
    sys.argv = [f"main.py {cmd}"] + argv[2:]
    runpy.run_module(COMMANDS[cmd], run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
