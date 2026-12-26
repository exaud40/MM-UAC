# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 00:14:44 2026

@author: Exaud
"""
import importlib
import importlib.util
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


def smoke():
    sys.path.insert(0, str(ROOT))
    from tests.synthetic import write_files
    with tempfile.TemporaryDirectory() as tmp:
        table, meta = write_files(Path(tmp) / "data")
        for cmd in EXPERIMENTS:
            out = Path(tmp) / cmd
            print(f"--- {cmd}", flush=True)
            r = subprocess.run([sys.executable, str(ROOT / "main.py"), cmd, "--table", table, "--meta", meta, "--quick", "--out", str(out)],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0 or not any(out.glob("*.csv")):
                print(r.stdout[-1500:], r.stderr[-1500:])
                raise SystemExit(f"smoke test failed for {cmd}")
        plots = [("plot-bandwidth", ["--csv", "bandwidth/bandwidth.csv"]),
                 ("plot-sweeps", ["--sweeps", "sweeps/sweeps.csv", "--time", "sweeps/time_curves.csv"]),
                 ("plot-online-learning", ["--csv", "online-learning/online_learning.csv"])]
        for cmd, args in plots:
            args = [str(Path(tmp) / x) if "/" in x else x for x in args]
            print(f"--- {cmd}", flush=True)
            r = subprocess.run([sys.executable, str(ROOT / "main.py"), cmd, *args, "--out", str(Path(tmp) / "figures")],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout[-1500:], r.stderr[-1500:])
                raise SystemExit(f"smoke test failed for {cmd}")
        print("smoke test passed")


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[1]
    if cmd == "test":
        return subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")] + argv[2:], cwd=ROOT)
    if cmd == "smoke":
        smoke()
        return 0
    if cmd not in COMMANDS:
        print(f"unknown command '{cmd}'\n\n{__doc__}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(ROOT))
    os.chdir(os.getcwd())                                   # outputs go to the directory the user called from
    sys.argv = [f"main.py {cmd}"] + argv[2:]
    mod = COMMANDS[cmd]
    spec = importlib.util.find_spec(mod)
    if spec and spec.origin and "def main(" in Path(spec.origin).read_text(encoding="utf-8"):
        getattr(importlib.import_module(mod), "main")()
    else:
        runpy.run_module(mod, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
