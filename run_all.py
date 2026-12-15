"""Run every step in order. Usage:  python run_all.py [--data <data folder>] [--out <results folder>]"""
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
steps = ["01_build_network.py", "02_stability_and_cutoffs.py", "03_language_analysis.py",
         "04_language_robustness.py", "05_threshold_views.py", "06_worked_examples.py"]
for s in steps:
    t0 = time.time()
    print(f"\n=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, str(here / s)] + sys.argv[1:], cwd=here)
    if r.returncode:
        raise SystemExit(f"{s} failed (exit code {r.returncode})")
    print(f"--- {s} finished in {time.time() - t0:.0f}s", flush=True)
print("\nAll steps finished. See the results/ folder.")
