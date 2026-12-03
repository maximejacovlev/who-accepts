"""Regenerate every number, figure and document from the raw export, in order.

    python run_all.py          # full pipeline (about 10 minutes, mostly bootstraps)
"""

import runpy
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["features", "eda", "models", "survival", "abtest", "twin", "build_html", "make_docs"]

sys.path.insert(0, str(SRC))
for step in STEPS:
    t = time.time()
    print(f"==> {step}", flush=True)
    runpy.run_path(str(SRC / f"{step}.py"), run_name="__main__")
    print(f"    done in {time.time() - t:.0f}s", flush=True)
subprocess.run(["tectonic", "-X", "compile", "report.tex"], cwd=SRC.parent / "report", check=False)
