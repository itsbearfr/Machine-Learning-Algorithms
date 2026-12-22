"""Run the demos as regular Python scripts, with plot windows disabled."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    scripts = sorted(root.glob("Algos/*/*.py"))
    if not scripts:
        raise SystemExit("No demos found")
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONOPTIMIZE="0")
    for path in scripts:
        print(f"\nRunning {path.stem}", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=root, env=env, check=True)
    print(f"\nAll {len(scripts)} demos passed.")


if __name__ == "__main__":
    main()
