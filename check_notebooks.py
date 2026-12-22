"""Run trusted notebook cells in fresh processes without modifying their outputs."""

import json
import os
from pathlib import Path
import subprocess
import sys


def run_notebook(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["nbformat"] == 4
    namespace = {"__name__": "__main__"}
    count = 0
    for i, cell in enumerate(doc["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        exec(compile(source, f"{path.name}, cell {i}", "exec"), namespace)
        plt.close("all")
        count += 1
    assert count > 0, f"No code in {path}"
    print(f"PASS {path.name} ({count} code cells)", flush=True)


def main():
    if not __debug__:
        raise SystemExit("Run Python without -O so assertions are enabled.")
    if len(sys.argv) > 1:
        run_notebook(Path(sys.argv[1]))
        return
    root = Path(__file__).resolve().parent
    paths = sorted(root.glob("[0-9][0-9]_*/*.ipynb"))
    if not paths:
        raise SystemExit("No notebooks found.")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for path in paths:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), str(path)],
                       cwd=path.parent, env=env, check=True)
    print(f"All {len(paths)} notebooks passed.")


if __name__ == "__main__":
    main()
