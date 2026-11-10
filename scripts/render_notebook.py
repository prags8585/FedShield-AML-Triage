"""Build, execute and export the EDA walkthrough notebook, then validate it.

    python scripts/render_notebook.py

Steps: scripts/make_eda_notebook.py -> execute every cell with the project kernel -> export a standalone HTML copy.
Fails (exit 1) if any cell errors, any code cell is left unexecuted, or a chart is missing.
"""
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "02_hi-medium_eda_walkthrough.ipynb"
MIN_CHARTS = 18


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def main():
    run([sys.executable, "scripts/make_eda_notebook.py"])
    run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", NB, "--ExecutePreprocessor.timeout=1800"])
    run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", NB, "--output", NB.stem + ".html"])
    nb = nbformat.read(NB, 4)
    errors = [(i, o.ename) for i, c in enumerate(nb.cells) if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    unexecuted = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.execution_count is None]
    charts = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print(f"notebook: {len(nb.cells)} cells, {charts} charts, errors={errors}, unexecuted={unexecuted}")
    if errors or unexecuted or charts < MIN_CHARTS:
        sys.exit(f"notebook validation FAILED (need 0 errors, 0 unexecuted cells, >= {MIN_CHARTS} charts)")


if __name__ == "__main__":
    main()
