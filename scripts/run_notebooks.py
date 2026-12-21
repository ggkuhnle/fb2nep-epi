#!/usr/bin/env python3
"""Smoke test: execute notebooks top to bottom and fail if any cell raises an error.

Usage (from the repository root):
    pip install nbclient nbformat ipykernel
    python scripts/run_notebooks.py                 # all notebooks in notebooks/
    python scripts/run_notebooks.py notebooks/1.04_data_collection_cleaning.ipynb

The slow Bayesian notebook (1.10b) is skipped unless --all is given.
Executed copies are not saved; the notebooks in the repository are not modified.
"""
import glob
import pathlib
import sys

import nbformat
from nbclient import NotebookClient

repo = pathlib.Path(__file__).resolve().parent.parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
run_all = "--all" in sys.argv
files = args or sorted(glob.glob(str(repo / "notebooks" / "*.ipynb")))
if not args and not run_all:
    files = [f for f in files if "1.10b" not in f]

failed = []
for f in files:
    nb = nbformat.read(f, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(repo)}}, allow_errors=True)
    client.execute()
    errors = [(i, o.ename, o.evalue[:120]) for i, c in enumerate(nb.cells) if c.cell_type == "code"
              for o in c.get("outputs", []) if o.output_type == "error"]
    print(("FAIL " if errors else "ok   ") + pathlib.Path(f).name, errors if errors else "")
    if errors:
        failed.append(f)

sys.exit(1 if failed else 0)
