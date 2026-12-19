"""Run every talktorial from top to bottom. Slow (about a minute); skip with: pytest -m 'not notebooks'."""
import os
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

import openedds

NOTEBOOKS = sorted(Path(openedds.__file__).parent.glob("talktorials/T*/talktorial.ipynb"))


@pytest.mark.notebooks
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.parent.name)
def test_notebook_runs(path, tmp_path, monkeypatch):
    # make the kernel import this copy of openedds (also when running from a source checkout)
    src = str(Path(openedds.__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    nb = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors
