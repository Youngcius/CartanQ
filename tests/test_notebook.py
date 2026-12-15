"""The tutorial notebook must run from a clean kernel."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("matplotlib")
pytest.importorskip("ipykernel")
pytest.importorskip("weylchamber")  # the Weyl-chamber figures of sections 4 and 6

NOTEBOOK = Path(__file__).resolve().parents[1] / "examples" / "ashn_tutorial.ipynb"


@pytest.mark.filterwarnings("ignore")
def test_tutorial_notebook_executes(tmp_path):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
    client = nbclient.NotebookClient(
        notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}
    )
    client.execute()
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code_cells) >= 15
    for cell in code_cells:
        assert all(output.output_type != "error" for output in cell.outputs)
    figures = sum(
        "image/png" in output.get("data", {}) for cell in code_cells for output in cell.outputs
    )
    assert figures == 8
