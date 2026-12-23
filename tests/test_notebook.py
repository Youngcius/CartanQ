"""The example notebooks must run from a clean kernel."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")
pytest.importorskip("matplotlib")
pytest.importorskip("ipykernel")

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "name, requirements, expected_figures",
    [
        ("ashn_tutorial", ["weylchamber"], 8),
        ("synthesis_tutorial", ["pylatexenc", "gulps"], 5),
        ("rebase_tutorial", ["pylatexenc", "gulps", "pytket"], 6),
        ("routing_tutorial", ["pylatexenc"], 6),
    ],
)
def test_notebook_executes(name, requirements, expected_figures, tmp_path):
    for module in requirements:
        pytest.importorskip(module)
    notebook = nbformat.read(EXAMPLES / f"{name}.ipynb", as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
    client = nbclient.NotebookClient(
        notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}
    )
    client.execute()
    outputs = [o for cell in notebook.cells if cell.cell_type == "code" for o in cell.outputs]
    assert outputs and all(output.output_type != "error" for output in outputs)
    assert sum("image/png" in output.get("data", {}) for output in outputs) == expected_figures
