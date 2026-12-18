import importlib.util
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_results_notebook.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_results_notebook", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_is_valid_and_unexecuted():
    nb = _load_builder().build_notebook()

    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert code_cells
    assert all(c.outputs == [] and c.execution_count is None for c in code_cells)


def test_every_code_cell_is_valid_python():
    nb = _load_builder().build_notebook()

    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"<cell {i}>", "exec")


def test_notebook_contains_no_typed_in_result_numbers():
    nb = _load_builder().build_notebook()

    prose = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    # Sharpe ratios and CAGRs must come from results/, never from the text.
    for forbidden in ("0.352", "0.364", "1.169", "0.805"):
        assert forbidden not in prose
