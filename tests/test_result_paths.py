from pathlib import Path
import pytest

from portfolio_engine.config import result_csv_path


@pytest.mark.parametrize("kind", ["daily_returns", "summary", "weights_history"])
def test_result_csv_path_scheme(tmp_path: Path, kind: str) -> None:
    p = result_csv_path(tmp_path, kind, 504)
    assert p == tmp_path / f"lb504_{kind}.csv"


def test_result_csv_path_rejects_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported result kind"):
        result_csv_path(tmp_path, "unknown_kind", 504)
