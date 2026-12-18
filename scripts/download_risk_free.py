"""Download FRED DGS3MO (3-Month Treasury yield) CSV and write a SHA-256 manifest."""

import io
import json
from datetime import datetime, timezone
from urllib.request import urlopen

import pandas as pd

from portfolio_engine.config import Config
from portfolio_engine.data import file_sha256
from portfolio_engine.risk_free import load_risk_free_series

SERIES_ID = "DGS3MO"
SOURCE_URL = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={SERIES_ID}"


def main() -> None:
    cfg = Config()
    out_csv = cfg.data_dir / "rf_dgs3mo.csv"
    out_manifest = cfg.data_dir / "rf_dgs3mo_manifest.json"

    if out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_csv}")
    if out_manifest.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing manifest: {out_manifest}"
        )

    with urlopen(SOURCE_URL, timeout=30) as response:
        raw_bytes = response.read()

    preview_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()[:5]
    print("=== First lines of downloaded DGS3MO payload ===")
    for line in preview_lines:
        print(line)

    # Validate payload in memory before writing any files to disk
    parsed = pd.read_csv(io.BytesIO(raw_bytes), na_values=["", "."])
    if parsed.shape[1] < 2:
        raise ValueError("Downloaded DGS3MO CSV must have at least two columns.")
    if parsed.columns[1] != SERIES_ID:
        raise ValueError(
            f"Expected second column to be {SERIES_ID!r}, got {parsed.columns[1]!r}."
        )
    n_rows_total = int(len(parsed))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_bytes(raw_bytes)
    retrieved_at_utc = datetime.now(timezone.utc).isoformat()

    series = load_risk_free_series(out_csv, expected_column=SERIES_ID)
    n_observations = int(len(series))
    first_date = series.index[0].strftime("%Y-%m-%d")
    last_date = series.index[-1].strftime("%Y-%m-%d")
    digest = file_sha256(out_csv)

    manifest = {
        "series_id": SERIES_ID,
        "units": "percent, annualized",
        "source_url": SOURCE_URL,
        "retrieved_at_utc": retrieved_at_utc,
        "first_date": first_date,
        "last_date": last_date,
        "n_rows_total": n_rows_total,
        "n_observations": n_observations,
        "sha256": digest,
    }

    try:
        out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to write manifest {out_manifest} after writing {out_csv}. "
            f"Delete {out_csv} (and {out_manifest} if partially created) and rerun."
        ) from exc

    print(f"first_date: {first_date}")
    print(f"last_date: {last_date}")
    print(f"n_rows_total: {n_rows_total}")
    print(f"n_observations: {n_observations}")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
