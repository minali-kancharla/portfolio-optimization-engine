"""Download FRED DGS3MO (3-Month Treasury yield) CSV and write a SHA-256 manifest."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from portfolio_engine.config import Config

SERIES_ID = "DGS3MO"
SOURCE_URL = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={SERIES_ID}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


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

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    retrieved_at_utc = datetime.now(timezone.utc).isoformat()

    with urlopen(SOURCE_URL, timeout=30) as response:
        raw_bytes = response.read()

    out_csv.write_bytes(raw_bytes)

    preview_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()[:5]
    print("=== First lines of rf_dgs3mo.csv ===")
    for line in preview_lines:
        print(line)

    parsed = pd.read_csv(out_csv, na_values=["", "."])
    date_col = parsed.columns[0]
    val_col = parsed.columns[1]

    dt_series = pd.to_datetime(parsed[date_col], errors="coerce")
    num_series = pd.to_numeric(parsed[val_col], errors="coerce")
    valid_dates = dt_series[dt_series.notna() & num_series.notna()]

    first_date = (
        valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else None
    )
    last_date = (
        valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else None
    )

    manifest = {
        "series_id": SERIES_ID,
        "source_url": SOURCE_URL,
        "retrieved_at_utc": retrieved_at_utc,
        "first_date": first_date,
        "last_date": last_date,
        "row_count": int(len(parsed)),
        "sha256": _sha256_file(out_csv),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out_csv} and {out_manifest}")


if __name__ == "__main__":
    main()
