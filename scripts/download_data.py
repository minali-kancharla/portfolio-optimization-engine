"""Fetch historical close prices once, freeze them to CSV, and write a manifest."""

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import sys

import pandas as pd

from portfolio_engine.config import Config
from portfolio_engine.data import (
    build_manifest,
    download_prices,
    save_prices,
    write_manifest,
)

TRACKED_PACKAGES = ("numpy", "pandas", "scipy", "yfinance")


def _library_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    return {name: version(name) for name in packages}


def _existing_paths(paths: tuple[Path, ...]) -> list[Path]:
    return [path for path in paths if path.exists()]


def main() -> None:
    cfg = Config()
    prices_path = cfg.data_dir / "prices.csv"
    manifest_path = cfg.data_dir / "manifest.json"

    existing = _existing_paths((prices_path, manifest_path))
    if existing:
        existing_list = ", ".join(str(p) for p in existing)
        print(
            f"Refusing to run: target file(s) already exist: {existing_list}",
            file=sys.stderr,
        )
        sys.exit(1)

    prices = download_prices(cfg)
    downloaded_at = datetime.now(timezone.utc)
    sha256 = save_prices(prices, prices_path)

    try:
        manifest = build_manifest(
            prices=prices,
            sha256=sha256,
            config=cfg,
            library_versions=_library_versions(),
            downloaded_at=downloaded_at,
        )
        write_manifest(manifest, manifest_path)
    except Exception:
        print(
            f"Manifest failed after saving {prices_path}. "
            "Delete that file and rerun.",
            file=sys.stderr,
        )
        raise

    first_date = pd.Timestamp(prices.index[0]).strftime("%Y-%m-%d")
    last_date = pd.Timestamp(prices.index[-1]).strftime("%Y-%m-%d")
    print(f"Rows: {len(prices)}")
    print(f"Date range: {first_date} to {last_date}")
    print(f"SHA-256: {sha256}")


if __name__ == "__main__":
    main()