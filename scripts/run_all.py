"""Run the whole pipeline, in order, from the repository root.

    python scripts/run_all.py                  # everything
    python scripts/run_all.py --skip-download  # reuse data/ already on disk

Each step is a separate process. The first step that fails stops the run, and the
exit code is that step's exit code, so a broken step is never hidden by a later one.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

DOWNLOAD_STEPS = [
    ("download prices", [sys.executable, str(SCRIPTS / "download_data.py")]),
    ("download risk-free rate", [sys.executable, str(SCRIPTS / "download_risk_free.py")]),
]

ANALYSIS_STEPS = [
    ("run walk-forward backtests", [sys.executable, str(SCRIPTS / "run_backtest.py")]),
    ("draw backtest figures", [sys.executable, str(SCRIPTS / "make_backtest_plots.py")]),
    ("draw efficient frontier", [sys.executable, str(SCRIPTS / "make_frontier_plot.py")]),
    ("build results notebook", [sys.executable, str(SCRIPTS / "build_results_notebook.py")]),
    (
        "execute results notebook",
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "notebooks/results.ipynb",
        ],
    ),
]


def build_steps(skip_download: bool = False) -> list[tuple[str, list[str]]]:
    """Return the ordered (label, command) steps to run."""
    return ([] if skip_download else list(DOWNLOAD_STEPS)) + list(ANALYSIS_STEPS)


def run_steps(steps, runner=subprocess.run, cwd: Path = REPO_ROOT) -> int:
    """Run steps in order. Return 0 if all succeed, else the first failing exit code."""
    total = len(steps)
    for index, (label, command) in enumerate(steps, start=1):
        print(f"[{index}/{total}] {label}", flush=True)
        result = runner(command, cwd=cwd)
        if result.returncode != 0:
            print(
                f"Step {index}/{total} failed ({label}), exit code {result.returncode}. Stopping.",
                file=sys.stderr,
            )
            return result.returncode
    print(f"All {total} steps finished.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="skip the two download steps and reuse the files already in data/",
    )
    args = parser.parse_args(argv)
    return run_steps(build_steps(skip_download=args.skip_download))


if __name__ == "__main__":
    sys.exit(main())
