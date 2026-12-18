import importlib.util
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_all.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_all", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _names(steps):
    return [Path(command[1]).name if command[1].endswith(".py") else command[2] for _, command in steps]


def test_full_pipeline_order():
    steps = _load().build_steps()

    assert _names(steps) == [
        "download_data.py",
        "download_risk_free.py",
        "run_backtest.py",
        "make_backtest_plots.py",
        "make_frontier_plot.py",
        "build_results_notebook.py",
        "jupyter",
    ]


def test_skip_download_drops_only_the_two_download_steps():
    module = _load()

    full = module.build_steps()
    skipped = module.build_steps(skip_download=True)

    assert len(full) - len(skipped) == 2
    assert [label for label, _ in skipped] == [label for label, _ in full][2:]


def test_stops_at_first_failure_and_returns_its_exit_code():
    module = _load()
    calls = []

    def runner(command, cwd):
        calls.append(command)
        return SimpleNamespace(returncode=3 if len(calls) == 2 else 0)

    steps = [("a", ["a"]), ("b", ["b"]), ("c", ["c"])]

    assert module.run_steps(steps, runner=runner) == 3
    assert calls == [["a"], ["b"]]


def test_all_steps_run_when_everything_succeeds():
    module = _load()
    calls = []

    def runner(command, cwd):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    steps = [("a", ["a"]), ("b", ["b"])]

    assert module.run_steps(steps, runner=runner) == 0
    assert calls == [["a"], ["b"]]


def test_main_skip_download_flag_runs_analysis_steps_only():
    module = _load()
    calls = []
    original = module.run_steps

    def fake_run_steps(steps, **kwargs):
        calls.append(steps)
        return 0

    module.run_steps = fake_run_steps
    try:
        assert module.main(["--skip-download"]) == 0
    finally:
        module.run_steps = original

    assert len(calls[0]) == len(module.ANALYSIS_STEPS)
