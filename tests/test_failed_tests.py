"""A stuck or failing test must be named in GitHub's report (real pytest runs on made-up tests, with the project's pytest.ini)."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
INI = PROJECT / "pytest.ini"
_spec = importlib.util.spec_from_file_location("failed_tests", PROJECT / "tools" / "failed_tests.py")
_reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reader)
annotations = _reader.annotations


def log_of(tmp_path, code, *options):
    (tmp_path / "test_made_up.py").write_text(code, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-v", "-c", str(INI), f"--rootdir={tmp_path}", "-p", "no:cacheprovider", *options, "test_made_up.py"],
        cwd=tmp_path, env={**os.environ, "CI": "true"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", timeout=30,
    )
    assert done.returncode != 0, done.stdout
    return done.stdout


def test_a_stuck_test_is_stopped_and_named_with_its_place(tmp_path):
    """Catches: a hang that runs into GitHub's limit with no test named (13 December: two pictures compared inside an assert)."""
    log = log_of(tmp_path, (
        "import time\n"
        "def test_wrong():\n    assert 1 == 2\n"
        "def test_stuck():\n    time.sleep(60)\n"
    ), "-o", "faulthandler_timeout=1")
    stopped, failing = annotations(log)
    assert stopped.startswith("::error title=Run stopped::Stopped in test_stuck (test_made_up.py line 5)%0A")
    assert "Timeout (0:00:01)!" in stopped
    assert failing == "::error title=Failing test::test_made_up.py::test_wrong"


def test_a_child_games_stack_reaches_the_report(tmp_path):
    """Catches: a game stuck in its own process reported without where it was stuck, or taken for the whole run stopping."""
    log = log_of(tmp_path, "def test_child():\n    assert False, 'Timeout (0:01:30)!\\n  File \"app.py\", line 7 in go'\n")
    (failing,) = annotations(log)
    assert failing.startswith("::error title=Failing test::test_made_up.py::test_child%0A")
    assert "Timeout (0:01:30)!" in failing and 'File "app.py", line 7 in go' in failing


def test_a_run_cut_off_from_outside_names_the_test_that_was_running():
    """Catches: GitHub's own step limit leaving the report empty."""
    assert annotations("tests/test_a.py::test_one PASSED [ 1%]\ntests/test_a.py::test_two ") == [
        "::error title=Run stopped::Cut off while running tests/test_a.py::test_two"]


def test_a_failed_build_is_named_by_the_last_lines_of_its_log_in_one_annotation(tmp_path):
    """Catches: a failed build or app check reporting only 'exit code 1' (the first Mac release build did), or the
    reason (the END of the log) being cut off in favour of the start."""
    log = "\n".join(["noise line %d" % i for i in range(100)] + ["", "PyInstaller.exceptions.Boom: 100%", "exit code 1"])
    text = _reader.tail_annotation("Build of the app (macOS)", log)
    assert text.startswith("::error title=Build of the app (macOS)::")
    assert text.endswith("PyInstaller.exceptions.Boom: 100%25%0Aexit code 1") and "noise line 99" in text
    assert "noise line 10%0A" not in text and "\n" not in text
    assert "no output at all" in _reader.tail_annotation("t", "\n\n")
    out = tmp_path / "b.log"
    out.write_text(log, encoding="utf-8")
    done = subprocess.run([sys.executable, "-B", str(PROJECT / "tools" / "failed_tests.py"), "--tail", "T", str(out)],
                          capture_output=True, text=True)
    assert done.stdout.strip().startswith("::error title=T::") and done.stdout.strip().endswith("exit code 1")
