"""Turn a pytest log into GitHub error annotations, which tools/ci_status.py reads without signing in.

    python tools/failed_tests.py tests.log
    python tools/failed_tests.py --tail "Build of the Mac app" build.log    the last lines of any log, as one annotation

Made for `pytest -v`. First what stopped the run, if something did: the test that was running and the stack of every
thread (pytest.ini sets the time limit; a crash prints the same). Then one annotation per failing test with its
message. Not a test itself; used by .github/workflows/tests.yml. Pattern: Tutoring Software, tools/failed_tests.py.
"""

import re
import sys
from pathlib import Path

STOPPED = re.compile(r"Timeout \([\d:.]+\)!|Fatal Python error|Windows fatal exception")
IN_TEST = re.compile(r'File ".*?([^\\/"]+\.py)", line (\d+) in (test_\w+)')
RESULT = re.compile(r"^(\S+\.py::.*?) (?:FAILED|ERROR)\s*(?:\[|$)")  # as each test ends
SUMMARY = re.compile(r"^(?:FAILED|ERROR) (\S+\.py\S*)")  # the list at the end
RUNNING = re.compile(r"^(\S+\.py::\S+)\s*$")  # started, no result
BLOCK = re.compile(r"^_{3,} (?:ERROR at \w+ of )?(\S.*?) _{3,}$")
STACK_LINES = 60
MESSAGE_LINES = 60
MOST = 10  # GitHub keeps ten error annotations per step


def annotation(title, text):
    text = text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
    return f"::error title={title}::{text}"


TAIL_LINES = 25
TAIL_LINE_CHARS = 300


def tail_annotation(title, log, count=TAIL_LINES):
    """One annotation holding the last ``count`` non-empty lines of a log (a build or an app check that failed
    without a test to name), each cut to a readable length."""
    lines = [line.rstrip()[:TAIL_LINE_CHARS] for line in log.splitlines() if line.strip()]
    return annotation(title, "\n".join(lines[-count:]) or "no output at all")


def messages(lines):
    """{test name as in its failure's heading: the lines pytest marks with E}"""
    found, name = {}, None
    for line in lines:
        heading = BLOCK.match(line)
        if heading:
            name = heading.group(1)
        elif name and line.startswith("E "):
            found.setdefault(name, []).append(line[1:].strip())
    return found


def stop_line(lines):
    """Where the report of a stopped run starts, or None. The stacks follow within three lines; that tells it from a
    failing test's message that quotes the stop of a game it started. The last one: Windows can survive an exception."""
    for i in range(len(lines) - 1, -1, -1):
        if STOPPED.search(lines[i]) and any(line.startswith(("Thread 0x", "Current thread")) for line in lines[i + 1:i + 4]):
            return i
    return None


def annotations(log):
    lines = log.splitlines()
    found = []
    start = stop_line(lines)
    if start is not None:
        stack = lines[start:start + STACK_LINES]
        where = next((m for m in map(IN_TEST.search, lines[start:]) if m), None)
        stuck = f"{where[3]} ({where[1]} line {where[2]})" if where else "unknown test"
        found.append(annotation("Run stopped", "\n".join([f"Stopped in {stuck}", *stack])))
    elif lines and RUNNING.match(lines[-1]):
        found.append(annotation("Run stopped", f"Cut off while running {RUNNING.match(lines[-1])[1]}"))
    names = dict.fromkeys(m[1] for line in lines for m in (RESULT.match(line), SUMMARY.match(line)) if m)
    said = messages(lines)
    for name in names:
        short = name.split("::", 1)[-1].replace("::", ".")
        found.append(annotation("Failing test", "\n".join([name, *said.get(short, [])[:MESSAGE_LINES]])))
    if len(found) > MOST:
        found[MOST - 1:] = [annotation("More failing tests", f"{len(found) - MOST + 1} more, see the log")]
    return found


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "--tail":
        print(tail_annotation(sys.argv[2], Path(sys.argv[3]).read_text(encoding="utf-8", errors="replace")))
    else:
        print("\n".join(annotations(Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"))))
