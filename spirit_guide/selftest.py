"""`--self-test`: the result of the built app's own check, as text, a file and an exit code.

The check itself (build the world, draw both views offscreen) is `__main__.self_test` and
`render/draw_check.py`. This part has no Panda3D. The packaged Windows app has no console, so the
result is also written to the data folder's `self-test.txt`, which the build and the release workflow read.
"""

import sys

from . import __version__
from .data_folder import self_test_file


def forget_old_result(path=None):
    """Remove an earlier result, so a run that dies early cannot leave a stale 'OK' behind."""
    try:
        (path or self_test_file()).unlink()
    except OSError:
        pass


def report(problems, renderer=None, path=None, stream=None):
    """Write and print the result. -> the exit code: 0 only when there are no problems and the result file was written."""
    path = path or self_test_file()
    if problems:
        text = "self-test FAILED\n" + "\n".join(problems)
    else:
        text = f"self-test OK, version {__version__}, drawn by {renderer}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    except OSError as error:
        text += f"\nthe result could not be written to {path}: {error}"
        problems = problems or [str(error)]
    stream = stream or (sys.stderr if problems else sys.stdout)
    if stream:   # None in a windowed Windows app
        print(text, file=stream)
    return 1 if problems else 0
