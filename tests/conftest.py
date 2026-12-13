"""Test set-up. This file runs before any test imports the game.

1. The game's data folder (SPIRIT_GUIDE_DATA, spirit_guide/data_folder.py) is pointed at a throwaway
   folder, so no test can touch the player's real folder.
2. Inside the workspace, every temporary file goes under <workspace>/.scratch/spirit-guide-tests/
   (workspace rule); elsewhere (GitHub's machines, a plain copy) the system temp folder is used.
3. In the agent sandbox (env SANDBOX_RUNTIME) a test that opens a graphics window (marked `window`) is
   skipped; the same tests run on the owner's Mac and on GitHub (dev-tests branch).
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_WORKSPACE = Path(__file__).resolve().parents[3]
if (_WORKSPACE / "LOCK.md").is_file():
    _SCRATCH = _WORKSPACE / ".scratch" / "spirit-guide-tests"
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(_SCRATCH)

DATA_FOLDER = tempfile.mkdtemp(prefix="spirit-guide-data-")
os.environ["SPIRIT_GUIDE_DATA"] = DATA_FOLDER
atexit.register(shutil.rmtree, DATA_FOLDER, ignore_errors=True)

import numpy as np
import pytest

from spirit_guide.voxels import build_tree_patch
from spirit_guide.world import build_island


@pytest.fixture(scope="session")
def island():
    return build_island()


@pytest.fixture(scope="session")
def patch(island):
    return build_tree_patch(island, plant_rng=np.random.default_rng(7))


@pytest.fixture(scope="session")
def camp(patch):
    """The opening camp: a band of 50 a short walk from the spirit tree."""
    from spirit_guide import config as cfg
    from spirit_guide.camp import camp_on_patch

    return camp_on_patch(patch, patch.tree_x_m, patch.tree_y_m, cfg.CAMP_START_DISTANCE_M, 50,
                         toward_deg=patch.look_bearing_deg + cfg.CAMP_VIEW_OFFSET_DEG)


def pytest_collection_modifyitems(items):
    if not os.environ.get("SANDBOX_RUNTIME"):
        return
    skip = pytest.mark.skip(reason="needs a graphics window: not started in the agent sandbox")
    for item in items:
        if "window" in item.keywords:
            item.add_marker(skip)
