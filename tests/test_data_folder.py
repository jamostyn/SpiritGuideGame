from pathlib import Path

from spirit_guide import data_folder as df
from spirit_guide import launcher


def test_the_chosen_folder_beats_the_file_and_the_system_default(tmp_path):
    """Catches: the data-folder setting being ignored, so the log lands in the wrong place."""
    (tmp_path / df.DATA_FILE).write_text(str(tmp_path / "from-file") + "\n")
    by_env = df.data_folder(env={df.DATA_ENV: str(tmp_path / "from-env")}, project=tmp_path)
    by_file = df.data_folder(env={}, project=tmp_path)
    assert by_env == (tmp_path / "from-env").resolve()
    assert by_file == (tmp_path / "from-file").resolve()


def test_each_system_gets_its_usual_app_data_folder(tmp_path):
    """Catches: a Mac-only path used on Windows (or the reverse) when nothing is chosen."""
    nothing = dict(env={}, home=tmp_path, project=tmp_path)
    assert df.data_folder(platform="darwin", **nothing) == tmp_path / "Library" / "Application Support" / "SpiritGuide"
    assert df.data_folder(platform="win32", **nothing) == tmp_path / "AppData" / "Roaming" / "SpiritGuide"
    assert df.data_folder(platform="win32", env={"APPDATA": str(tmp_path / "roam")}, home=tmp_path,
                          project=tmp_path) == tmp_path / "roam" / "SpiritGuide"


def test_tests_run_against_a_throwaway_data_folder():
    """Catches: a test run reading or writing the player's real data folder."""
    assert df.data_folder().name.startswith("spirit-guide-data-")


def test_the_launcher_writes_the_game_log_in_the_data_folder(monkeypatch):
    """Catches: the log going back to a fixed place outside the data folder (it once did)."""
    started = []

    class FakeProcess:
        pass

    def fake_popen(command, **kwargs):
        started.append((command, kwargs["stdout"].name))
        return FakeProcess()

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    launcher.start_game()
    assert started[0][0][-2:] == ["-m", "spirit_guide"]
    assert Path(started[0][1]) == df.log_file()
    assert df.log_file().parent == df.data_folder()
