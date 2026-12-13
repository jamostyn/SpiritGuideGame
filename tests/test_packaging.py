"""The packaged app's own parts (no window): the self-test's report and failure handling, what the packaged app
does differently, the licence collector, and the facts the build scripts, workflows and README must agree on."""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from panda3d.core import PNMImage

from spirit_guide import __main__ as entry
from spirit_guide import data_folder as df
from spirit_guide import frozen, selftest
from spirit_guide.render import draw_check

PROJECT = Path(__file__).resolve().parent.parent
ASSETS = ("SpiritGuide-mac-arm64.zip", "SpiritGuide-windows-x64.exe")


def read(name):
    return (PROJECT / name).read_text(encoding="utf-8")


# --- the self-test ---------------------------------------------------------------------------------------------

def test_the_self_test_result_is_written_and_only_a_clean_run_exits_zero(tmp_path):
    """Catches: a failing self-test exiting 0 (a broken app released), or the result file not saying what failed."""
    path = tmp_path / "data" / "self-test.txt"
    assert selftest.report([], "SomeRenderer", path, stream=None) == 0
    assert path.read_text(encoding="utf-8").startswith("self-test OK, version ")
    assert selftest.report(["the tree view was drawn blank (1 colours)"], "x", path, stream=None) == 1
    assert "FAILED" in path.read_text(encoding="utf-8") and "drawn blank" in path.read_text(encoding="utf-8")


def test_a_result_that_cannot_be_written_is_a_failure(tmp_path):
    """Catches: a build passing its self-test although the workflow could never read the result."""
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert selftest.report([], "x", blocker / "self-test.txt", stream=None) == 1


def test_a_game_that_cannot_start_fails_the_self_test_and_replaces_an_old_ok(monkeypatch):
    """Catches: a crash while building the world leaving the last run's 'OK' in place, or exiting 0."""
    result = df.self_test_file()
    selftest.report([], "old run", result, stream=None)

    def broken(offscreen):
        raise RuntimeError("no graphics")

    monkeypatch.setattr(entry, "make_app", broken)
    assert entry.main(["--self-test"]) == 1
    text = result.read_text(encoding="utf-8")
    assert "FAILED" in text and "no graphics" in text and "old run" not in text


def test_the_result_lives_in_the_data_folder():
    """Catches: the result (or the log) being written beside the program instead of the one data folder."""
    assert df.self_test_file().parent == df.data_folder() and df.log_file().parent == df.data_folder()


def _picture(colours):
    """A stand-in for the window: its drawn frame holds this many separate colour bands."""
    image = PNMImage(64, 64)
    for x in range(64):
        for y in range(64):
            image.setXel(x, y, (x * colours // 64) / 10, 0.5, 0.5)

    class Texture:
        def store(self, target):
            target.assign(image)
            return True

    window = SimpleNamespace(getScreenshot=lambda: Texture() if colours else None,
                             getGsg=lambda: SimpleNamespace(getDriverRenderer=lambda: "Stand-in"))
    return window


class StandInApp:
    def __init__(self, colours, switches=True):
        self.win, self.view, self.switches = _picture(colours), "map", switches
        self.pipe = SimpleNamespace(getType=lambda: SimpleNamespace(getName=lambda: "Pipe"))

    def set_view(self, view):
        self.view = view if self.switches else self.view

    def draw_frames(self):
        pass


def test_the_drawing_check_names_blank_unreadable_and_stuck_views():
    """Catches: a blank or unreadable frame, or a view switch that does nothing, passing the self-test."""
    problems, renderer = draw_check.check_app(StandInApp(8))
    assert problems == [] and renderer == "Stand-in"
    assert any("blank" in p for p in draw_check.check_app(StandInApp(1))[0])
    assert any("read back" in p for p in draw_check.check_app(StandInApp(0))[0])
    assert any("did not work" in p for p in draw_check.check_app(StandInApp(8, switches=False))[0])


# --- what the packaged app does differently -----------------------------------------------------------------------

def test_the_packaged_app_ignores_the_developers_data_folder_file(tmp_path):
    """Catches: the packaged app reading a settings file from beside itself."""
    (tmp_path / df.DATA_FILE).write_text(str(tmp_path / "elsewhere") + "\n")
    kept = dict(env={}, project=tmp_path, home=tmp_path, platform="darwin")
    assert df.data_folder(packaged=False, **kept) == (tmp_path / "elsewhere").resolve()
    assert df.data_folder(packaged=True, **kept) == tmp_path / "Library" / "Application Support" / "SpiritGuide"
    assert df.data_folder(packaged=True, **dict(kept, env={df.DATA_ENV: str(tmp_path / "chosen")})) == (tmp_path / "chosen").resolve()


def test_the_packaged_app_sends_its_output_to_the_log_and_a_source_run_does_not(tmp_path, monkeypatch):
    """Catches: a double-clicked app with no log (start-up failures invisible), or a source run losing its Terminal output."""
    log = tmp_path / "data" / "game.log"
    assert frozen.send_output_to_log(log) is None and not log.exists()
    monkeypatch.setattr(frozen.sys, "frozen", True, raising=False)
    monkeypatch.setattr(frozen.os, "dup2", lambda *a: None)   # leave the test run's own output alone
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    assert frozen.send_output_to_log(log) == log
    print("hello from the packaged app")
    sys.stdout.flush()
    assert "hello from the packaged app" in log.read_text(encoding="utf-8")


def test_only_the_drawing_code_loads_panda3d():
    """Catches: Panda3D (which the self-test and the packaged app's start-up lean on) leaking into the world model."""
    code = ("import pkgutil, sys, importlib, spirit_guide\n"
            "for m in pkgutil.iter_modules(spirit_guide.__path__):\n"
            "    importlib.import_module('spirit_guide.' + m.name)\n"
            "bad = [n for n in ('panda3d', 'direct') if n in sys.modules]\n"
            "print(bad); sys.exit(1 if bad else 0)\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT)
    assert done.returncode == 0, done.stdout + done.stderr


# --- licence collector -------------------------------------------------------------------------------------------------

@pytest.fixture
def notices():
    spec = importlib.util.spec_from_file_location("collect_notices", PROJECT / "build_tools" / "collect_notices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_licence_files_are_found_inside_the_dist_info_folder_only(notices):
    """Catches: a library's licence not travelling with the app, or an ordinary file taken for one."""
    assert notices.is_licence(("panda3d-1.10.16.dist-info", "LICENSE.txt"))
    assert notices.is_licence(("numpy-2.5.5.dist-info", "licenses", "numpy", "ma", "LICENSE"))
    assert not notices.is_licence(("panda3d", "core.so"))
    assert not notices.is_licence(("scipy-1.dist-info", "METADATA"))


def test_a_library_without_a_licence_file_stops_the_build(notices, tmp_path):
    """Catches: an app built and released without a library's notice."""
    class Entry(tuple):
        parts = ("lib-1.dist-info", "METADATA")

    fake = SimpleNamespace(files=[SimpleNamespace(parts=Entry.parts)], locate_file=lambda e: tmp_path)
    with pytest.raises(SystemExit, match="No licence file"):
        notices.collect(("lib",), str(tmp_path / "out"), lambda name: fake)


def test_the_real_libraries_each_carry_a_licence_file(notices, tmp_path):
    """Catches: the build failing on GitHub only because an installed library has no licence file where the collector looks."""
    counts = notices.collect(into=str(tmp_path / "out"))
    assert set(counts) == set(notices.PACKAGES) and all(counts.values())


# --- facts that must agree -------------------------------------------------------------------------------------------

def test_the_asset_names_agree_everywhere():
    """Catches: a build script, the workflow's attach and publish steps, or the README naming different files, so a
    release is never complete or the player is sent to a file that is not there."""
    for name in ASSETS:
        for place in ("README.md", ".github/workflows/release.yml", ".github/workflows/package.yml",
                      "build_mac.sh" if "mac" in name else "build_exe.ps1"):
            assert name in read(place), (name, place)
    publish = read(".github/workflows/release.yml").split("publish:")[1]
    for name in ASSETS:
        assert name in publish and name + ".sha256" in publish


def test_one_job_makes_the_draft_and_the_last_job_publishes_only_after_everything():
    """Catches: two drafts for one tag, or a release published after a failed build."""
    release, package = read(".github/workflows/release.yml"), read(".github/workflows/package.yml")
    assert release.count("gh release create") == 1 and "gh release create" not in package
    publish = release.split("  publish:")[1]
    assert re.search(r"needs: \[draft, build\]", publish) and not re.search(r"^\s+if:", publish.split("steps:")[0], re.M)
    assert "--draft=false" in publish and "gh release edit" in publish and "--draft=false" not in release.split("  publish:")[0]
    assert "package.yml" in release and "tag: ${{ github.ref_name }}" in release and "full_tests: true" in release


def test_the_built_app_is_self_tested_on_both_systems_before_it_is_attached():
    """Catches: a build attached to a release without its own self-test having run, or a platform without one."""
    package = read(".github/workflows/package.yml")
    for built in ("Spirit Guide.app/Contents/MacOS/Spirit Guide", "dist\\SpiritGuide-windows-x64.exe"):
        assert built in package and package.index(built) < package.index("gh release upload"), built
    assert package.count("--self-test") >= 2 and package.index("--self-test") < package.index("gh release upload")
    assert "uses: ./.github/actions/display" in package and "full_tests" in package
    assert "package.yml" in read(".github/workflows/tests.yml") and "dev-tests" in read(".github/workflows/tests.yml")


def test_a_failing_build_or_app_check_names_its_reason_on_both_systems():
    """Catches: a red build whose report says only 'exit code 1' (the first Mac run did)."""
    package = read(".github/workflows/package.yml")
    for log in ("build.log", "check.log"):
        assert package.count(f"--tail") >= 2 and f"{log}" in package
    for step in ("build_mac", "build_windows", "check_mac", "check_windows"):
        assert f"steps.{step}.conclusion == 'failure'" in package
    assert "| tee build.log" in package and package.count("tee build.log") == 2


def test_the_version_line_is_the_one_the_release_script_and_build_read():
    """Catches: a version line in a shape the release script, the spec or the workflow's tag check cannot read."""
    text = read("spirit_guide/__init__.py")
    assert len(re.findall(r'^__version__ = "\d+\.\d+\.\d+"$', text, re.M)) == 1
    assert 'r\'^__version__ = "(.+)"\'' in read("build_tools/spirit_guide.spec")
    newest = re.search(r"^## \[(\d+\.\d+\.\d+)\]", read("CHANGELOG.md"), re.M).group(1)
    as_numbers = lambda v: tuple(int(p) for p in v.split("."))
    assert as_numbers(newest) >= as_numbers(re.search(r'__version__ = "(.+)"', text).group(1))   # written first, then released


def test_the_pins_cover_every_library_and_build_tool():
    """Catches: an unpinned tool, so a build today and a build next year differ."""
    for name in ("requirements.txt", "requirements-build.txt"):
        for line in read(name).splitlines():
            if line.strip() and not line.startswith(("#", "-r")):
                assert re.fullmatch(r"[A-Za-z0-9_.-]+==[\w.]+", line.strip()), (name, line)


# --- what goes into the app (build_tools/binaries_check.py) ---------------------------------------------------------

@pytest.fixture
def checks():
    spec = importlib.util.spec_from_file_location("binaries_check", PROJECT / "build_tools" / "binaries_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_lipo(types):
    """A stand-in for `lipo -archs FILE`: ``types`` = {file name: CPU types, or None for 'not a Mac library'}."""
    def run(command, **kwargs):
        found = types[Path(command[-1]).name]
        return SimpleNamespace(returncode=1 if found is None else 0, stdout=" ".join(found or ()))
    return run


def test_files_without_arm64_code_are_taken_out_by_name_and_nothing_else(checks):
    """Catches: the Mac build refusing the whole app because of Intel-only files (libCg, the Rocket files), or a
    needed arm64 library being dropped with them."""
    entries = [("panda3d/libCg.dylib", "/w/libCg.dylib", "BINARY"), ("panda3d/libpanda.dylib", "/w/libpanda.dylib", "BINARY"),
               ("panda3d/rocket.so", "/w/rocket.so", "EXTENSION"), ("x/notes.txt", "/w/notes.txt", "DATA"),
               ("python", "/w/python", "BINARY")]
    run = fake_lipo({"libCg.dylib": ["x86_64", "i386"], "libpanda.dylib": ["x86_64", "arm64"], "rocket.so": ["x86_64"],
                     "python": None})
    kept, gone = checks.drop_without_arm64(entries, run)
    assert gone == ["libCg.dylib", "rocket.so"]
    assert [e[1] for e in kept] == ["/w/libpanda.dylib", "/w/notes.txt", "/w/python"]


def test_the_build_stops_with_the_files_name_if_one_without_arm64_code_would_stay(checks):
    """Catches: the filter and the final check agreeing by accident: the check must look again at what is kept."""
    entries = [("a", "/w/libOld.dylib", "BINARY")]
    calls = []

    def lying(command, **kwargs):   # says arm64 the first time, as a filter that missed it would
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="arm64" if len(calls) == 1 else "x86_64")

    with pytest.raises(SystemExit, match="libOld.dylib"):
        checks.drop_without_arm64(entries, lying)


def test_the_real_mac_wheel_loses_its_intel_only_files_and_keeps_the_core_libraries(checks):
    """Catches: the real list of Panda3D files (as installed here and on GitHub's Mac) not getting through the filter."""
    if sys.platform != "darwin" or checks.architectures(Path(sys.executable)) is None:
        pytest.skip("needs a Mac with lipo")
    import panda3d
    folder = Path(panda3d.__file__).parent
    names = ("libCg.dylib", "libp3rocket.1.10.dylib", "libpanda.1.10.dylib", "libpandagl.dylib", "libp3tinydisplay.dylib")
    entries = [(f"panda3d/{name}", str(folder / name), "BINARY") for name in names]   # lipo is slow: only the ones that matter
    kept, gone = checks.drop_without_arm64(entries)
    assert "libCg.dylib" in gone and "libp3rocket.1.10.dylib" in gone
    assert {"libpanda.1.10.dylib", "libpandagl.dylib", "libp3tinydisplay.dylib"} <= {Path(e[1]).name for e in kept}


def _cg_files(tmp_path, content=b"nvidia bytes"):
    import base64, hashlib
    dll = tmp_path / "cg.dll"
    dll.write_bytes(content)
    digest = base64.urlsafe_b64encode(hashlib.sha256(b"nvidia bytes").digest()).decode().rstrip("=")
    record = SimpleNamespace(name="cg.dll", hash=SimpleNamespace(mode="sha256", value=digest))
    return [("panda3d/cg.dll", str(dll), "BINARY")], lambda package: SimpleNamespace(files=[record])


def test_nvidias_runtime_is_bundled_only_if_it_is_byte_for_byte_the_wheels_file(checks, tmp_path):
    """Catches: cg.dll being changed (stripped, packed, edited) on its way into the app, which Nvidia's licence forbids."""
    entries, package = _cg_files(tmp_path)
    checks.require_unmodified(entries, "panda3d", package)
    entries, package = _cg_files(tmp_path, b"packed bytes")
    with pytest.raises(SystemExit, match="cg.dll was changed"):
        checks.require_unmodified(entries, "panda3d", package)
    with pytest.raises(SystemExit, match="not in panda3d's own file list"):
        checks.require_unmodified(entries, "panda3d", lambda package: SimpleNamespace(files=[]))


def test_the_notice_says_who_owns_cg_where_it_stays_and_on_what_condition():
    """Catches: shipping Nvidia's runtime without the condition and owner named, or the Mac app wrongly said to hold it."""
    text = read("notices/THIRD_PARTY_NOTICES.md")
    for needle in ("Nvidia", "unmodified", "Debian", "Windows", "Mac app"):
        assert needle in text, needle


def test_the_shared_workflow_sets_no_permissions_so_a_release_can_attach_files():
    """Catches: package.yml's own read-only permissions limiting the release run that calls it, so the files could not
    be attached (the v0.1.0 run built and tested both apps, then failed there; only a tag run shows it)."""
    assert not re.search(r"^permissions:", read(".github/workflows/package.yml"), re.M)
    assert re.search(r"^permissions:\n  contents: read", read(".github/workflows/tests.yml"), re.M)
    release = read(".github/workflows/release.yml")
    assert re.search(r"^permissions:\n  contents: write", release, re.M)
    assert re.search(r"build:\n(?:.*\n)*?    permissions:\n      contents: write", release)
