"""The packaged app's own parts (no window): the self-test's report and failure handling, what the packaged app
does differently, the licence collector, and the facts the build scripts, workflows and README must agree on."""

import importlib.util
import os
import re
import shutil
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
    blocker = tmp_path / "file"   # a result that cannot be written is a failure too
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


def test_pythons_licence_and_the_texts_for_what_is_inside_panda3d_are_collected(notices, tmp_path):
    """Catches: the app shipping without Python's licence text (PyInstaller does not copy it) or without the
    FreeType / HarfBuzz / libpng texts that Panda3D's core library needs."""
    counts = notices.collect_extras(str(tmp_path / "out"))
    assert counts["Python"] == 1 and counts["panda3d-thirdparty"] >= 3
    folder = tmp_path / "out" / "panda3d-thirdparty"
    assert "The FreeType Project" in (folder / "freetype.txt").read_text(encoding="utf-8")
    assert "Old MIT" in (folder / "harfbuzz.txt").read_text(encoding="utf-8")
    assert "PNG Reference Library License" in (folder / "libpng.txt").read_text(encoding="utf-8")
    assert "PYTHON SOFTWARE FOUNDATION" in (tmp_path / "out" / "Python" / "LICENSE.txt").read_text(encoding="utf-8").upper()


def test_a_build_with_no_python_licence_or_no_third_party_texts_stops(notices, tmp_path):
    """Catches: an app built without a notice it must carry."""
    with pytest.raises(SystemExit, match="Python's licence"):
        notices.collect_extras(str(tmp_path / "a"), python=lambda: None)
    with pytest.raises(SystemExit, match="inside Panda3D"):
        notices.collect_extras(str(tmp_path / "b"), texts=str(tmp_path / "none"))


def test_both_build_scripts_run_the_licence_collector():
    """Catches: the build scripts not running the collector (the texts never reaching the app)."""
    for name in ("build_mac.sh", "build_exe.ps1"):
        assert "collect_notices.py" in read(name)


# --- Panda3D's models/ folder -------------------------------------------------------------------------------------

@pytest.fixture
def parts():
    spec = importlib.util.spec_from_file_location("bundle_parts", PROJECT / "build_tools" / "bundle_parts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pandas_models_folder_is_left_out_and_the_rest_of_the_package_stays(parts):
    """Catches: unlicensed sample files shipping again, or the leaving-out also dropping Panda3D's config or plugins."""
    site = "/x/site-packages/panda3d/"
    for name in ("models/cmss12.egg.pz", "models/maps/grid.rgb", "models/audio/sfx/GUI_click.wav"):
        assert not parts.wanted_data((site + name, "panda3d/" + name.rsplit("/", 1)[0]))
    assert not parts.wanted_data(("C:\\x\\panda3d\\models\\box.egg.pz", "panda3d\\models"))
    for name, folder in (("etc/Config.prc", "panda3d/etc"), ("libp3tinydisplay.dylib", "panda3d")):
        assert parts.wanted_data((site + name, folder))
    assert parts.wanted_data(("/x/site-packages/direct/gui/DirectButton.py", "direct/gui"))
    assert "bundle_parts.wanted_data" in read("build_tools/spirit_guide.spec")


def test_nothing_of_the_game_loads_from_pandas_models_folder():
    """Catches: a later change using a model, font or sound from Panda3D's models folder, which the app no longer holds."""
    import re
    pattern = re.compile(r"loadModel|loadFont|loadSfx|loadMusic|loadTexture|OnscreenImage|OnscreenGeom|DirectDialog|DirectRadio|"
                         r"cmss12|cmr12|cmtt12|\.egg|\.bam|models/")
    hits = [str(f.relative_to(PROJECT)) for f in (PROJECT / "spirit_guide").rglob("*.py") if pattern.search(f.read_text(encoding="utf-8"))]
    assert hits == [], f"{hits} load files; if they come from Panda3D's models folder, put the file in the project and record its licence"


# --- the notices and the game's own licence -----------------------------------------------------------------------

def test_the_notices_name_what_is_built_into_panda3d_and_where_its_texts_are():
    """Catches: FreeType, HarfBuzz, libpng and the built-in font shipping without their notice, or Python's text unmentioned."""
    text = read("notices/THIRD_PARTY_NOTICES.md")
    assert "Portions of this software are copyright © The FreeType Project (www.freetype.org). All rights reserved." in text
    for needle in ("FreeType (inside Panda3D)", "HarfBuzz, libpng (inside Panda3D)", "libraries/panda3d-thirdparty/",
                   "libraries/Python/", "Perspective Sans", "models"):
        assert needle in text, needle


def test_adding_a_licence_file_is_all_it_takes_to_give_the_game_one():
    """Catches: the notice still saying the game has no licence once a LICENSE file exists (or the reverse), or the
    build not carrying that file into the app."""
    text = read("notices/THIRD_PARTY_NOTICES.md")
    says_none = "has no licence" in text
    assert says_none == (not (PROJECT / "LICENSE").exists()), "LICENSE and the sentence in the notices disagree"
    assert '"LICENSE"' in read("build_tools/spirit_guide.spec")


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
    assert "package.yml" in release and "tag: ${{ github.ref_name }}" in release and "build: true" in release


def test_the_built_app_is_self_tested_on_both_systems_before_it_is_attached():
    """Catches: a build attached to a release without its own self-test having run, or a platform without one."""
    package = read(".github/workflows/package.yml")
    for built in ("Spirit Guide.app/Contents/MacOS/Spirit Guide", "dist\\SpiritGuide-windows-x64.exe"):
        assert built in package and package.index(built) < package.index("gh release upload"), built
    assert package.count("--self-test") >= 2 and package.index("--self-test") < package.index("gh release upload")
    assert "uses: ./.github/actions/display" in package and "inputs.build" in package


def test_a_test_push_only_tests_and_a_release_skips_tests_dev_tests_already_passed():
    """Catches: dev-tests building the app again on every push (the push took 9.6 min), or a release re-running tests on
    files dev-tests already passed (or skipping them on files it did not)."""
    tests_yml, release = read(".github/workflows/tests.yml"), read(".github/workflows/release.yml")
    assert "run_tests: true" in tests_yml and "build: false" in tests_yml and "dev-tests" in tests_yml
    assert "norm HEAD" in release and "fetch-depth: 0" in release and "status=success" in release and "needs: [draft, tested]" in release
    assert "run_tests: ${{ needs.tested.outputs.skip != 'true' }}" in release


@pytest.mark.skipif(sys.platform == "win32" or not (shutil.which("bash") and shutil.which("git")),
                    reason="the release workflow runs this script on Linux; needs bash and git (Windows has no usable bash)")
def test_a_release_skips_testing_only_for_files_dev_tests_passed_apart_from_the_version_line(tmp_path):
    """Catches: the skip never matching (the release writes its own version into spirit_guide/__init__.py, so a plain
    tree hash always differed), or matching when any other file differs. Runs the workflow's own comparison on made-up
    commits."""
    function = re.search(r"^ +(norm\(\) \{.*?^ +\})$", read(".github/workflows/release.yml"), re.M | re.S).group(1)
    folder = str(tmp_path)

    def git(*args, **options):
        return subprocess.run(["git", "--git-dir", folder, "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                              check=True, capture_output=True, text=True, **options).stdout.strip()

    def commit(version, other):   # a bare repository: the commit is built from blobs and trees
        def blob(text):
            return git("hash-object", "-w", "--stdin", input=text)
        package = git("mktree", input=f"100644 blob {blob(chr(95) * 2 + 'version' + chr(95) * 2 + ' = ' + chr(34) + version + chr(34) + chr(10))}\t__init__.py\n")
        top = git("mktree", input=f"100644 blob {blob(other)}\tother.py\n040000 tree {package}\tspirit_guide\n")
        return git("commit-tree", top, "-m", "c")

    git("init", "-q", "--bare", "--template=")
    tested, released, changed = commit("0.1.1", "a"), commit("0.1.2", "a"), commit("0.1.2", "b")

    def norm(commit_id):
        return subprocess.run(["bash", "-c", function + f"\nnorm {commit_id}"], env={**os.environ, "GIT_DIR": folder},
                              check=True, capture_output=True, text=True).stdout
    assert norm(tested) == norm(released)
    assert norm(released) != norm(changed)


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


@pytest.mark.slow
def test_the_real_mac_wheel_loses_its_intel_only_files_and_keeps_the_core_libraries(checks):
    """Catches: the real list of Panda3D files (as installed here and on GitHub's Mac) not getting through the filter."""
    if sys.platform != "darwin" or checks.architectures(Path(sys.executable)) is None:
        pytest.skip("needs a Mac with lipo")
    import panda3d
    folder = Path(panda3d.__file__).parent
    names = ("libCg.dylib", "libp3rocket.1.10.dylib", "libpanda.1.10.dylib")
    entries = [(f"panda3d/{name}", str(folder / name), "BINARY") for name in names]   # lipo is slow: only the ones that matter
    kept, gone = checks.drop_without_arm64(entries)
    assert "libCg.dylib" in gone and "libp3rocket.1.10.dylib" in gone
    assert "libpanda.1.10.dylib" in {Path(e[1]).name for e in kept}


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
