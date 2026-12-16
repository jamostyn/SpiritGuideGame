# The recipe for the packaged game (PyInstaller). The build scripts run it from the project folder:
#     python -m PyInstaller --noconfirm --clean build_tools/spirit_guide.spec
# It makes  dist/Spirit Guide.app  on a Mac (Apple chip) and  dist/SpiritGuide.exe  (one file) on Windows.
#
# The game needs Panda3D's display plugins (the OpenGL one and the software one that GitHub's machines
# fall back to) and its config files; PyInstaller cannot see plugins that are loaded by name, so the
# whole panda3d package is collected here and then the parts the game never uses are left out: audio,
# video and model-file readers, physics, vision and the Cg shader tools, and Panda3D's models/ folder (samples, old fonts, GUI sounds; build_tools/bundle_parts.py). That keeps the app smaller and
# keeps those libraries (some under licences with extra conditions) out of what is given away.
# A left-out file that a kept one is linked to (the Windows Cg runtime) is added back by PyInstaller itself; on
# the Mac the Intel-only files it would add back (Cg, Rocket) are taken out again, see build_tools/binaries_check.py. If a part left out turns out to be needed, the built app's --self-test fails and says so.
#
# The licence texts of the libraries (notices/libraries/) are collected first by
# build_tools/collect_notices.py; they go inside the app together with notices/THIRD_PARTY_NOTICES.md.
import os
import re
import sys

from PyInstaller.utils.hooks import collect_all

ROOT = os.path.dirname(SPECPATH)
NOTICES = os.path.join(ROOT, "notices")
if not os.path.isdir(os.path.join(NOTICES, "libraries")):
    raise SystemExit("The libraries' licence files are missing. Run:  python build_tools/collect_notices.py")
with open(os.path.join(ROOT, "spirit_guide", "__init__.py"), encoding="utf-8") as f:
    VERSION = re.search(r'^__version__ = "(.+)"', f.read(), re.M).group(1)

# The game's own licence, once there is one: a file named LICENSE in the project folder goes in beside the notices.
own_licence = [(os.path.join(ROOT, "LICENSE"), "notices")] if os.path.isfile(os.path.join(ROOT, "LICENSE")) else []

# File-name starts (lower case) of what the game never uses. PyInstaller adds back anything a kept file
# really links to, so a name listed here that is needed is not lost silently: the self-test would say.
LEFT_OUT = (
    "libp3ffmpeg", "libp3openal_audio", "openal", "libcg", "cg.dll", "cggl.dll", "cgd3d",
    "libopencv", "opencv_", "libp3vision", "libp3vrpn", "libp3rocket", "librocket", "rocket",
    "libpandabullet", "libpandaode", "libpandaai", "libp3assimp", "libp3ptloader",
    "bullet.", "ode.", "ai.", "rocket.", "vision.", "vrpn.",
)


def wanted(entry):
    return not os.path.basename(entry[0]).lower().startswith(LEFT_OUT)


sys.path.insert(0, SPECPATH)
import bundle_parts

datas, binaries, hiddenimports = [], [], []
for package in ("panda3d", "direct"):
    more_datas, more_binaries, more_imports = collect_all(package)
    datas += [d for d in more_datas if bundle_parts.wanted_data(d)]
    binaries += [b for b in more_binaries if wanted(b)]
    hiddenimports += more_imports

analysis = Analysis(
    [os.path.join(ROOT, "run.py")],
    pathex=[ROOT],
    datas=datas + [(NOTICES, "notices")] + own_licence,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "pytest", "_pytest", "pip", "setuptools", "pkg_resources"],
)
import binaries_check

if sys.platform == "darwin":    # Panda3D's Mac wheel has Intel-only files; the arm64 app neither can nor does use them
    analysis.binaries, taken_out = binaries_check.drop_without_arm64(analysis.binaries)
    print("Left out of the Mac app (no arm64 code):", ", ".join(taken_out) or "nothing")
binaries_check.require_unmodified(analysis.binaries)   # Nvidia's Cg runtime (Windows) goes in exactly as the wheel has it

archive = PYZ(analysis.pure)

if sys.platform == "win32":     # one file, double-click
    EXE(archive, analysis.scripts, analysis.binaries, analysis.datas, [], name="SpiritGuide",
        console=False, upx=False, strip=False)   # never packed or stripped: Nvidia's cg.dll must stay unmodified
else:                           # macOS: a normal app
    program = EXE(archive, analysis.scripts, [], exclude_binaries=True, name="Spirit Guide",
                  console=False, upx=False, strip=False, target_arch="arm64")
    folder = COLLECT(program, analysis.binaries, analysis.datas, upx=False, name="Spirit Guide")
    BUNDLE(folder, name="Spirit Guide.app", bundle_identifier="local.spiritguide.game",
           info_plist={"CFBundleShortVersionString": VERSION, "CFBundleVersion": VERSION,
                       "NSHighResolutionCapable": True})
