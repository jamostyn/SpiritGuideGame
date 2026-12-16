"""Copy the licence files of the libraries the game is built with into notices/libraries/, so the build
puts them inside the app (build_tools/spirit_guide.spec). The licences change with the library version, so they
are read from the installed packages on the building machine, never typed here. Fails when a library has no
licence file (an app that cannot carry the notice is not built).

Usage (from the project folder, before PyInstaller):  python build_tools/collect_notices.py
(Same job and shape as Gaze Items' build/collect_notices.py.)
"""
import importlib.metadata as metadata
import os
import shutil
import sys
import sysconfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARIES = os.path.join(ROOT, "notices", "libraries")
PACKAGES = ("panda3d", "numpy", "scipy")
NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")
# Texts of the libraries built into Panda3D's core library, kept in the project (each file says where it came from).
THIRD_PARTY = os.path.join(ROOT, "build_tools", "third_party_texts")
THIRD_PARTY_FOLDER = "panda3d-thirdparty"


def is_licence(parts) -> bool:
    """A file inside the package's .dist-info folder that holds a licence text."""
    return (len(parts) > 1 and parts[0].endswith(".dist-info")
            and (parts[1] == "licenses" or parts[-1].upper().startswith(NAMES)))


def collect(packages=PACKAGES, into=LIBRARIES, distribution=metadata.distribution) -> dict:
    """-> {package: number of licence files copied}. Raises SystemExit on a package with none."""
    if os.path.isdir(into):
        shutil.rmtree(into)
    counts = {}
    for name in packages:
        found = distribution(name)
        copied = 0
        for entry in found.files or ():
            if not is_licence(entry.parts):
                continue
            target = os.path.join(into, name, *entry.parts[1:])
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(found.locate_file(entry), target)
            copied += 1
        if not copied:
            raise SystemExit(f"No licence file found in the installed package {name}.")
        counts[name] = copied
    return counts


def python_text():
    """Python's own licence file: in the library folder, or in the install folder (Windows). None if neither has it."""
    for folder in (sysconfig.get_paths()["stdlib"], sys.base_prefix):
        path = os.path.join(folder, "LICENSE.txt")
        if os.path.isfile(path):
            return path
    return None


def collect_extras(into=LIBRARIES, python=python_text, texts=THIRD_PARTY) -> dict:
    """Python's licence and the texts for what is built into Panda3D, copied beside the packages' own.
    -> {name: number of files}. Raises SystemExit when one is missing (an app without the notice is not built)."""
    source = python()
    if not source:
        raise SystemExit("Python's licence file (LICENSE.txt) was not found in this Python's library or install folder.")
    wanted = sorted(n for n in os.listdir(texts) if n.endswith(".txt")) if os.path.isdir(texts) else []
    if not wanted:
        raise SystemExit(f"The licence texts for the libraries inside Panda3D are missing from {texts}.")
    os.makedirs(os.path.join(into, "Python"), exist_ok=True)
    shutil.copyfile(source, os.path.join(into, "Python", "LICENSE.txt"))
    os.makedirs(os.path.join(into, THIRD_PARTY_FOLDER), exist_ok=True)
    for name in wanted:
        shutil.copyfile(os.path.join(texts, name), os.path.join(into, THIRD_PARTY_FOLDER, name))
    return {"Python": 1, THIRD_PARTY_FOLDER: len(wanted)}


def main() -> int:
    counts = collect()
    counts.update(collect_extras())
    for name, count in counts.items():
        print(f"{name}: {count} licence files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
