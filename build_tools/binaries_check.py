"""Checks on the files PyInstaller is about to put in the app (used by build_tools/spirit_guide.spec, which cannot
be tested by itself; the checks here are, with stand-ins).

* Mac (Apple chip): a library with no arm64 code cannot go in an arm64 app, and PyInstaller refuses the whole build
  if one is there. Panda3D's Mac wheel holds a few Intel-only files (the Cg shader library, the Rocket interface
  files); no arm64 part of any Panda3D library links them, so they are taken out after the analysis, by name, and
  the build stops with the name of any file that still has no arm64 code.
* Nvidia's Cg runtime (`cg*.dll` in the Windows wheel) may be passed on only if its binaries are unmodified
  (apart from compression; see notices/THIRD_PARTY_NOTICES.md). The build refuses to go on unless each such file it
  is about to bundle has exactly the bytes recorded for it in the installed Panda3D package (its wheel's RECORD).
"""
import base64
import hashlib
import importlib.metadata as metadata
import os
import subprocess

BINARY_KINDS = ("BINARY", "EXTENSION")
NVIDIA_PREFIXES = ("cg.dll", "cggl.dll", "cgd3d")   # lower case


def source_of(entry):
    """The file on disk of a PyInstaller binaries entry (destination, source, kind)."""
    return entry[1]


def is_binary(entry):
    return len(entry) > 2 and entry[2] in BINARY_KINDS


def architectures(path, run=subprocess.run):
    """The CPU types in a Mac library (``lipo -archs``), or None when it is not a Mac library at all."""
    try:
        done = run(["lipo", "-archs", str(path)], capture_output=True, text=True)
    except OSError as error:
        raise SystemExit(f"Cannot check the files' CPU types: {error}") from None
    return done.stdout.split() if done.returncode == 0 else None


def without_arm64(entries, run=subprocess.run):
    """The entries that are Mac libraries holding no arm64 code."""
    return [e for e in entries
            if is_binary(e) and (archs := architectures(source_of(e), run)) is not None and "arm64" not in archs]


def drop_without_arm64(entries, run=subprocess.run):
    """-> (entries that can go in an arm64 app, names of the ones taken out). Stops, naming it, on any left over."""
    entries = list(entries)
    gone = without_arm64(entries, run)
    kept = [e for e in entries if e not in gone]
    left = without_arm64(kept, run)
    if left:
        raise SystemExit("These files have no arm64 code and are still in the app: "
                         + ", ".join(os.path.basename(source_of(e)) for e in left))
    return kept, sorted(os.path.basename(source_of(e)) for e in gone)


def recorded_hash(package, name, distribution=metadata.distribution):
    """The sha256 (hex) the installed package's RECORD gives for its file called ``name``, or None."""
    for entry in distribution(package).files or ():
        if entry.name.lower() == name.lower() and entry.hash is not None and entry.hash.mode == "sha256":
            padded = entry.hash.value + "=" * (-len(entry.hash.value) % 4)
            return base64.urlsafe_b64decode(padded).hex()
    return None


def require_unmodified(entries, package="panda3d", distribution=metadata.distribution):
    """Stop, naming the file, unless every Nvidia Cg file about to be bundled is byte for byte the package's own."""
    for entry in entries:
        name = os.path.basename(source_of(entry))
        if not name.lower().startswith(NVIDIA_PREFIXES):
            continue
        wanted = recorded_hash(package, name, distribution)
        with open(source_of(entry), "rb") as file:
            actual = hashlib.sha256(file.read()).hexdigest()
        if wanted is None:
            raise SystemExit(f"{name} is going into the app but is not in {package}'s own file list, so it "
                             "cannot be shown to be Nvidia's unmodified file.")
        if actual != wanted:
            raise SystemExit(f"{name} was changed (its bytes differ from {package}'s); Nvidia's licence allows "
                             "passing it on only unmodified. Never strip or pack it.")
