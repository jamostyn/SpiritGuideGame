# Third-party notices

Spirit Guide is built from software that other people made and gave away. Their licences allow this
game to be given away with them; each asks that its notice travels with the game, and this folder is
that notice. In the downloaded Mac app it is inside the app's Resources folder; in the Windows
program it is unpacked next to the program's files while it runs; on GitHub it is the `notices`
folder of the repository, and the same texts are in every release.

## Libraries inside the app

The full licence texts, copied from the packages the app was built with, are in `libraries/<package>/`. The texts
for FreeType, HarfBuzz and libpng (built into Panda3D's core library, which has no text of its own for them) are kept
in the project (`build_tools/third_party_texts/`, each file says where it came from) and copied to
`libraries/panda3d-thirdparty/`; Python's text is copied from the building machine's Python to `libraries/Python/`.
The build stops if either is missing.

| Library | Used for | Licence |
|---|---|---|
| Panda3D 1.10 (panda3d) | drawing the game and its window | Modified BSD (3-clause), Copyright (c) 2008 Carnegie Mellon University; text in `libraries/panda3d/` |
| NumPy | the world's numbers | BSD 3-Clause, with a few parts under other permissive licences; all listed in `libraries/numpy/` |
| SciPy | smoothing and nearest-place searches in the world | BSD 3-Clause, with the libraries its package carries (for example OpenBLAS, and the GCC runtime under its runtime exception) listed in `libraries/scipy/` |
| FreeType (inside Panda3D) | drawing text | FreeType License: "Portions of this software are copyright © The FreeType Project (www.freetype.org). All rights reserved." Text in `libraries/panda3d-thirdparty/` |
| HarfBuzz, libpng (inside Panda3D) | text shaping, pictures | MIT-style ("Old MIT") licence and the PNG Reference Library License; texts in `libraries/panda3d-thirdparty/` |
| Perspective Sans (inside Panda3D) | the game's on-screen text (Panda3D's built-in font) | Made by Daniel Midgley (2000). Panda3D's package carries no licence text for it, so none is shipped here. Terms confirmed 2026-12-14 (compliance check R105): free for any purpose per Font Squirrel's listing, so it ships unchanged with this credit; the author's own words were not found |
| Python | the language the game is written in | Python Software Foundation Licence; text in `libraries/Python/`. On Windows the program also carries Microsoft's Visual C++ runtime files, which Microsoft allows to be passed on |
| PyInstaller | packaging the game into one program | GPL 2 with an exception that lets the programs it makes be given away under any terms |

Panda3D's package also holds libraries for sound, video, other model-file formats, physics and
Nvidia's Cg shader tools, and a `models` folder of samples (a panda, a teapot, old Computer Modern fonts, GUI sounds and
icons) with no licence text of its own. The game uses none of them (its own self-test passes with no model folder at
all), and the build leaves them out
(`build_tools/spirit_guide.spec`), with one exception, on Windows only:

- **Nvidia Cg runtime (`cg.dll`, in the Windows program only).** Panda3D's Windows core libraries are linked to
  it, so it stays. It belongs to Nvidia Corporation, not to this game or to Panda3D, and is under Nvidia's own
  Cg Toolkit licence. That licence's text was not read here; according to Debian's quotation of the Cg 3.1.0013
  licence, the runtime may be passed on with an application provided its binaries are unmodified (apart from
  compression). So the build never strips, packs or edits it, and refuses to build unless the bundled file is
  byte for byte the one in the Panda3D package (`build_tools/binaries_check.py`).
- **The Mac app does not hold it.** The Mac Cg library has no Apple-chip code, no Apple-chip part of Panda3D uses
  it, and the build takes it out (and the other Intel-only files) from the Mac app.

## The game itself

The game's own code is the project's and has no licence granting others rights to copy it. When one is chosen, a
file named `LICENSE` in the project folder is all that is needed: the build puts it inside the app beside this
notice, and this paragraph is then rewritten (a test checks the two agree).
