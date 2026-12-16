"""Which of Panda3D's data files go into the app. Used by `spirit_guide.spec`; tested in `tests/test_packaging.py`.

Panda3D's package holds a `models/` folder (sample models, the old Computer Modern fonts, GUI sounds and icons,
a panda and a teapot) whose files carry no licence text of their own. The game uses none of them: it draws its own
meshes, its text uses the font built into Panda3D's core library, and the click sounds that would load from
`models/audio` are switched off by default. `tests/test_packaging.py` runs the game's own self-test with no model
folder at all. So the folder is left out, and nothing needs a licence record for it.
"""
LEFT_OUT_FOLDERS = ("panda3d/models",)


def _inside(path, folder):
    """Is `path` (a file, or a folder) in or at `folder`, counted from any point of the path?"""
    return f"/{folder}/" in "/" + path.replace("\\", "/").strip("/") + "/"


def wanted_data(entry):
    """False for a (source, destination) data entry that belongs to a left-out folder of Panda3D's package."""
    return not any(_inside(part, folder) for part in entry[:2] for folder in LEFT_OUT_FOLDERS)
