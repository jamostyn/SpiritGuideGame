"""Opens one offscreen Panda3D buffer and says which graphics driver drew it. Exits 1 if the machine cannot
(the workflow then switches Panda3D to its built-in software renderer; see .github/actions/display)."""
from panda3d.core import loadPrcFileData

loadPrcFileData("", "window-type offscreen")
from direct.showbase.ShowBase import ShowBase

base = ShowBase()
print("display ok:", base.win.getGsg().getDriverRenderer())
base.destroy()
