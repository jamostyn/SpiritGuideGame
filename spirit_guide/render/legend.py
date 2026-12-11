"""On-screen key listing every biome and its overlay colour."""

from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import TextNode

from ..biomes import BIOMES

ROW_HEIGHT = 0.062  # Screen units; fits all biomes down the left edge.
SWATCH = 0.022  # Half-size of each colour square.
TEXT_SCALE = 0.042


def build_legend(base):
    """A hidden panel listing BIOMES; call .show() / .hide() on the result."""
    height = ROW_HEIGHT * (len(BIOMES) + 0.6)
    panel = DirectFrame(
        parent=base.a2dTopLeft,
        frameColor=(0, 0, 0, 0.55),
        frameSize=(0, 0.74, -height, 0),
        pos=(0.03, 0, -0.03),
    )
    for row, biome in enumerate(BIOMES):
        z = -ROW_HEIGHT * (row + 0.8)
        red, green, blue = (channel / 255.0 for channel in biome.overlay_rgb)
        DirectFrame(
            parent=panel,
            frameColor=(red, green, blue, 1),
            frameSize=(-SWATCH, SWATCH, -SWATCH, SWATCH),
            pos=(0.05, 0, z + 0.012),
        )
        OnscreenText(
            text=biome.name, parent=panel, pos=(0.095, z), scale=TEXT_SCALE,
            fg=(1, 1, 1, 1), align=TextNode.ALeft,
        )
    panel.hide()
    return panel
