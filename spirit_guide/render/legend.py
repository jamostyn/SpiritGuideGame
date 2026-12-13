"""On-screen key listing every biome and its overlay colour."""

from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText
from panda3d.core import TextNode

from ..biomes import BIOMES
from .layout import LEGEND_ROW_HEIGHT as ROW_HEIGHT, LEGEND_SWATCH as SWATCH, LEGEND_TEXT_LEFT, LEGEND_TEXT_SCALE as TEXT_SCALE
from .layout import LEGEND_WIDTH, legend_drop, legend_height  # the sizes live in layout.py, which also checks the legend against the rest of the screen
from .. import config as cfg


def build_legend(base):
    """A hidden panel listing BIOMES; call .show() / .hide() on the result."""
    height = legend_height()
    panel = DirectFrame(
        parent=base.a2dTopLeft,
        frameColor=(0, 0, 0, 0.55),
        frameSize=(0, LEGEND_WIDTH, -height, 0),
        pos=(cfg.SCREEN_MARGIN, 0, -legend_drop()),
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
            text=biome.name, parent=panel, pos=(LEGEND_TEXT_LEFT, z), scale=TEXT_SCALE,
            fg=(1, 1, 1, 1), align=TextNode.ALeft,
        )
    panel.hide()
    return panel
