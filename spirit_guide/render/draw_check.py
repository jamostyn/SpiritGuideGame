"""The drawing part of `--self-test`: does the game draw both of its views, offscreen, and switch between them?

Takes a running offscreen `IslandApp` and returns what is wrong; building the world and reporting the result are
`__main__.py` and `selftest.py`. Pictures are judged by how many different colours they hold, never by brightness:
GitHub's machines draw with the software renderer, which lights the scene dimmer than a graphics card.
"""

from panda3d.core import PNMImage

from .app import MAP_VIEW, TREE_VIEW

SAMPLE_STEP_PX = 16  # look at every 16th pixel in each direction
MIN_SHADES = 4  # a drawn view has sky or sea, ground, a button and its text; a blank frame has one


def shades_in(app):
    """How many different colours (rounded to a tenth of each channel) the last frame holds, or None if it could
    not be read back."""
    texture = app.win.getScreenshot()
    image = PNMImage()
    if texture is None or not texture.store(image):
        return None
    return len({
        tuple(round(channel, 1) for channel in image.getXel(x, y))
        for x in range(0, image.getXSize(), SAMPLE_STEP_PX)
        for y in range(0, image.getYSize(), SAMPLE_STEP_PX)
    })


def check_app(app):
    """Draw a few frames in each view, map -> tree -> map. -> (problems, name of the renderer that drew)."""
    problems = []
    renderer = (str(app.win.getGsg().getDriverRenderer()) if app.win is not None else "") or app.pipe.getType().getName()
    for view in (MAP_VIEW, TREE_VIEW, MAP_VIEW):
        app.set_view(view)
        app.draw_frames()
        if app.view != view:
            problems.append(f"switching to the {view} view did not work (still on {app.view})")
            continue
        shades = shades_in(app)
        if shades is None:
            problems.append(f"the {view} view: the drawn frame could not be read back")
        elif shades < MIN_SHADES:
            problems.append(f"the {view} view was drawn blank ({shades} colours)")
    return problems, renderer
