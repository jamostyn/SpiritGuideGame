"""The sun: a bright square in the sky and the direction the daylight comes from."""

import numpy as np
from panda3d.core import CardMaker, DirectionalLight, Point3

from .. import climate
from .. import config as cfg

SUN_DISTANCE_KM = 300.0  # inside the tree view's far limit, beyond everything else
SUN_RGB = (1.0, 0.96, 0.72)
SUN_STRENGTH = 0.80


def sun_vector(bearing_deg, height_deg):
    """Unit vector (east, north, up) pointing from the ground toward the sun."""
    bearing, height = np.radians(bearing_deg), np.radians(height_deg)
    return np.array([np.sin(bearing) * np.cos(height), np.cos(bearing) * np.cos(height), np.sin(height)])


class Sun:
    """Owns the sunlight and the visible sun, and moves both with the seasons."""

    def __init__(self, render):
        light = DirectionalLight("sun")
        light.setColor((SUN_STRENGTH, SUN_STRENGTH, SUN_STRENGTH * 0.94, 1))
        self.light = render.attachNewNode(light)
        render.setLight(self.light)

        half = SUN_DISTANCE_KM * np.tan(np.radians(cfg.SUN_ANGULAR_SIZE_DEG / 2))
        card = CardMaker("sun")
        card.setFrame(-half, half, -half, half)
        self.disc = render.attachNewNode(card.generate())
        self.disc.setBillboardPointEye()  # always square-on to the viewer
        self.disc.setColor(*SUN_RGB, 1)
        self.disc.setLightOff()
        self.disc.setFogOff()
        # Drawn first and without depth, so hills, trees and clouds all pass in front of it.
        self.disc.setBin("background", 0)
        self.disc.setDepthWrite(False)
        self.disc.setDepthTest(False)
        self.toward_sun = np.array([0.0, 0.0, 1.0])

    def set_day(self, day_of_year):
        """Put the sun where it stands at mid-morning on this day of the year, and aim the daylight to match."""
        self.toward_sun = sun_vector(*climate.sun_direction(day_of_year, cfg.SUN_HOUR))
        self.light.setPos(0, 0, 0)
        self.light.lookAt(Point3(*(-self.toward_sun)))  # light travels away from the sun

    def stand_over(self, eye):
        """Place the visible sun in its direction as seen from this viewpoint (screen units)."""
        self.disc.setPos(*(np.asarray(eye) + SUN_DISTANCE_KM * self.toward_sun))
