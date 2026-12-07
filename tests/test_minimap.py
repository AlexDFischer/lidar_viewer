import math
import unittest

import numpy as np

from terrain.minimap import view_footprint
from terrain.native_viewer import Camera


class MinimapTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera({'bounds': [-500, -500, -50, 500, 500, 50]}, 1)

    def footprint(self):
        return np.asarray(view_footprint(self.camera.matrix(1), self.camera.extents))

    def test_fit_and_top_down_approach(self):
        full = self.footprint()
        np.testing.assert_allclose(full.min(axis=0), [-500, -500])
        np.testing.assert_allclose(full.max(axis=0), [500, 500])
        self.camera.fit(1, top=True)
        self.camera.position[:] = [130, -70, 100]
        closeup = self.footprint()
        np.testing.assert_allclose(closeup.min(axis=0), [-20, -220], atol=.001)
        np.testing.assert_allclose(closeup.max(axis=0), [280, 80], atol=.001)

    def test_horizontal_view_clips_to_tile_and_elevation(self):
        self.camera.yaw = -math.pi/2
        self.camera.pitch = 0
        self.camera.position[:] = [495, -100, 0]
        strip = self.footprint()
        np.testing.assert_allclose(strip.min(axis=0), [-105, -100 + self.camera.near], atol=.001)
        np.testing.assert_allclose(strip.max(axis=0), [500, 500], atol=.001)
        self.camera.position[2] = 110
        self.camera.pitch = -math.pi / 2
        self.assertEqual(self.footprint().size, 0)
