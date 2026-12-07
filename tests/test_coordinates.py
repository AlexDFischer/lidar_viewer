from pathlib import Path
import tempfile
import unittest

import numpy as np

from terrain.coordinates import PointPicker, parse_wgs84
from terrain.full_resolution import VERTEX
from terrain.point_scan import load_center_scan
from terrain.spatial_tiles import Blocks


class PointPickerTests(unittest.TestCase):
    def test_hover_ignores_the_corner_of_a_circular_point(self):
        points = np.zeros(2, dtype=VERTEX)
        points['xyz'] = [(0, 0, .4), (.024, .024, -.4)]
        blocks = Blocks(np.array([0, len(points)]),
                        points['xyz'].min(axis=0)[None], points['xyz'].max(axis=0)[None])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            picker = PointPicker(path, {'count': len(points)}, blocks, [0])
            matrix = np.eye(4, dtype=np.float32)
            np.testing.assert_array_equal(picker.pick(matrix, (100, 100), (50, 50), set(), 3),
                                          points['xyz'][0])
            np.testing.assert_array_equal(picker.pick(matrix, (100, 100), (50, 50), set(), 4),
                                          points['xyz'][1])

    def test_wgs84_input(self):
        for text in ('32.125, -104.25', '32.125° -104.25°'):
            self.assertEqual(parse_wgs84(text), (-104.25, 32.125))
        for text in ('', '32', '0, 0, 1', '105, 45', '32, -181', 'nan, 0'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_wgs84(text)

    def test_nearest_horizontal_return_uses_blocks_and_ignores_elevation(self):
        points = np.zeros(4, dtype=VERTEX)
        points['xyz'] = [(-40, -20, 0), (-30, -10, 0), (1, 0, 100), (0, 1.25, 0)]
        groups = points['xyz'].reshape(2, 2, 3)
        blocks = Blocks(np.array([0, 2, 4]), groups.min(axis=1), groups.max(axis=1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            picker = PointPicker(path, {'count': len(points)}, blocks, [0])
            for xy, index in [((0, 0), 2), ((-35, -19), 0), ((0, 1), 3)]:
                np.testing.assert_array_equal(picker.nearest_xy(xy), points['xyz'][index])

    def test_frontmost_hover_and_nearest_center_with_hidden_classes(self):
        points = np.zeros(5, dtype=VERTEX)
        points['xyz'] = [(0, 0, .3), (.006, 0, -.3), (.1, 0, 0),
                         (0, 0, -1.1), (.75, .75, .25)]
        points['classification'] = [1, 2, 1, 2, 255]
        camera = np.eye(4, dtype=np.float32)
        blocks = Blocks(np.array([0, len(points)]),
                        points['xyz'].min(axis=0)[None], points['xyz'].max(axis=0)[None])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            picker = PointPicker(path, {'count': len(points)}, blocks, [1, 2, 255])
            def pick(pixel=(50, 50), hidden=frozenset(), center=False):
                return picker.pick(camera, (100, 100), pixel, hidden, 1, center)
            np.testing.assert_allclose(pick(), points['xyz'][1])
            np.testing.assert_allclose(pick(center=True), points['xyz'][0])
            np.testing.assert_allclose(pick(hidden={2}), points['xyz'][0])
            np.testing.assert_allclose(pick(pixel=(53, 51), center=True), points['xyz'][2])
            # The nearer point in screen space wins over the frontmost point in a gap.
            np.testing.assert_allclose(pick(pixel=(53, 50)), points['xyz'][2])
            np.testing.assert_allclose(pick(pixel=(5, 5)), points['xyz'][0])
            # When the closest class is hidden, the closest remaining class wins.
            np.testing.assert_allclose(pick(pixel=(87, 14), hidden={255}), points['xyz'][2])
            self.assertIsNone(pick(hidden={1, 2, 255}, center=True))
            self.assertEqual(picker.select(camera, (100, 100), (50, 50), set(), 10), 0)
            self.assertEqual(picker.select(camera, (100, 100), (50, 50), {1}, 10), 1)
            self.assertIsNone(picker.select(camera, (100, 100), (43, 43), set(), 9))
            self.assertEqual(picker.select(camera, (100, 100), (43, 43), set(), 10), 0)

    def test_perspective_picker_uses_depth_and_excludes_points_behind_camera(self):
        from terrain.native_viewer import Camera

        points = np.zeros(3, dtype=VERTEX)
        # Both first returns project to the same cursor. The last is behind the eye.
        points['xyz'] = [(15, 0, 0), (7.5, 0, 50), (-3, 0, 120)]
        camera = Camera({'bounds': [-50, -50, 0, 50, 50, 120]}, 1)
        camera.fit(1, top=True)
        camera.position[:] = [0, 0, 100]
        blocks = Blocks(np.array([0, len(points)]),
                        points['xyz'].min(axis=0)[None], points['xyz'].max(axis=0)[None])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            picker = PointPicker(path, {'count': len(points)}, blocks, [0])
            picked = picker.pick(camera.matrix(1), (200, 200), (115, 100), set(), 1)
            np.testing.assert_allclose(picked, points['xyz'][1])
            self.assertEqual(picker.select(camera.matrix(1), (200, 200), (115, 100), set(), 10), 1)

    def test_center_prefers_nearest_vantage_within_circle(self):
        from terrain.native_viewer import Camera

        camera = Camera({'bounds': [-50, -50, 0, 50, 50, 120]}, 1)
        camera.fit(1, top=True)
        camera.position[:] = [0, 0, 100]
        points = np.zeros(6, dtype=VERTEX)
        points['xyz'] = [(0, 0, 0), (4, 0, 50), (2.4, 2.4, 70),
                         (8.9, 0, 60), (0, 0, 120), (0, 0, 50.01)]
        points['classification'] = [1, 2, 2, 2, 1, 3]
        groups = points['xyz'].reshape(3, 2, 3)
        blocks = Blocks(np.array([0, 2, 4, 6]), groups.min(axis=1), groups.max(axis=1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            picker = PointPicker(path, {'count': len(points)}, blocks, [1, 2, 3])

            def center(radius, hidden):
                return picker.pick_center(camera.matrix(1), (200, 200), hidden, camera.vantage(), radius)

            np.testing.assert_array_equal(center(10, {3}), points['xyz'][1])
            np.testing.assert_array_equal(center(10, set()), points['xyz'][5])
            np.testing.assert_array_equal(center(12, {3}), points['xyz'][2])
            np.testing.assert_array_equal(center(3, {1, 3}), points['xyz'][1])
            self.assertIsNone(center(10, {1, 2, 3}))

    def test_indexed_fallback_matches_exhaustive_screen_distance(self):
        from terrain.native_viewer import Camera

        rng = np.random.default_rng(30)
        points = np.zeros(900, dtype=VERTEX)
        points['xyz'] = rng.uniform([-50, -50, -10], [50, 50, 10], (len(points), 3))
        points['classification'] = rng.integers(0, 3, len(points))
        points.sort(order='xyz')
        groups = points['xyz'].reshape(30, 30, 3)
        blocks = Blocks(np.arange(0, 901, 30), groups.min(axis=1), groups.max(axis=1))
        camera = Camera({'bounds': [-50, -50, -10, 50, 50, 10]}, 1.6)
        camera.fit(1.6, top=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            picker = PointPicker(path, {'count': len(points)}, blocks, [0, 1, 2])
            for position in [(0, 0, 200), (7, -6, 7)]:
                camera.position[:] = position
                matrix = camera.matrix(1.6)
                for pixel in [(0, 0), (160, 100), (319, 199)]:
                    hidden = np.zeros(256, dtype=bool)
                    hidden[2] = True
                    reference = picker.pick_ranges(matrix, (320, 200), pixel, hidden,
                                                   [(0, 0, len(points))])
                    picked = picker.pick(matrix, (320, 200), pixel, {2}, 1, center=True)
                    np.testing.assert_array_equal(picked, reference)

    def test_compiled_picker_matches_numpy(self):
        from terrain.native_viewer import Camera

        center_scan = load_center_scan()
        if center_scan is None:
            self.skipTest('The optional center picker could not be built or loaded.')

        rng = np.random.default_rng(37)
        points = np.zeros(10_000, dtype=VERTEX)
        points['xyz'] = rng.uniform([-50, -50, -10], [50, 50, 10], (len(points), 3))
        points['classification'] = rng.choice([0, 1, 255], len(points))
        points.sort(order='xyz')
        points[101] = points[100]
        groups = points['xyz'].reshape(-1, 100, 3)
        blocks = Blocks(np.arange(0, len(points) + 1, 100),
                        groups.min(axis=1), groups.max(axis=1))
        bounds = {'bounds': [-50, -50, -10, 50, 50, 10]}
        camera = Camera(bounds, 1.6)
        camera.fit(1.6, top=True)
        size = (320, 200)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'points.bin'
            points.tofile(path)
            info = {'count': len(points)}
            native = PointPicker(path, info, blocks, [0, 1, 255], center_scan=center_scan)
            numpy = PointPicker(path, info, blocks, [0, 1, 255], center_scan=None)
            for position in [(0, 0, 200), (7, -6, 7)]:
                camera.position[:] = position
                matrix = camera.matrix(1.6)
                eye = camera.vantage()
                limit = (np.array([0.3, 0.5]), 30.)
                for ground in (None, limit):
                    for pixel in [(0, 0), (160.5, 100.5), (319, 199),
                                  (np.float64(90.1), 42.5)]:
                        def picks(picker):
                            return (picker.pick(matrix, size, pixel, {255}, 3, limit=ground),
                                    picker.select(matrix, size, pixel, {255}, 10, limit=ground),
                                    picker.pick_center(matrix, size, {255}, eye, 10, limit=ground))

                        with self.subTest(position=position, bounded=ground is not None, pixel=pixel):
                            for actual, expected in zip(picks(native), picks(numpy)):
                                np.testing.assert_array_equal(actual, expected)

            # Equal depths and distances select the first packed row.
            identity = np.eye(4, dtype=np.float32)
            hidden = np.zeros(256, dtype=bool)
            tie = points[100]['xyz'] / 100
            identity[3, :3] = -tie
            identity[:3, :3] /= 100
            for picker in (native, numpy):
                hit = picker.pick_ranges(identity, size, (160, 100), hidden,
                                         [(0, 100, 2)], circle_radius=10.)
                self.assertEqual(hit, 100)
