import unittest
from unittest.mock import Mock

import numpy as np

from terrain.spatial_tiles import Blocks
from terrain.tile_scene import ScenePicker, TileBounds, tile_matrix


class TileSceneTests(unittest.TestCase):
    def setUp(self):
        self.tiles = {
            f'{x},{y}': {'shift': np.array([100*x, 100*y, 0]), 'extents': np.array([100, 100, 20])}
            for x in range(-1, 3) for y in range(-1, 3)
        }

    def test_neighborhood_follows_vantage_across_edges_and_corners(self):
        bounds = TileBounds(self.tiles)
        self.assertEqual(bounds.neighborhood([0, 0, 200], 100), (('0,0',), True))
        self.assertEqual(set(bounds.neighborhood([49, 0, 200], 100)[0]), {'0,0', '1,0'})
        self.assertEqual(set(bounds.neighborhood([49, 49, 0], 100)[0]), {'0,0', '1,0', '0,1', '1,1'})
        self.assertEqual(bounds.neighborhood([100, 100, 0], 100), (('1,1',), True))
        self.assertEqual(bounds.neighborhood([500, 500, 0], 100), ((), False))
        solo = TileBounds({'0,0': self.tiles['0,0']})
        self.assertEqual(solo.neighborhood([500, 500, 0], 100), (('0,0',), False))

    def test_cap_applies_to_overlapping_tiles(self):
        overlap = {str(x): {'shift': np.array([x, 0, 0]), 'extents': np.array([100, 100, 20])}
                   for x in range(10)}
        self.assertEqual(TileBounds(overlap).neighborhood([2, 0, 0], 100)[0], ('2', '1', '3', '0'))

    def test_translated_matrix_projects_tile_vertices_in_scene(self):
        matrix = np.arange(16, dtype=np.float32).reshape(4, 4)
        shift = np.array([100, -100, 30])
        point = np.array([20, 20, 10])
        np.testing.assert_array_equal(np.r_[point, 1] @ tile_matrix(matrix, shift),
                                      np.r_[point + shift, 1] @ matrix)

    def test_radius_culls_distant_blocks_and_keeps_crossing_blocks(self):
        low = np.array([[0, 0, 0], [.3, .2, 0], [.7, 0, 0]])
        high = low + .3
        blocks = Blocks(np.array([0, 5, 10, 15]), low, high)
        limit = (np.array([0, 0]), .4)
        self.assertEqual(blocks.visible_ranges(np.eye(4), limit), [(0, 10)])

    def test_point_tiles_keep_their_class_filter_in_mixed_mode(self):
        faces = Mock()
        points = Mock()
        for picker in (faces, points):
            picker.pick.return_value = None
            picker.pick_center.return_value = None
            picker.select.return_value = None
        scene = ScenePicker([{'path': '0,0', 'picker': faces}, {'path': '1,0', 'picker': points}],
                            self.tiles, face_tiles={'0,0'})
        hidden = frozenset({2})
        matrix, size, pixel = np.eye(4), (200, 200), (100, 100)
        scene.pick(matrix, size, pixel, hidden, 3)
        scene.pick_center(matrix, size, hidden, np.array([0, 0, 1]), 10)
        scene.select(matrix, size, pixel, hidden, 10)
        for method, argument in [('pick', 3), ('pick_center', 2), ('select', 3)]:
            self.assertEqual(getattr(faces, method).call_args.args[argument], frozenset())
            self.assertEqual(getattr(points, method).call_args.args[argument], hidden)
