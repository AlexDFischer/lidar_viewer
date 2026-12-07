from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from terrain.full_resolution import HEADER_BYTES, VERTEX
from terrain.spatial_tiles import prepare_spatial
from terrain.triangulation import build_mesh, cached_mesh, edge_keys, grow_steep_faces, steep_face_kernel
from terrain.viewer_config import MESH_DEFAULTS


@unittest.skipUnless(find_spec('scipy'), 'SciPy is required for triangulation')
class TriangulationTests(unittest.TestCase):
    def prepare(self, folder, xyz):
        source = Path(folder) / 'source.bin'
        points = np.zeros(len(xyz), dtype=VERTEX)
        points['xyz'] = xyz
        points['classification'] = np.arange(len(points)) % 32
        with source.open('wb') as output:
            output.write(bytes(HEADER_BYTES))
            points.tofile(output)
        info = dict(count=len(points), origin=[0, 0, 0],
                    bounds=np.r_[np.min(xyz, axis=0), np.max(xyz, axis=0)].tolist())
        vertices, _, _ = prepare_spatial(source, info)
        return vertices, info

    def test_full_grid_has_no_missing_or_duplicate_faces_at_chunk_boundaries(self):
        x, y = np.meshgrid(np.arange(35), np.arange(35))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        with tempfile.TemporaryDirectory() as folder:
            vertices, info = self.prepare(folder, points)
            path, count = build_mesh(vertices, info, MESH_DEFAULTS)
            self.assertEqual(count, 2 * 34**2)
            faces = np.fromfile(path, dtype='<u4').reshape(-1, 3)
            self.assertEqual(len(np.unique(np.sort(faces, axis=1), axis=0)), count)
            self.assertEqual(cached_mesh(path)[0], count)
            self.assertEqual(build_mesh(vertices, info, MESH_DEFAULTS), (path, count))
            serial_index = cached_mesh(path)
            path.unlink()
            path.with_suffix('.npz').unlink()
            self.assertEqual(build_mesh(vertices, info, MESH_DEFAULTS, workers=4), (path, count))
            np.testing.assert_array_equal(np.fromfile(path, dtype='<u4').reshape(-1, 3), faces)
            for parallel, serial in zip(cached_mesh(path)[1:], serial_index[1:]):
                np.testing.assert_array_equal(parallel, serial)

    def test_gap_filter_and_duplicate_xy_ignore_classes(self):
        x, y = np.meshgrid(np.r_[np.arange(10), np.arange(13, 23)], np.arange(8))
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        points = np.vstack((points, [2, 2, 30]))
        with tempfile.TemporaryDirectory() as folder:
            vertices, info = self.prepare(folder, points)
            settings = {**MESH_DEFAULTS, 'max_edge_length': 4.}
            path, count = build_mesh(vertices, info, settings)
            self.assertGreater(count, 0)
            faces = np.fromfile(path, dtype='<u4').reshape(-1, 3)
            packed = np.fromfile(vertices, dtype=VERTEX)
            xyz = packed['xyz'][faces]
            self.assertTrue((xyz[:, :, 2] == 0).all())
            self.assertTrue(np.all(np.ptp(xyz[:, :, 0], axis=1) <= 1))
            self.assertGreater(len(np.unique(packed['classification'][faces])), 2)

    def test_skinny_triangle_passes_when_its_edges_are_short(self):
        # The circumradius is over 10 despite all three edges being under 1.
        points = np.array([[0., 0., 0.], [.9, 0., 0.], [.45, .01, 0.]])
        settings = {**MESH_DEFAULTS, 'max_edge_length': 1., 'edge_spacing_ratio': 10.}
        with tempfile.TemporaryDirectory() as folder:
            vertices, info = self.prepare(folder, points)
            path, count = build_mesh(vertices, info, settings)
            self.assertEqual(count, 1)
            np.testing.assert_array_equal(np.sort(np.fromfile(path, dtype='<u4')), [0, 1, 2])

    def test_steep_faces_bridge_short_horizontal_cliff_but_leave_wide_gaps(self):
        x, y = np.meshgrid(np.r_[np.arange(5), np.arange(5, 10), np.arange(15, 20)], np.arange(6))
        x = x.ravel()
        points = np.column_stack((x, y.ravel(), np.where(x < 5, 0, np.where(x < 10, 30, 60))))
        with tempfile.TemporaryDirectory() as folder:
            vertices, info = self.prepare(folder, points)
            path, _ = build_mesh(vertices, info, MESH_DEFAULTS, workers=2)
            faces = np.fromfile(path, dtype='<u4').reshape(-1, 3)
            xyz = np.fromfile(vertices, dtype=VERTEX)['xyz'][faces]
            self.assertTrue(np.any(np.ptp(xyz[:, :, 2], axis=1) == 30))
            self.assertFalse(np.any((xyz[:, :, 0].min(axis=1) <= 9) & (xyz[:, :, 0].max(axis=1) >= 15)))
            self.assertTrue(np.all(np.linalg.norm(xyz[:, :, :2] - np.roll(xyz[:, :, :2], 1, axis=1),
                                                   axis=2) <= 2.0))
            _, counts = np.unique(edge_keys(faces), return_counts=True)
            self.assertLessEqual(counts.max(), 2)

    def test_steep_faces_grow_from_boundary_and_skip_saturated_edges(self):
        points = np.array([
            [0, 0, 0], [1, 0, 0], [0, -1, 0], [1, -1, 0], [2, -1, 0], [2, 0, 0],
            [0, 3, 10], [0, 1, 10], [0, 2, 20], [4, 0, 0], [4, 1, 10], [5, 0, 20],
        ])
        smooth = np.array([[0, 1, 2], [1, 3, 4], [1, 3, 5]], dtype='<u4')
        steep = np.array([[1, 3, 0], [0, 1, 6], [0, 1, 7], [0, 7, 8], [9, 10, 11]], dtype='<u4')
        np.testing.assert_array_equal(grow_steep_faces(points, smooth, steep), [False, False, True, True, False])

    def test_compiled_frontier_matches_python_for_shuffled_candidates(self):
        if steep_face_kernel() is None:
            self.skipTest('The optional steep-face kernel could not be built or loaded.')
        rows, columns = np.indices((9, 9))
        corners = (rows * 10 + columns).ravel()
        faces = np.concatenate((
            np.column_stack((corners, corners + 1, corners + 10)),
            np.column_stack((corners + 1, corners + 11, corners + 10)),
        )).astype('<u4')
        rng = np.random.default_rng(30)
        # Equal horizontal spans make the rise and vertex tie-breakers matter.
        rows, columns = np.indices((10, 10))
        points = np.column_stack((columns.ravel(), rows.ravel(), rng.integers(0, 5, 100)))
        for seed_count in (1, 5, 30):
            shuffled = rng.permutation(faces)
            smooth, steep = shuffled[:seed_count], shuffled[seed_count:]
            expected = grow_steep_faces(points, smooth, steep, frontier_backend='python')
            self.assertTrue(expected.any())
            np.testing.assert_array_equal(grow_steep_faces(points, smooth, steep), expected)
