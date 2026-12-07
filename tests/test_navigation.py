import math
import unittest

import numpy as np

from terrain.native_viewer import Camera


class NavigationTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera({'bounds': [-500, -500, -50, 500, 500, 50]}, 1.2)
        self.camera.fit(1.2, top=True)

    def test_arrows_rotate_without_translating_vantage(self):
        eye = self.camera.vantage().copy()
        previous = self.camera.matrix(1.2)
        self.camera.navigate(0, 0, 1, -1, .25)
        np.testing.assert_array_equal(self.camera.vantage(), eye)
        self.assertLess(self.camera.pitch, math.pi/2)
        self.assertGreater(self.camera.yaw, -math.pi/2)
        matrix = self.camera.matrix(1.2)
        self.assertFalse(np.array_equal(previous, matrix))
        on_axis = eye - self.camera.axes()[2] * 10
        clip = np.r_[on_axis, 1] @ matrix
        np.testing.assert_allclose(clip[[0, 1, 3]], [0, 0, 10], atol=1e-4)

    def test_orbit_preserves_pivot_screen_position_and_distance(self):
        self.camera.pitch = .85
        right, up, backward = self.camera.axes()
        pivot = self.camera.vantage() - 70 * backward + right * 5 + up * 4
        distance = np.linalg.norm(self.camera.vantage() - pivot)

        def screen_position():
            clip = np.r_[pivot, 1] @ self.camera.matrix(1.2)
            return clip[:2] / clip[3]

        screen = screen_position()
        eye = self.camera.vantage().copy()
        self.camera.navigate(0, 0, 1, 0, .25, pivot=pivot)
        self.assertFalse(np.allclose(self.camera.vantage(), eye))
        for yaw, pitch in ((0, 1), (-1, 0), (0, -1)):
            self.camera.navigate(0, 0, yaw, pitch, .25, pivot=pivot)
            self.assertAlmostEqual(np.linalg.norm(self.camera.vantage() - pivot), distance)
            np.testing.assert_allclose(screen_position(), screen, atol=1e-6)
        np.testing.assert_allclose(self.camera.vantage(), eye, atol=1e-9)

    def test_forward_down_and_horizontal_strafe(self):
        eye = self.camera.vantage().copy()
        self.camera.navigate(1, 0, 0, 0, .25)
        np.testing.assert_array_equal(self.camera.vantage()[:2], eye[:2])
        self.assertLess(self.camera.vantage()[2], eye[2])
        closer = self.camera.vantage()[2]
        self.camera.navigate(-1, 0, 0, 0, .25)
        np.testing.assert_array_equal(self.camera.vantage()[:2], eye[:2])
        self.assertGreater(self.camera.vantage()[2], closer)

        for pitch in (0, math.pi/4, math.pi/2):
            self.camera.pitch = pitch
            before = self.camera.vantage().copy()
            self.camera.navigate(0, 1, 0, 0, .25)
            self.assertEqual(self.camera.vantage()[2], before[2])
            self.assertGreater(np.linalg.norm(self.camera.vantage()[:2] - before[:2]), 0)

        self.camera.pitch = 0.
        before = self.camera.vantage().copy()
        self.camera.navigate(1, 0, 0, 0, .25)
        self.assertEqual(self.camera.vantage()[2], before[2])
        self.assertGreater(np.linalg.norm(self.camera.vantage()[:2] - before[:2]), 0)

    def test_fixed_field_of_view_and_forward_motion_increases_apparent_size(self):
        self.camera.position[:] = [0, 0, 250]

        def apparent_x(x, z=0):
            clip = np.array([x, 0, z, 1]) @ self.camera.matrix(1.2)
            return clip[0] / clip[3]

        self.assertAlmostEqual(apparent_x(250), 1, places=6)
        before = apparent_x(10)
        self.camera.navigate(1, 0, 0, 0, .5)
        self.assertGreater(apparent_x(10), before)
        # At any distance, the 45-degree ray reaches the same horizontal edge.
        self.assertAlmostEqual(apparent_x(self.camera.position[2]), 1, places=6)

    def test_jump_centers_target_at_same_distance_without_changing_angles(self):
        center = np.array([18., -31., 5.])
        target = np.array([100., 130., -20.])
        for pitch in (0., .85, math.pi / 2, -.25):
            self.camera.pitch = pitch
            yaw = self.camera.yaw
            distance = np.linalg.norm(self.camera.vantage() - center)
            self.camera.jump_to(target, distance)
            self.assertEqual((self.camera.yaw, self.camera.pitch), (yaw, pitch))
            self.assertAlmostEqual(np.linalg.norm(self.camera.vantage() - target), distance)
            clip = np.r_[target, 1] @ self.camera.matrix(1.2)
            np.testing.assert_allclose(clip[[0, 1, 3]], [0, 0, distance], atol=1e-4)

    def test_top_fit_uses_remote_tiles_center_and_dimensions(self):
        center = np.array([2400., -3200., 600.])
        extents = np.array([250., 1000., 80.])
        standalone = Camera({'bounds': np.r_[-extents / 2, extents / 2]}, 1.2)
        standalone.fit(1.2, top=True)

        self.camera.set_reference(center, extents)
        self.camera.fit(1.2, top=True)

        np.testing.assert_allclose(self.camera.vantage() - center, standalone.vantage())
        np.testing.assert_array_equal(self.camera.axes(), standalone.axes())
        self.assertEqual(self.camera.near, standalone.near)
        corners = center + np.array([[125, 500, 40], [-125, -500, -40]])
        clip = np.column_stack((corners, np.ones(len(corners)))) @ self.camera.matrix(1.2)
        self.assertTrue((np.abs(clip[:, :3]) <= clip[:, 3:4]).all())

    def test_opengl_matrix_buffer_matches_cpu_projection_at_high_altitude(self):
        import ctypes

        self.camera.position[:] = [80, -75, 11400]
        matrix = self.camera.matrix(1.56)
        # glUniformMatrix4fv reads the memory behind the pointer without strides.
        upload = np.ctypeslib.as_array((ctypes.c_float * 16).from_address(matrix.ctypes.data))
        upload = upload.reshape(4, 4)
        corners = np.array([[-500, -500, 50, 1], [500, 500, -50, 1]])
        gpu_clip = corners @ upload
        np.testing.assert_allclose(gpu_clip, corners @ matrix)
        screen = gpu_clip[:, :2] / gpu_clip[:, 3:4]
        self.assertLess(np.abs(screen).max(), .1)

    def test_ground_forward_preserves_elevation_and_tracks_nadir_screen_up(self):
        self.camera.yaw = .61
        for pitch in (0., .85, math.pi/2):
            self.camera.pitch = pitch
            before = self.camera.position.copy()
            self.camera.navigate(0, 0, 0, 0, .12, horizontal=1)
            delta = self.camera.position - before
            self.assertEqual(delta[2], 0)
            _, up, backward = self.camera.axes()
            expected = up if pitch == math.pi/2 else -backward
            expected[2] = 0.
            np.testing.assert_allclose(delta / np.linalg.norm(delta),
                                       expected / np.linalg.norm(expected))
            before_back = self.camera.position.copy()
            self.camera.navigate(0, 0, 0, 0, .12, horizontal=-1)
            step_back = self.camera.position - before_back
            self.assertEqual(step_back[2], 0)
            self.assertLess(step_back @ delta, 0)

    def test_view_movement_uses_center_point_inside_tile_bounds(self):
        self.camera.position[:] = [0, 0, 40]
        # The eye is inside the bounding box. The chosen point is still 80 m away.
        self.camera.center_point = np.array([0, 0, -40])
        self.camera.navigate(1, 0, 0, 0, .1)
        self.assertAlmostEqual(self.camera.position[2], 40 - .85 * 80 * .1)

        self.camera.position[:] = [0, 0, 40]
        self.camera.navigate(-1, 0, 0, 0, .1)
        self.assertAlmostEqual(self.camera.position[2], 40 + .85 * 80 * .1)

        self.camera.position[:] = [0, 0, 40]
        self.camera.navigate(0, 1, 0, 0, .1)
        self.assertAlmostEqual(self.camera.position[0], .85 * 80 * .1)

    def test_translation_and_pan_use_the_same_center_distance(self):
        eye = np.array([0., 0., 40.])
        self.camera.center_point = np.array([0., 0., 38.])
        for direction in ({'forward': 1}, {'strafe': -1}, {'horizontal': 1},
                          {'vertical': -1}, {'horizontal': 1, 'strafe': 1}):
            self.camera.position = eye.copy()
            self.camera.navigate(**{'forward': 0, 'strafe': 0, 'yaw': 0, 'pitch': 0,
                                    'elapsed': .1, **direction})
            self.assertAlmostEqual(np.linalg.norm(self.camera.position - eye), .85 * 2 * .1)

        self.camera.position = eye.copy()
        self.camera.pan(12, 0, 120)
        self.assertAlmostEqual(np.linalg.norm(self.camera.position - eye), 2 * 2 * 12 / 120)
        self.assertEqual(self.camera.position[2], 40)

    def test_vertical_movement_changes_only_elevation(self):
        for pitch in (0., .72, math.pi / 2, -math.pi / 2):
            self.camera.pitch = pitch
            self.camera.position[:] = [12, -34, 40]
            self.camera.center_point = np.array([80, 60, -90])
            before = self.camera.position.copy()
            self.camera.navigate(0, 0, 0, 0, .1, vertical=1)
            np.testing.assert_array_equal(self.camera.position[:2], before[:2])
            self.assertGreater(self.camera.position[2], before[2])
            # The speed is sampled again at the higher vantage before descending.
            step = .085 * self.camera.movement_distance(self.camera.axes()[2])
            raised = self.camera.position[2]
            self.camera.navigate(0, 0, 0, 0, .1, vertical=-1)
            np.testing.assert_array_equal(self.camera.position[:2], before[:2])
            self.assertAlmostEqual(self.camera.position[2], raised - step)
