import unittest

import numpy as np

from terrain.native_viewer import face_color_indices


class FaceColorTests(unittest.TestCase):
    def test_majority_then_rarest_class_then_lowest_code(self):
        classes = np.array([1, 1, 9, 3, 4, 9], dtype=np.uint8)
        counts = np.zeros(256, dtype=np.int64)
        counts[[1, 3, 4, 9]] = [100, 10, 10, 2]
        ranks = np.argsort(np.argsort(counts, kind='stable'))
        faces = np.array([[0, 1, 2], [0, 2, 1], [2, 0, 1], [0, 2, 3],
                          [3, 0, 4], [0, 1, 0]], dtype='<u4')
        before = faces.copy()
        ordered = face_color_indices(faces, classes, ranks)
        np.testing.assert_array_equal(classes[ordered[:, 2]], [1, 1, 1, 9, 3, 1])
        np.testing.assert_array_equal(faces, before)
        for face, result in zip(faces, ordered):
            self.assertTrue(any(np.array_equal(np.roll(face, step), result) for step in range(3)))
