"""ctypes binding for the optional compiled scan of packed vertices."""
import ctypes as C
from functools import partial
import sys

import numpy as np

from terrain.full_resolution import VERTEX
from terrain.native_kernel import load_kernel


class PickQuery(C.Structure):
    _fields_ = [
        ('matrix', C.c_float * 16),
        ('half_width', C.c_float), ('half_height', C.c_float),
        ('radius_sq', C.c_double),
        ('ground_x', C.c_double), ('ground_y', C.c_double), ('ground_radius_sq', C.c_double),
        ('eye_x', C.c_double), ('eye_y', C.c_double), ('eye_z', C.c_double),
        ('ground_clip', C.c_int),
        ('hidden', C.c_uint8 * 256),
    ]


def load_center_scan():
    if sys.byteorder != 'little' or VERTEX.itemsize != 16 or VERTEX.fields['classification'][1] != 14:
        return None
    scan = load_kernel('point_scan', 'terrain_scan_center_v1',
                       [C.c_void_p, C.c_size_t, C.POINTER(PickQuery), C.POINTER(C.c_double)],
                       C.c_size_t)
    return None if scan is None else partial(CenterScan.create, scan)


class CenterScan:
    def __init__(self, scan, points, query):
        self.scan_points = scan
        self.points = points
        self.address = points.ctypes.data
        self.query = query
        self.rank = (C.c_double * 2)()

    @classmethod
    def create(cls, scan, points, matrix, size, pixel, hidden, circle_limit, eye, ground_limit):
        center = size[0] / 2, size[1] / 2
        if (matrix.dtype != np.float32 or tuple(pixel) != center
                or np.asarray(eye).dtype != np.float64):
            return None
        if ground_limit is not None and np.asarray(ground_limit[0]).dtype != np.float64:
            return None

        query = PickQuery()
        query.matrix[:] = matrix.ravel()
        query.half_width, query.half_height = center
        query.radius_sq = np.result_type(np.float32, circle_limit).type(circle_limit)
        query.eye_x, query.eye_y, query.eye_z = eye
        if ground_limit is not None:
            query.ground_clip = True
            (query.ground_x, query.ground_y), distance = ground_limit
            query.ground_radius_sq = distance**2
        query.hidden[:] = hidden.tobytes()
        return cls(scan, points, query)

    def scan(self, start, count):
        index = self.scan_points(self.address + start * VERTEX.itemsize, count, C.byref(self.query), self.rank)
        if index == count:
            return None
        return (self.rank[0], self.rank[1]), start + index
