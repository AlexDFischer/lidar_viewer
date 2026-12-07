import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pdal

from terrain.full_resolution import HEADER_BYTES, VERTEX, prepare
from terrain.gps_time import format_gps_time
from terrain.las_header import header
from terrain.tile_worker import read_point


class FullResolutionTests(unittest.TestCase):
    def test_gps_time_display(self):
        offset = 1_000_000_000
        self.assertEqual(format_gps_time(231092504.89422008, offset), '2019-01-09 18:08:06')
        self.assertEqual(format_gps_time(167264016.9, offset), '2016-12-31 23:59:59')
        self.assertEqual(format_gps_time(167264017.9, offset), '2016-12-31 23:59:60')
        self.assertEqual(format_gps_time(167264018, offset), '2017-01-01 00:00:00')
        self.assertEqual(format_gps_time(12345, None), 'Unavailable (no absolute GPS time)')
        self.assertEqual(format_gps_time(0, offset), 'Unavailable')

    def test_laz_roundtrip_preserves_all_records_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'test.laz'
            original = np.zeros(101, dtype=[
                ('X', 'f8'), ('Y', 'f8'), ('Z', 'f8'),
                ('Classification', 'u1'), ('Intensity', 'u2'), ('Range', 'f8'),
            ])
            original['X'] = 600000 + np.arange(101) * .01
            original['Y'] = 5100000 + np.arange(101) * .02
            original['Z'] = 1500 + np.arange(101) * .01
            original['Classification'] = np.arange(101) % 3
            original['Intensity'] = np.arange(101) * 10
            original['Range'] = 1750 + np.arange(101) * .125
            pdal.Pipeline(json.dumps([{
                'type': 'writers.las', 'filename': str(source), 'minor_version': 4,
                'dataformat_id': 6, 'scale_x': .01, 'scale_y': .01, 'scale_z': .01,
                'extra_dims': 'Range=double',
            }]), arrays=[original]).execute()

            self.assertEqual(header(source)['count'], len(original))
            packed, info, cached = prepare(source, root / 'cache')
            self.assertFalse(cached)
            self.assertEqual(info['count'], len(original))
            points = np.fromfile(packed, dtype=VERTEX, offset=HEADER_BYTES)
            expected_xyz = np.column_stack([original[axis] for axis in ('X', 'Y', 'Z')])
            np.testing.assert_allclose(points['xyz'] + info['origin'], expected_xyz, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(points['classification'], original['Classification'])
            np.testing.assert_array_equal(points['intensity'], original['Intensity'])
            self.assertEqual(prepare(source, root / 'cache'), (packed, info, True))
            fields = read_point(source, 73)
            self.assertAlmostEqual(fields['X'], original['X'][73])
            self.assertEqual(fields['Classification'], original['Classification'][73])
            self.assertEqual(fields['Intensity'], original['Intensity'][73])
            self.assertEqual(fields['Range'], original['Range'][73])

    def test_invalid_header(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'bad.laz'
            source.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'Invalid LAS header'):
                header(source)
