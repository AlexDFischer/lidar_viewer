"""Unit tests for KML/KMZ, GeoJSON, Survex .3d, Therion .lox, and Walls .wpj/.srv loaders."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

import numpy as np

from yale.cave_formats import (
    build_cave_passage_vertices,
    copy_cave_survey_to_folder,
    discover_all_project_surveys,
    is_any_cave_survey_path,
    load_cave_survey,
    remove_cave_survey_from_folder,
)
from yale.compass import FEET_TO_METERS, project_cave_dir, project_survey_to_scene


class CaveFormatsTests(unittest.TestCase):
    def test_extensions(self):
        for ext in ('.mak', '.dat', '.plt', '.kml', '.kmz', '.geojson', '.3d', '.lox', '.wpj', '.srv'):
            self.assertTrue(is_any_cave_survey_path(f'cave{ext}'))
        self.assertFalse(is_any_cave_survey_path('tile.laz'))

    def test_kml_and_kmz_3d_and_2d_plan(self):
        kml = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>Sample Cave</name>
    <Placemark>
      <name>Entrance</name>
      <Point><coordinates>-86.685778,36.068667,160.63</coordinates></Point>
    </Placemark>
    <Placemark>
      <name>Outline</name>
      <Polygon><outerBoundaryIs><LinearRing>
        <coordinates>-86.68578,36.06867,0 -86.68570,36.06867,0 -86.68570,36.06875,0 -86.68578,36.06867,0</coordinates>
      </LinearRing></outerBoundaryIs></Polygon>
    </Placemark>
  </Document>
</kml>"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kml_path = root / 'sample.kml'
            kml_path.write_text(kml, encoding='utf-8')
            kmz_path = root / 'sample.kmz'
            with zipfile.ZipFile(kmz_path, 'w') as zf:
                zf.writestr('doc.kml', kml)

            for p in (kml_path, kmz_path):
                s = load_cave_survey(p)
                self.assertEqual(s.name, 'Sample Cave')
                self.assertEqual(s.crs_proj, 'EPSG:4326')
                self.assertTrue(s.georeferenced)
                self.assertGreater(s.total_length_m, 10.0)
                # 2D polygon outline lifted to reference Z = 160.63 m
                np.testing.assert_allclose(s.station_xyz_m[:, 2], 160.63, atol=1e-4)
                # Standalone auto-projects EPSG:4326 to local UTM meters
                xyz, wgs = project_survey_to_scene(s)
                self.assertIsNotNone(wgs)
                self.assertGreater(float(xyz[:, 0].max() - xyz[:, 0].min()), 5.0)
                # Overlay onto UTM Zone 16N LiDAR scene
                scene_xyz, _ = project_survey_to_scene(
                    s,
                    scene_origin=np.array([528295.55, 3991610.35, 160.63]),
                    scene_srs={'horizontal': 'EPSG:32616', 'units': {'horizontal': 'metre', 'vertical': 'metre'}},
                )
                np.testing.assert_allclose(scene_xyz[0], [0.0, 0.0, 0.0], atol=0.5)

    def test_geojson_loader(self):
        gj = {
            'type': 'FeatureCollection',
            'name': 'Geo Cave',
            'features': [
                {
                    'type': 'Feature',
                    'properties': {'name': 'Trunk'},
                    'geometry': {
                        'type': 'LineString',
                        'coordinates': [
                            [-105.4935, 33.5068, 1865.0],
                            [-105.4930, 33.5068, 1860.0],
                        ],
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'cave.geojson'
            p.write_text(json.dumps(gj), encoding='utf-8')
            s = load_cave_survey(p)
            self.assertEqual(s.name, 'Geo Cave')
            self.assertEqual(s.crs_proj, 'EPSG:4326')
            self.assertEqual(len(s.segment_indices), 1)
            self.assertGreater(s.total_length_m, 40.0)

    def test_survex_3d_v8_loader(self):
        # Build a minimal valid Survex v8 .3d file with +init=epsg:32616 CRS, 2 stations, 1 leg, 1 xsect
        buf = bytearray()
        buf.extend(b'Survex 3D Image File\nv8\nTest 3D\x00+init=epsg:32616\n@1700000000\n\x00')
        buf.append(0x00)  # STYLE_NORMAL
        buf.append(0x0f)  # MOVE to (528295.55, 3991610.35, 160.63)
        buf.extend(struct.pack('<iii', 52829555, 399161035, 16063))
        # LINE (flags=0, survey='s1', +10m north)
        buf.append(0x40)
        buf.append(0x02)  # D=0, A=2
        buf.extend(b's1')
        buf.extend(struct.pack('<iii', 52829555, 399162035, 16063))
        # LABEL 's1.1' (fixed=0x10)
        buf.append(0x80 | 0x10)
        buf.append(0x02)  # D=0, A=2 -> 's1.1'
        buf.extend(b'.1')
        buf.extend(struct.pack('<iii', 52829555, 399161035, 16063))
        # LABEL 's1.2'
        buf.append(0x80)
        buf.append(0x11)  # D=1, A=1 -> 's1.2'
        buf.extend(b'2')
        buf.extend(struct.pack('<iii', 52829555, 399162035, 16063))
        buf.append(0x00)  # STOP

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'test.3d'
            p.write_bytes(bytes(buf))
            s = load_cave_survey(p)
            self.assertEqual(s.name, 'Test 3D')
            self.assertEqual(s.crs_proj, 'EPSG:32616')
            self.assertEqual(s.station_names, ('s1.1', 's1.2'))
            self.assertAlmostEqual(s.total_length_m, 10.0, places=4)

    def test_therion_lox_loader(self):
        # Build a minimal valid Therion .lox file with survey, 2 stations, 1 shot, and 1 scrap triangle
        out = bytearray()
        # Type 1: SURVEY (1 record, 24 bytes)
        s_str = b'main\x00My Lox Cave\x00'
        s_rec = struct.pack('<6I', 1, 0, 5, 0, 5, 12)
        out.extend(struct.pack('<4I', 1, len(s_rec), 1, len(s_str)) + s_rec + s_str)
        # Type 2: STATION (2 records, 52 bytes each)
        st_str = b'A1\x00A2\x00'
        st_rec = (
            struct.pack('<7I3d', 0, 1, 0, 3, 0, 0, 0, 500000.0, 4000000.0, 200.0)
            + struct.pack('<7I3d', 1, 1, 3, 3, 0, 0, 0, 500010.0, 4000000.0, 200.0)
        )
        out.extend(struct.pack('<4I', 2, len(st_rec), 2, len(st_str)) + st_rec + st_str)
        # Type 3: SHOT (1 record, 92 bytes)
        sh_rec = struct.pack('<II8d3Id', 0, 1, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0, 0, 1, 60.0)
        out.extend(struct.pack('<4I', 3, len(sh_rec), 1, 0) + sh_rec)
        # Type 4: SCRAP (1 record, 32 bytes; 3 pts + 1 tri)
        pts_b = struct.pack('<9d', 500000.0, 4000000.0, 200.0, 500010.0, 4000000.0, 200.0, 500005.0, 4000002.0, 202.0)
        faces_b = struct.pack('<3I', 0, 1, 2)
        sc_rec = struct.pack('<8I', 0, 1, 3, 0, len(pts_b), 1, len(pts_b), len(faces_b))
        out.extend(struct.pack('<4I', 4, len(sc_rec), 1, len(pts_b) + len(faces_b)) + sc_rec + pts_b + faces_b)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'cave.lox'
            p.write_bytes(bytes(out))
            s = load_cave_survey(p)
            self.assertEqual(s.name, 'My Lox Cave')
            self.assertEqual(s.station_names, ('A1', 'A2'))
            self.assertAlmostEqual(s.total_length_m, 10.0, places=5)
            self.assertIsNotNone(s.passage_triangles_m)
            self.assertEqual(len(s.passage_triangles_m), 3)
            xyz, _ = project_survey_to_scene(s)
            pv = build_cave_passage_vertices(s, xyz)
            self.assertEqual(len(pv), 3)

    def test_walls_wpj_srv_and_project_persistence(self):
        wpj = """;WALLS Project File
.BOOK	Test Walls Cave
.NAME	TESTW
.REF	3707000.000 454000.000 13 0.000 1850.0 0 33 30 0.0 105 30 0.0 15 "NAD83"
.SURVEY	Detached Ignored
.NAME	IGNORED
.STATUS	10
.SURVEY	Main Survey
.NAME	MAIN
.STATUS	8
.ENDBOOK
"""
        srv = """; Main Walls survey
#units feet
#date 2025-06-01
#fix A1 0 0 0
A1 A2 10i0 90/270 0/0 <2,3,4,1>
A2 A3 10f -- -90
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / 'src'
            proj_dir = root / 'proj'
            src_dir.mkdir()
            proj_dir.mkdir()
            (src_dir / 'main.srv').write_text(srv, encoding='latin-1')
            (src_dir / 'ignored.srv').write_text('#fix Z1 0 0 0\nZ1 Z2 50 0 0\n', encoding='latin-1')
            wpj_src = src_dir / 'test.wpj'
            wpj_src.write_text(wpj, encoding='latin-1')

            copied = copy_cave_survey_to_folder(wpj_src, proj_dir)
            cave_dir = project_cave_dir(proj_dir)
            self.assertEqual(copied, cave_dir / 'test.wpj')
            self.assertTrue((cave_dir / 'main.srv').is_file())
            self.assertFalse((cave_dir / 'ignored.srv').exists())
            self.assertEqual(discover_all_project_surveys(proj_dir), [copied])

            s = load_cave_survey(copied)
            self.assertEqual(s.name, 'Test Walls Cave')
            self.assertEqual(s.crs_proj, 'EPSG:26913')
            self.assertTrue(s.georeferenced)
            self.assertEqual(s.station_names, ('A1', 'A2', 'A3'))
            step = 10.0 * FEET_TO_METERS
            np.testing.assert_allclose(s.station_xyz_m[0], [454000.0, 3707000.0, 1850.0], atol=1e-4)
            np.testing.assert_allclose(s.station_xyz_m[1], [454000.0 + step, 3707000.0, 1850.0], atol=1e-4)
            np.testing.assert_allclose(s.station_xyz_m[2], [454000.0 + step, 3707000.0, 1850.0 - step], atol=1e-4)

            deleted = remove_cave_survey_from_folder(copied, proj_dir)
            self.assertEqual(set(deleted), {copied, cave_dir / 'main.srv'})
            self.assertEqual(discover_all_project_surveys(proj_dir), [])


if __name__ == '__main__':
    unittest.main()
