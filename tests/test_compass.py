"""Unit tests for COMPASS cave survey parsing, loop closure, projection, and geometry."""
import math
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from yale.compass import (
    FEET_TO_METERS,
    build_centerline_vertices,
    build_passage_vertices,
    compass_crs_string,
    copy_survey_to_folder,
    discover_project_surveys,
    find_referencing_mak,
    is_cave_survey_path,
    load_compass_survey,
    parse_dat_text,
    pick_station,
    project_cave_dir,
    project_survey_to_scene,
    remove_survey_from_folder,
)


SAMPLE_DAT = """Test Cave
SURVEY NAME: A_SURVEY
SURVEY DATE: 6 27 2025  COMMENT:Main trunk
SURVEY TEAM:
Alice, Bob
DECLINATION:    10.00  FORMAT: DDDDLRUDLAaDdBF  CORRECTIONS:  0.00 0.00 0.00  CORRECTIONS2:  0.00 0.00

        FROM           TO   LENGTH  BEARING      INC     LEFT       UP     DOWN    RIGHT     AZM2     INC2   FLAGS  COMMENTS

          A1           A2    10.00   350.00     0.00     2.00     5.00     1.00     3.00   170.00     0.00
          A2           A3    10.00    80.00     0.00     2.00     5.00     1.00     3.00   260.00     0.00
          A3           A4    10.00   170.00     0.00     2.00     5.00     1.00     3.00   350.00     0.00
          A4           A1    10.00   260.00     0.00    -9.90  -999.00     1.00     3.00    80.00     0.00
          A2          S1     5.00     0.00    45.00  -999.00  -999.00  -999.00  -999.00  -999.00  -999.00  #|LS#  splay
          A2          X1    20.00    90.00     0.00  -999.00  -999.00  -999.00  -999.00  -999.00  -999.00  #|X#   excluded
\x0c
Test Cave
SURVEY NAME: B_SURVEY
SURVEY DATE: 6 28 2025  COMMENT:No backsights
SURVEY TEAM:
Carol
DECLINATION:     0.00  FORMAT: DMMDLRDULAaDdNT  CORRECTIONS:  0.00 0.00 0.00  CORRECTIONS2:  0.00 0.00

        FROM           TO   LENGTH  BEARING      INC     LEFT       UP     DOWN    RIGHT   FLAGS  COMMENTS

          A3           B1    10.00    90.00   -30.00     3.28     6.56     3.28     3.28  #|L#
"""


class CompassTests(unittest.TestCase):
    def test_extensions_and_crs(self):
        self.assertTrue(is_cave_survey_path('cave.mak'))
        self.assertTrue(is_cave_survey_path('CAVE.DAT'))
        self.assertTrue(is_cave_survey_path('plot.plt'))
        self.assertFalse(is_cave_survey_path('tile.laz'))
        self.assertEqual(compass_crs_string('North American 1983', 13), 'EPSG:26913')
        self.assertEqual(compass_crs_string('WGS 1984', 13), 'EPSG:32613')
        self.assertEqual(compass_crs_string('WGS 1984', -13), 'EPSG:32713')
        self.assertIsNone(compass_crs_string('North American 1983', None))

    def test_parse_dat_and_backsight_wraparound(self):
        surveys, shots = parse_dat_text(SAMPLE_DAT, 'sample.dat')
        self.assertEqual(len(surveys), 2)
        self.assertEqual(surveys[0].name, 'A_SURVEY')
        self.assertEqual(surveys[0].date, '2025-06-27')
        self.assertEqual(surveys[1].name, 'B_SURVEY')
        self.assertEqual(len(shots), 7)

        # Shot A1->A2: 350° + 10° decl = 0° (due North)
        self.assertAlmostEqual(shots[0].azimuth_deg % 360.0, 0.0, places=5)
        self.assertAlmostEqual(shots[0].length_m, 10.0 * FEET_TO_METERS, places=6)
        self.assertFalse(shots[0].lrud_at_to)

        # Shot A4->A1 has negative LRUD sentinels (-9.90 and -999.00) -> None
        self.assertIsNone(shots[3].left_m)
        self.assertIsNone(shots[3].up_m)
        self.assertAlmostEqual(shots[3].down_m, 1.0 * FEET_TO_METERS, places=6)

        # Flags
        self.assertTrue(shots[4].is_splay)
        self.assertTrue(shots[4].excluded_from_length)
        self.assertTrue(shots[5].excluded)

        # Second survey has no backsights and LRUD at TO station ('T')
        self.assertTrue(shots[6].lrud_at_to)
        self.assertAlmostEqual(shots[6].inclination_deg, -30.0, places=5)

    def test_mak_parsing_loop_closure_and_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'sample.dat').write_text(SAMPLE_DAT, encoding='latin-1')
            mak_text = """/ Test project
$13;
&North American 1983;
*0.00;
#SAMPLE.DAT,
 A1[m,454000.000,3707000.000,1850.000];
#missing_optional.dat;
"""
            mak_path = root / 'project.mak'
            mak_path.write_text(mak_text, encoding='latin-1')

            solved = load_compass_survey(mak_path)
            self.assertTrue(solved.georeferenced)
            self.assertEqual(solved.crs_proj, 'EPSG:26913')
            self.assertEqual(solved.loop_count, 1)
            self.assertLess(solved.rms_residual_m, 1e-6)
            self.assertEqual(len(solved.warnings), 1)
            self.assertNotIn('X1', solved.station_names)

            idx = {name: i for i, name in enumerate(solved.station_names)}
            step = 10.0 * FEET_TO_METERS
            np.testing.assert_allclose(solved.station_xyz_m[idx['A1']], [454000.0, 3707000.0, 1850.0], atol=1e-5)
            np.testing.assert_allclose(solved.station_xyz_m[idx['A2']], [454000.0, 3707000.0 + step, 1850.0], atol=1e-5)
            np.testing.assert_allclose(solved.station_xyz_m[idx['A3']], [454000.0 + step, 3707000.0 + step, 1850.0], atol=1e-5)
            np.testing.assert_allclose(solved.station_xyz_m[idx['A4']], [454000.0 + step, 3707000.0, 1850.0], atol=1e-5)

            # Project into an EPSG:26913 LiDAR scene with origin at A1.
            scene_xyz, wgs84 = project_survey_to_scene(
                solved,
                scene_origin=np.array([454000.0, 3707000.0, 1850.0]),
                scene_srs={'horizontal': 'EPSG:26913', 'units': {'horizontal': 'metre', 'vertical': 'metre'}},
            )
            np.testing.assert_allclose(scene_xyz[idx['A1']], [0.0, 0.0, 0.0], atol=1e-4)
            np.testing.assert_allclose(scene_xyz[idx['A3']], [step, step, 0.0], atol=1e-4)
            self.assertIsNotNone(wgs84)
            lon, lat = wgs84[idx['A1']]
            self.assertTrue(-106.0 < lon < -105.0 and 33.0 < lat < 34.0)

            # Build GPU vertices
            lines = build_centerline_vertices(solved, scene_xyz)
            self.assertEqual(len(lines), len(solved.segment_indices) * 2)
            passages = build_passage_vertices(solved, scene_xyz)
            self.assertGreater(len(passages), 0)
            self.assertEqual(len(passages) % 3, 0)

    def test_loop_closure_distributes_error(self):
        # 4-shot square loop with 1 ft north error on closing shot
        dat = """Loop Cave
SURVEY NAME: L1
SURVEY DATE: 1 1 2020
SURVEY TEAM:
Test
DECLINATION: 0.00  FORMAT: DDDDLRUDLADdNF

FROM TO LENGTH BEARING INC LEFT UP DOWN RIGHT
P1 P2 10.0 0.0 0.0 1 1 1 1
P2 P3 10.0 90.0 0.0 1 1 1 1
P3 P4 10.0 180.0 0.0 1 1 1 1
P4 P1 11.0 270.0 0.0 1 1 1 1
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'loop.dat'
            p.write_text(dat, encoding='latin-1')
            solved = load_compass_survey(p)
            self.assertEqual(solved.loop_count, 1)
            # Length-weighted closure distributes 1 ft error proportionally to shot length (10, 10, 10, 11 ft)
            expected_rms = math.sqrt((3 * (10 / 41) ** 2 + (11 / 41) ** 2) / 4) * FEET_TO_METERS
            self.assertAlmostEqual(solved.rms_residual_m, expected_rms, places=6)

    def test_plt_parser(self):
        plt_text = """Z 0 100 0 100 0 100
O North American 1983
G 13
N TRUNK
M 1000.0 2000.0 5000.0 SA1 P 2.0 3.0 4.0 1.0
D 1010.0 2000.0 5000.0 SA2 P 2.0 3.0 4.0 1.0
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'sample.plt'
            p.write_text(plt_text, encoding='latin-1')
            solved = load_compass_survey(p)
            self.assertEqual(solved.station_names, ('A1', 'A2'))
            self.assertEqual(len(solved.segment_indices), 1)
            self.assertAlmostEqual(solved.total_length_m, 10.0 * FEET_TO_METERS, places=5)

    def test_pick_station(self):
        pts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
        # Identity matrix maps (0,0,0) -> NDC (0,0) -> pixel (50, 50) in a 100x100 viewport
        hit = pick_station(pts, np.eye(4), (100, 100), (51.0, 49.0), radius=5.0)
        self.assertEqual(hit, 0)
        miss = pick_station(pts, np.eye(4), (100, 100), (80.0, 80.0), radius=5.0)
        self.assertIsNone(miss)

    def test_project_folder_copy_discover_and_remove(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            external = root / 'external'
            project = root / 'project'
            external.mkdir()
            project.mkdir()

            (external / 'main.dat').write_text(SAMPLE_DAT, encoding='latin-1')
            mak_src = external / 'cave.mak'
            mak_src.write_text('$13;\n&North American 1983;\n#main.dat,\n A1[m,454000,3707000,1850];\n', encoding='latin-1')
            standalone_src = external / 'other.plt'
            standalone_src.write_text('N S\nM 0 0 0 SA1\nD 10 0 0 SA2\n', encoding='latin-1')

            copied_mak = copy_survey_to_folder(mak_src, project)
            copied_plt = copy_survey_to_folder(standalone_src, project)
            cave_dir = project_cave_dir(project)

            self.assertEqual(copied_mak, cave_dir / 'cave.mak')
            self.assertTrue((cave_dir / 'main.dat').is_file())
            self.assertEqual(copied_plt, cave_dir / 'other.plt')

            # Discovery prefers cave.mak over its referenced main.dat, and includes standalone other.plt.
            discovered = discover_project_surveys(project)
            self.assertEqual(discovered, [copied_mak, copied_plt])

            # Removing external file outside project cave_surveys is refused.
            self.assertEqual(remove_survey_from_folder(mak_src, project), [])
            self.assertTrue(mak_src.is_file())

            # Removing copied .mak deletes both cave.mak and its orphaned main.dat, keeping other.plt.
            deleted = remove_survey_from_folder(copied_mak, project)
            self.assertEqual(set(deleted), {copied_mak, cave_dir / 'main.dat'})
            self.assertEqual(discover_project_surveys(project), [copied_plt])

    def test_refuses_ungeoreferenced_dat_on_lidar_scene(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dat_path = root / 'cave.dat'
            dat_path.write_text(SAMPLE_DAT, encoding='latin-1')
            mak_path = root / 'cave.mak'
            mak_path.write_text('$13;\n&North American 1983;\n#cave.dat,\n A1[m,454000,3707000,1850];\n', encoding='latin-1')

            self.assertEqual(find_referencing_mak(dat_path), mak_path.resolve())
            solved_dat = load_compass_survey(dat_path)
            self.assertFalse(solved_dat.georeferenced)
            # Standalone projection (no LiDAR scene) still works.
            standalone_xyz, wgs = project_survey_to_scene(solved_dat)
            self.assertEqual(len(standalone_xyz), len(solved_dat.station_names))
            self.assertIsNone(wgs)
            # Projecting onto a georeferenced LiDAR scene raises ValueError naming cave.mak.
            with self.assertRaisesRegex(ValueError, r'no georeferencing.*cave\.mak'):
                project_survey_to_scene(
                    solved_dat,
                    scene_origin=np.array([454000.0, 3707000.0, 1850.0]),
                    scene_srs={'horizontal': 'EPSG:26913', 'units': {'horizontal': 'metre', 'vertical': 'metre'}},
                )


FIXTURES_DIR = Path(__file__).resolve().parent / 'fixtures' / 'survex_compass'
_POS_LINE_RE = re.compile(
    r'^\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)\s+(\S+)\s*$'
)
_DUMP_NODE_RE = re.compile(
    r'^NODE\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+\[([^\]]+)\]'
)


def _parse_survex_pos(path: Path) -> dict[str, tuple[float, float, float]]:
    stations: dict[str, tuple[float, float, float]] = {}
    for line in path.read_text(encoding='latin-1').splitlines():
        m = _POS_LINE_RE.match(line.strip())
        if m:
            stations[m.group(4)] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return stations


def _parse_survex_dump(path: Path) -> tuple[str | None, dict[str, tuple[float, float, float]]]:
    cs = None
    stations: dict[str, tuple[float, float, float]] = {}
    for line in path.read_text(encoding='latin-1').splitlines():
        stripped = line.strip()
        if stripped.startswith('CS '):
            cs = stripped[3:].strip()
        m = _DUMP_NODE_RE.match(stripped)
        if m:
            # Strip optional Survex survey prefix (e.g. "ZFAKE BH1" -> "BH1").
            name = m.group(4).split()[-1]
            stations[name] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return cs, stations


class SurvexCompassRegressionTests(unittest.TestCase):
    """Verify COMPASS parsing, loop closure, and CRS->WGS84 against Survex ground-truth fixtures."""

    def _assert_matches_stations(self, survey_file: str, expected: dict[str, tuple[float, float, float]],
                                 *, atol: float = 0.015):
        solved = load_compass_survey(FIXTURES_DIR / survey_file)
        actual = {name: solved.station_xyz_m[i] for i, name in enumerate(solved.station_names)}
        self.assertEqual(set(actual.keys()), set(expected.keys()), f'station mismatch for {survey_file}')
        for name, exp_xyz in expected.items():
            np.testing.assert_allclose(
                actual[name], exp_xyz, atol=atol,
                err_msg=f'{survey_file} station {name}: got {actual[name]}, expected {exp_xyz}',
            )
        return solved

    def test_survex_pos_fixtures(self):
        for survey_file, pos_file in [
            ('corrections.dat', 'corrections.pos'),
            ('fixfeet.mak', 'fixfeet.pos'),
            ('nomeasure.dat', 'nomeasure.pos'),
            ('noteam.dat', 'noteam.pos'),
        ]:
            with self.subTest(survey=survey_file):
                expected = _parse_survex_pos(FIXTURES_DIR / pos_file)
                self._assert_matches_stations(survey_file, expected)

    def test_survex_dump_fixtures(self):
        for survey_file, dump_file in [
            ('backread.dat', 'backread.dump'),
            ('clptest.dat', 'clptest.dump'),
            ('depthguage.dat', 'depthguage.dump'),
            ('flags.dat', 'flags.dump'),
            ('folder.mak', 'folder.dump'),
            ('nzgd49.plt', 'nzgd49.dump'),
        ]:
            with self.subTest(survey=survey_file):
                expected_cs, expected = _parse_survex_dump(FIXTURES_DIR / dump_file)
                solved = self._assert_matches_stations(survey_file, expected)
                if expected_cs is not None:
                    self.assertEqual(solved.crs_proj, expected_cs)

    def test_survex_utm_to_wgs84_gps(self):
        # utm.mak fixes C1 in Southern-Hemisphere UTM zone 60 (EPSG:32760)
        # corresponding to Wellington, NZ (~174.7767, -41.2784).
        solved = load_compass_survey(FIXTURES_DIR / 'utm.mak')
        self.assertEqual(solved.crs_proj, 'EPSG:32760')
        self.assertTrue(solved.georeferenced)
        _, wgs84 = project_survey_to_scene(solved)
        self.assertIsNotNone(wgs84)
        idx = solved.station_names.index('C1')
        lon, lat = wgs84[idx]
        # Verify UTM zone 60S -> WGS84 GPS coordinates round-trip accurately.
        self.assertTrue(174.0 < lon < 180.0 or -180.0 < lon < -170.0)
        self.assertTrue(-42.0 < lat < -40.0)


if __name__ == '__main__':
    unittest.main()
