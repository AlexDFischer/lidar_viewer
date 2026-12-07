import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from terrain.full_resolution import VERTEX
from terrain.lidar_classes import PALETTE
from terrain.sinkhole_colormaps import colormap_rgb, depth_to_rgb
from terrain.sinkholes import (
    build_dem, build_dem_mesh, cached_dem, compute_hillshade, extract_sinkholes, fill_depressions,
    load_dem_data, rasterize_dem, run_qgis_add, sanitized_qgis_env,
)
from terrain.viewer_config import SINKHOLE_COLORMAPS, SINKHOLE_DEFAULTS


class SinkholeTests(unittest.TestCase):
    def test_colormaps_and_log_depth_scaling(self):
        for name in SINKHOLE_COLORMAPS:
            table = colormap_rgb(name)
            self.assertEqual(table.shape, (256, 3))
            self.assertEqual(table.dtype, np.uint8)
        rgb = depth_to_rgb([0.1, 0.3, np.sqrt(0.3 * 6.0), 6.0, 20.0], 0.3, 6.0, 'rainbow_4_reverse')
        table = colormap_rgb('rainbow_4_reverse')
        np.testing.assert_array_equal(rgb[0], table[0])
        np.testing.assert_array_equal(rgb[1], table[0])
        np.testing.assert_array_equal(rgb[3], table[255])
        np.testing.assert_array_equal(rgb[4], table[255])
        # Midpoint in log space sqrt(0.3 * 6.0) maps to index 128.
        np.testing.assert_array_equal(rgb[2], table[128])

    def test_fill_depressions_and_nodata_handling(self):
        dem = np.full((9, 9), 10.0, dtype=np.float32)
        # Exterior NoData corner (rotated tile margin) must drain cleanly.
        dem[0, 0] = np.nan
        dem[0, 1] = np.nan
        dem[1, 0] = np.nan
        # Deep sinkhole (center at (4, 4)) containing an interior NoData cell at (4, 5).
        dem[3:6, 3:6] = 8.0
        dem[4, 4] = 5.0
        dem[4, 5] = np.nan
        # Shallow depression at (7, 7) with depth 0.2.
        dem[7, 7] = 9.8

        filled = fill_depressions(dem)
        np.testing.assert_array_equal(np.isnan(filled), np.isnan(dem))
        # Interior NoData must not drain the sinkhole: (4, 4) fills to 10.0 (depth 5.0).
        self.assertAlmostEqual(float(filled[4, 4]), 10.0, places=5)
        self.assertAlmostEqual(float(filled[3, 3]), 10.0, places=5)
        self.assertAlmostEqual(float(filled[7, 7]), 10.0, places=5)

        depth, count = extract_sinkholes(dem, resolution=1.0, min_depth=0.3, min_area=0.0)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(float(depth[4, 4]), 5.0, places=5)
        self.assertAlmostEqual(float(depth[3, 3]), 2.0, places=5)
        # Shallow depression (0.2 < 0.3) is filtered out.
        self.assertEqual(float(depth[7, 7]), 0.0)
        self.assertEqual(float(depth[4, 5]), 0.0)

    def test_dem_mesh_no_bridging_across_blank_cells_and_coloring(self):
        dem_z = np.array([
            [12.0, 10.0, 10.0, 10.0],
            [10.0,  6.0, np.nan, 10.0],
            [10.0, 10.0, 10.0, 10.0],
        ], dtype=np.float32)
        dem_cls = np.array([
            [2, 2, 2, 9],
            [2, 2, 0, 9],
            [2, 2, 9, 9],
        ], dtype=np.uint8)
        dem_depth = np.zeros_like(dem_z)
        dem_depth[1, 1] = 4.0  # spill_elevation = 6.0 + 4.0 = 10.0

        verts, tri_count, blocks = build_dem_mesh(
            dem_z, dem_cls, dem_depth, 0.0, 0.0, 1.0, PALETTE, SINKHOLE_DEFAULTS,
        )
        # 6 quads total: 2 full quads (4 tris) + 4 quads each missing cell (1, 2) (4 tris) = 8 tris.
        self.assertEqual(tri_count, 8)
        self.assertEqual(len(verts), 24)
        self.assertEqual(int(blocks.ends[-1]), 8)

        # No vertex should have NaN coordinates (never bridged across blank cell).
        self.assertFalse(np.any(np.isnan(verts['xyz'])))

        palette_rgb = np.frombuffer(PALETTE, dtype=np.uint8).reshape(256, 4)[:, :3]
        tris = verts.reshape(tri_count, 3)
        sink_tris = 0
        non_sink_tris = 0
        saw_above_rim = False
        for tri in tris:
            # All 3 vertices of a face carry the same flat classification RGB for non-sinkhole regions.
            np.testing.assert_array_equal(tri['rgba'][0], tri['rgba'][1])
            np.testing.assert_array_equal(tri['rgba'][0], tri['rgba'][2])
            self.assertIn(tuple(tri['rgba'][0, :3]), (tuple(palette_rgb[2]), tuple(palette_rgb[9])))
            touches_pit = any(abs(v[0] - 1.5) < 1e-4 and abs(v[1] - 1.5) < 1e-4 for v in tri['xyz'])
            if touches_pit:
                sink_tris += 1
                # Each vertex's depth is spill (10.0) - z: +4.0 at pit, 0.0 at rim, -2.0 above rim at (0, 0).
                for xyz, depth in zip(tri['xyz'], tri['depth']):
                    self.assertAlmostEqual(float(depth), 10.0 - float(xyz[2]), places=5)
                    if depth < -1.5:
                        saw_above_rim = True
            else:
                non_sink_tris += 1
                np.testing.assert_array_equal(tri['depth'], np.full(3, -1.0, dtype=np.float32))
        self.assertGreater(sink_tris, 0)
        self.assertGreater(non_sink_tris, 0)
        self.assertTrue(saw_above_rim)

    def test_build_dem_worker_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            vertices_path = Path(folder) / 'tile.bin'
            # 7x7 grid at 1m spacing with a 2m-deep sinkhole in the middle, plus a high-veg canopy point.
            xs, ys = np.meshgrid(np.arange(7, dtype=np.float32) + 0.5, np.arange(7, dtype=np.float32) + 0.5)
            zs = np.full_like(xs, 10.0)
            zs[3, 3] = 8.0
            cls = np.full(xs.size, 2, dtype=np.uint8)

            pts = np.zeros(xs.size + 1, dtype=VERTEX)
            pts['xyz'][:xs.size, 0] = xs.ravel()
            pts['xyz'][:xs.size, 1] = ys.ravel()
            pts['xyz'][:xs.size, 2] = zs.ravel()
            pts['classification'][:xs.size] = cls
            # High-veg point (class 5) lower than ground at (1, 1) — must be ignored by default classifications.
            pts['xyz'][-1] = (1.5, 1.5, 1.0)
            pts['classification'][-1] = 5
            pts.tofile(vertices_path)

            info = {
                'count': len(pts),
                'origin': [0.0, 0.0, 0.0],
                'bounds': [0.0, 0.0, 1.0, 7.0, 7.0, 10.0],
            }
            path, sinkholes, triangles = build_dem(vertices_path, info, SINKHOLE_DEFAULTS)
            self.assertTrue(path.is_file())
            self.assertEqual(sinkholes, 1)
            self.assertEqual(triangles, 6 * 6 * 2)
            self.assertEqual(cached_dem(path), (1, 72))

            data = load_dem_data(path)
            self.assertAlmostEqual(float(data['dem_z'][1, 1]), 10.0, places=5)
            self.assertAlmostEqual(float(data['dem_depth'][3, 3]), 2.0, places=5)

            # Verify CLI subprocess protocol returns cached result cleanly.
            viewer_dir = Path(__file__).resolve().parents[1]
            result = subprocess.run(
                [sys.executable, '-m', 'terrain.sinkholes', str(vertices_path),
                 json.dumps(info), json.dumps(SINKHOLE_DEFAULTS)],
                cwd=viewer_dir, capture_output=True, text=True, check=True,
            )
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(payload['sinkholes'], 1)
            self.assertEqual(payload['triangles'], 72)
            self.assertEqual(Path(payload['dem']), path)

    def test_geotiff_export_to_dem_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vertices_path = root / 'tile.bin'
            dem_dir = root / 'qgis_dems'
            # 4x3 grid (nx=4, ny=3) with a non-zero world origin and one NoData cell at (row=2, col=3).
            pts_list = []
            for row in range(3):
                for col in range(4):
                    if (row, col) == (2, 3):
                        continue
                    pts_list.append((col + 0.5, row + 0.5, float(row * 10 + col)))
            pts = np.zeros(len(pts_list), dtype=VERTEX)
            for i, (x, y, z) in enumerate(pts_list):
                pts['xyz'][i] = (x, y, z)
                pts['classification'][i] = 2
            pts.tofile(vertices_path)

            origin = [500_000.0, 3_500_000.0, 1000.0]
            info = {
                'count': len(pts),
                'origin': origin,
                'bounds': [origin[0], origin[1], origin[2],
                           origin[0] + 4.0, origin[1] + 3.0, origin[2] + 23.0],
            }
            srs = {'horizontal': 'EPSG:32613'}

            # Build DEM cache without dem_folder first, then export via CLI with --dem-folder (cache hit path).
            build_dem(vertices_path, info, SINKHOLE_DEFAULTS)
            self.assertFalse(dem_dir.exists())

            viewer_dir = Path(__file__).resolve().parents[1]
            subprocess.run(
                [sys.executable, '-m', 'terrain.sinkholes', str(vertices_path),
                 json.dumps(info), json.dumps(SINKHOLE_DEFAULTS),
                 '--dem-folder', str(dem_dir), '--tile-name', 'USGS_tile_01',
                 '--srs', json.dumps(srs)],
                cwd=viewer_dir, capture_output=True, text=True, check=True,
            )
            tif = dem_dir / 'USGS_tile_01.tif'
            self.assertTrue(tif.is_file())

            gdalinfo = Path(sys.prefix) / 'bin/gdalinfo'
            if gdalinfo.is_file():
                meta = json.loads(subprocess.run(
                    [str(gdalinfo), '-json', '-stats', str(tif)],
                    capture_output=True, text=True, check=True,
                ).stdout)
                self.assertEqual(meta['size'], [4, 3])
                self.assertEqual(meta['geoTransform'], [500_000.0, 1.0, 0.0, 3_500_003.0, 0.0, -1.0])
                self.assertIn('UTM zone 13N', meta['coordinateSystem']['wkt'])
                band = meta['bands'][0]
                self.assertEqual(band['type'], 'Float32')
                self.assertEqual(band['minimum'], 1000.0)
                # With default 1x1+adj4, populated cells keep their own min Z (max = 1022.0) and (2, 3) fills from adj4.
                self.assertEqual(band['maximum'], 1022.0)

    def test_hillshade_generation_and_geotiff_export(self):
        dem_z = np.full((7, 7), 10.0, dtype=np.float32)
        dem_z[3, 3] = 7.0
        dem_z[0, 0] = np.nan
        dem_depth = np.zeros_like(dem_z)
        dem_depth[3, 3] = 3.0

        rgb = compute_hillshade(dem_z, dem_depth, 1.0, SINKHOLE_DEFAULTS)
        self.assertEqual(rgb.shape, (7, 7, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        # Center sinkhole pixel is color-coded by log depth (3.0m).
        expected_sink = depth_to_rgb([3.0], 0.3, 6.0, 'rainbow_4_reverse')[0]
        np.testing.assert_array_equal(rgb[3, 3], expected_sink)
        # NoData pixel (row=0 in south-up -> row=6 in north-up) is black.
        np.testing.assert_array_equal(rgb[6, 0], [0, 0, 0])
        # Flat non-sinkhole pixel is grayscale (R == G == B > 0).
        self.assertEqual(int(rgb[0, 6, 0]), int(rgb[0, 6, 1]))
        self.assertEqual(int(rgb[0, 6, 1]), int(rgb[0, 6, 2]))
        self.assertGreater(int(rgb[0, 6, 0]), 0)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vertices_path = root / 'tile.bin'
            hs_dir = root / 'hillshades'
            xs, ys = np.meshgrid(np.arange(7, dtype=np.float32) + 0.5, np.arange(7, dtype=np.float32) + 0.5)
            zs = np.full_like(xs, 10.0)
            zs[3, 3] = 7.0
            pts = np.zeros(xs.size, dtype=VERTEX)
            pts['xyz'][:, 0] = xs.ravel()
            pts['xyz'][:, 1] = ys.ravel()
            pts['xyz'][:, 2] = zs.ravel()
            pts['classification'] = 2
            pts.tofile(vertices_path)

            origin = [500_000.0, 3_500_000.0, 1000.0]
            info = {
                'count': len(pts),
                'origin': origin,
                'bounds': [origin[0], origin[1], origin[2] + 7.0,
                           origin[0] + 7.0, origin[1] + 7.0, origin[2] + 10.0],
            }
            srs = {'horizontal': 'EPSG:32613'}
            viewer_dir = Path(__file__).resolve().parents[1]
            result = subprocess.run(
                [sys.executable, '-m', 'terrain.sinkholes', str(vertices_path),
                 json.dumps(info), json.dumps(SINKHOLE_DEFAULTS),
                 '--hillshade-folder', str(hs_dir), '--tile-name', 'USGS_tile_02',
                 '--srs', json.dumps(srs)],
                cwd=viewer_dir, capture_output=True, text=True, check=True,
            )
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            tif = Path(payload['hillshade'])
            self.assertEqual(tif, hs_dir / 'USGS_tile_02_hillshade.tif')
            self.assertTrue(tif.is_file())

            gdalinfo = Path(sys.prefix) / 'bin/gdalinfo'
            if gdalinfo.is_file():
                meta = json.loads(subprocess.run(
                    [str(gdalinfo), '-json', str(tif)],
                    capture_output=True, text=True, check=True,
                ).stdout)
                self.assertEqual(meta['size'], [7, 7])
                self.assertEqual(meta['geoTransform'], [500_000.0, 1.0, 0.0, 3_500_007.0, 0.0, -1.0])
                self.assertEqual(len(meta['bands']), 3)
                self.assertTrue(all(band['type'] == 'Byte' for band in meta['bands']))
                self.assertIn('UTM zone 13N', meta['coordinateSystem']['wkt'])

    def test_hillshade_script_execution_and_sanitized_env(self):
        env = sanitized_qgis_env({
            'PATH': f'{Path(sys.prefix) / "bin"}:/usr/bin:/bin',
            'LD_LIBRARY_PATH': '/conda/lib',
            'GDAL_DATA': '/conda/share/gdal',
            'PROJ_LIB': '/conda/share/proj',
            'PYTHONPATH': '/conda/python',
            'CONDA_PREFIX': '/conda',
            'HOME': '/home/tester',
        })
        self.assertNotIn('GDAL_DATA', env)
        self.assertNotIn('PROJ_LIB', env)
        self.assertNotIn('PYTHONPATH', env)
        self.assertNotIn('CONDA_PREFIX', env)
        self.assertNotIn(str((Path(sys.prefix) / 'bin').resolve()), env['PATH'])
        self.assertEqual(env['HOME'], '/home/tester')

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            record = root / 'received.json'
            script = root / 'custom_qgis.py'
            script.write_text(
                f'import json, pathlib, sys\npathlib.Path({str(record)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")\n',
                encoding='utf-8',
            )
            fake_tif = root / 'tile_hillshade.tif'
            fake_tif.write_bytes(b'tif')
            fake_gj = root / 'tile.geojson'
            fake_gj.write_text('{}', encoding='utf-8')
            qgis_cfg = {
                'project_file': str(root / 'map.qgz'),
                'script': str(script),
                'hillshades_group': 'hs',
                'sinkholes_group': 'sh',
                'sinkholes_style_file': '',
                'python_path': None,
            }
            run_qgis_add(qgis_cfg, hillshade_path=fake_tif, sinkholes_path=fake_gj, python_executable=sys.executable)
            argv = json.loads(record.read_text(encoding='utf-8'))
            self.assertIn('--project', argv)
            self.assertIn('--hillshades', argv)
            self.assertIn(str(fake_tif), argv)
            self.assertIn('--sinkholes', argv)
            self.assertIn(str(fake_gj), argv)

            failing = root / 'fail.py'
            failing.write_text('import sys\nsys.exit("boom")\n', encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                run_qgis_add({**qgis_cfg, 'script': str(failing)}, hillshade_path=fake_tif,
                             python_executable=sys.executable)

        # Verify the unified QGIS script compiles cleanly and accepts CLI flags.
        examples_dir = Path(__file__).resolve().parents[1] / 'examples'
        example = examples_dir / 'add_to_qgis.py'
        source = example.read_text(encoding='utf-8')
        compile(source, str(example), 'exec')
        for token in ('--project', '--hillshades', '--sinkholes', '--sinkholes-style', '--qgis-python-path'):
            self.assertIn(token, source)
        self.assertTrue((examples_dir / 'sinkholes_layer_style.qml').is_file())

    def test_sinkholes_geojson_export_and_combined_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vertices_path = root / 'tile.bin'
            hs_dir = root / 'hillshades'
            sh_dir = root / 'sinkholes'
            xs, ys = np.meshgrid(np.arange(7, dtype=np.float32) + 0.5, np.arange(7, dtype=np.float32) + 0.5)
            zs = np.full_like(xs, 10.0)
            zs[3, 3] = 7.0  # 3.0m deep sinkhole at center
            pts = np.zeros(xs.size, dtype=VERTEX)
            pts['xyz'][:, 0] = xs.ravel()
            pts['xyz'][:, 1] = ys.ravel()
            pts['xyz'][:, 2] = zs.ravel()
            pts['classification'] = 2
            pts.tofile(vertices_path)

            origin = [500_000.0, 3_500_000.0, 1000.0]
            info = {
                'count': len(pts),
                'origin': origin,
                'bounds': [origin[0], origin[1], origin[2] + 7.0,
                           origin[0] + 7.0, origin[1] + 7.0, origin[2] + 10.0],
            }
            srs = {'horizontal': 'EPSG:32613'}
            viewer_dir = Path(__file__).resolve().parents[1]
            result = subprocess.run(
                [sys.executable, '-m', 'terrain.sinkholes', str(vertices_path),
                 json.dumps(info), json.dumps(SINKHOLE_DEFAULTS),
                 '--hillshade-folder', str(hs_dir),
                 '--sinkholes-folder', str(sh_dir),
                 '--tile-name', 'USGS_tile_03',
                 '--srs', json.dumps(srs)],
                cwd=viewer_dir, capture_output=True, text=True, check=True,
            )
            payload = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertTrue(Path(payload['hillshade']).is_file())
            geojson_path = Path(payload['sinkholes_geojson'])
            self.assertEqual(geojson_path, sh_dir / 'USGS_tile_03.geojson')
            self.assertTrue(geojson_path.is_file())

            doc = json.loads(geojson_path.read_text(encoding='utf-8'))
            self.assertEqual(doc['type'], 'FeatureCollection')
            self.assertEqual(len(doc['features']), 2)  # Folder feature + 1 sinkhole point
            self.assertEqual(doc['features'][0]['properties']['class'], 'Folder')
            feat = doc['features'][1]
            self.assertEqual(feat['geometry']['type'], 'Point')
            lon, lat = feat['geometry']['coordinates']
            self.assertAlmostEqual(lon, -105.0, places=2)
            self.assertAlmostEqual(lat, 31.635, places=2)
            props = feat['properties']
            # With default 1x1+adj4, populated cells stay crisp so the pit at (3, 3) is 1.0w x 1.0l.
            self.assertEqual(props['title'], 'sinkhole 3.0d 1.0w 1.0l')
            self.assertIn('depth: 3.0m', props['notes'])
            self.assertIn('elevation: 1010.0m', props['notes'])
            self.assertTrue(props['marker-color'].startswith('#'))
            self.assertEqual(len(props['marker-color']), 7)
            self.assertTrue(props['icon'].endswith('.png'))
            self.assertAlmostEqual(props['depth'], 3.0, places=3)

    def test_rasterize_methods(self):
        with tempfile.TemporaryDirectory() as folder:
            vertices_path = Path(folder) / 'tile.bin'
            # 3x3 grid: populated everywhere except (1, 1) (empty center) and (2, 2) (empty corner).
            # (0, 1) has z=5.0, all other populated cells have z=10.0.
            coords = [
                (0.5, 0.5, 10.0), (1.5, 0.5, 5.0), (2.5, 0.5, 10.0),
                (0.5, 1.5, 10.0),                  (2.5, 1.5, 10.0),
                (0.5, 2.5, 10.0), (1.5, 2.5, 10.0),
            ]
            pts = np.zeros(len(coords), dtype=VERTEX)
            for i, (x, y, z) in enumerate(coords):
                pts['xyz'][i] = (x, y, z)
                pts['classification'][i] = 2
            pts.tofile(vertices_path)
            info = {'count': len(pts), 'origin': [0.0, 0.0, 0.0], 'bounds': [0.0, 0.0, 5.0, 3.0, 3.0, 10.0]}

            z_1x1, _, _, _ = rasterize_dem(vertices_path, info, 1.0, [2], method='1x1')
            self.assertTrue(np.isnan(z_1x1[1, 1]))
            self.assertTrue(np.isnan(z_1x1[2, 2]))
            self.assertEqual(float(z_1x1[0, 0]), 10.0)

            z_adj4, _, _, _ = rasterize_dem(vertices_path, info, 1.0, [2], method='1x1+adj4')
            # Empty center (1, 1) fills from orthogonal neighbor (0, 1) = 5.0; populated (0, 0) stays untouched at 10.0.
            self.assertEqual(float(z_adj4[1, 1]), 5.0)
            self.assertEqual(float(z_adj4[2, 2]), 10.0)
            self.assertEqual(float(z_adj4[0, 0]), 10.0)

            z_circ, _, _, _ = rasterize_dem(vertices_path, info, 1.0, [2], method='circle_sqrt2')
            # Circular radius dilates (0, 1)=5.0 into populated neighbor (0, 0) as well.
            self.assertEqual(float(z_circ[1, 1]), 5.0)
            self.assertEqual(float(z_circ[0, 0]), 5.0)


if __name__ == '__main__':
    unittest.main()
