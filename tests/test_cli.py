from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yale.aws_credentials as auth
import yale.cli as cli


CLI_EXPORT = {
    'Version': 1,
    'AccessKeyId': 'sensitive-key',
    'SecretAccessKey': 'sensitive-secret',
    'SessionToken': 'sensitive-token',
    'Expiration': '2026-12-20T06:00:00Z',
}


def fake_subprocess_run(login_code=0, export_payload=CLI_EXPORT):
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        if 'export-credentials' in command:
            return subprocess.CompletedProcess(command, 0, json.dumps(export_payload).encode())
        return subprocess.CompletedProcess(command, login_code)

    return calls, runner


class CliAwsLoginTests(unittest.TestCase):
    def test_console_login_verifies_credentials_saves_profile_and_hides_secrets(self):
        calls, runner = fake_subprocess_run()
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login', '--profile', 'survey', '--region', 'us-west-2'])
            saved_profile = auth.selected_profile()

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), '')
        self.assertIn('Credentials available from AWS profile survey.', stdout.getvalue())
        self.assertIn(CLI_EXPORT['Expiration'], stdout.getvalue())
        self.assertNotIn('sensitive', stdout.getvalue())
        self.assertEqual(
            calls[0][0],
            ['/usr/bin/aws', 'login', '--region', 'us-west-2', '--profile', 'survey', '--no-cli-pager'],
        )
        self.assertNotIn('capture_output', calls[0][1])
        self.assertIn('export-credentials', calls[1][0])
        self.assertEqual(saved_profile, 'survey')

    def test_sso_login_and_no_save_profile(self):
        calls, runner = fake_subprocess_run()
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login', '--profile', 'sso-user', '--sso', '--no-save-profile'])
            saved_exists = auth.profile_file().exists()

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), '')
        self.assertEqual(
            calls[0][0],
            ['/usr/bin/aws', 'sso', 'login', '--profile', 'sso-user', '--no-cli-pager'],
        )
        self.assertFalse(saved_exists)

    def test_aws_profile_env_override_is_used_and_not_saved(self):
        calls, runner = fake_subprocess_run()
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory, 'AWS_PROFILE': 'env-profile'}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])
            saved_exists = auth.profile_file().exists()

        self.assertEqual(code, 0)
        self.assertIn('--profile', calls[0][0])
        self.assertEqual(calls[0][0][calls[0][0].index('--profile') + 1], 'env-profile')
        self.assertFalse(saved_exists)

    def test_region_with_sso_is_rejected(self):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exited:
            cli.main(['aws', 'login', '--sso', '--region', 'us-west-2'])
        self.assertEqual(exited.exception.code, 2)
        self.assertIn('--region cannot be used with --sso', stderr.getvalue())

    def test_env_credentials_block_profile_login(self):
        stdout, stderr = StringIO(), StringIO()
        env = {'AWS_ACCESS_KEY_ID': 'test-id', 'AWS_SECRET_ACCESS_KEY': 'test-secret'}
        with (patch.dict(os.environ, env, clear=True),
              patch.object(subprocess, 'run') as run,
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])

        self.assertEqual(code, 1)
        run.assert_not_called()
        self.assertIn('environment variables are set', stderr.getvalue())

    def test_failed_login_returns_error_and_does_not_save_profile(self):
        _calls, runner = fake_subprocess_run(login_code=1)
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login', '--profile', 'survey'])
            saved_exists = auth.profile_file().exists()

        self.assertEqual(code, 1)
        self.assertIn('AWS browser sign-in failed', stderr.getvalue())
        self.assertFalse(saved_exists)

    def test_keyboard_interrupt_returns_130(self):
        stderr = StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=KeyboardInterrupt),
              redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])

        self.assertEqual(code, 130)
        self.assertIn('cancelled', stderr.getvalue())

    def test_repo_cache_is_refused(self):
        stderr = StringIO()
        env = {'AWS_LOGIN_CACHE_DIRECTORY': str(Path(auth.__file__).parent)}
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, env, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run') as run,
              redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])

        self.assertEqual(code, 1)
        run.assert_not_called()
        self.assertIn('outside the YALE repository', stderr.getvalue())

    def test_aws_login_does_not_import_native_viewer(self):
        _calls, runner = fake_subprocess_run()
        saved_native = sys.modules.pop('yale.native_viewer', None)
        try:
            with (TemporaryDirectory() as directory,
                  patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
                  patch.object(Path, 'home', return_value=Path(directory)),
                  patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
                  patch.object(subprocess, 'run', side_effect=runner),
                  redirect_stdout(StringIO())):
                code = cli.main(['aws', 'login', '--no-save-profile'])
            self.assertEqual(code, 0)
            self.assertNotIn('yale.native_viewer', sys.modules)
        finally:
            if saved_native is not None:
                sys.modules['yale.native_viewer'] = saved_native

    def test_viewer_subcommand_dispatches_to_native_viewer(self):
        with patch('yale.native_viewer.main', return_value=0) as viewer_main:
            code = cli.main(['viewer', '--tile-dir', '/tmp/tiles'])
        self.assertEqual(code, 0)
        viewer_main.assert_called_once_with(['--tile-dir', '/tmp/tiles'])

    def test_missing_subcommand_exits_with_usage_without_importing_viewer(self):
        stderr = StringIO()
        saved_native = sys.modules.pop('yale.native_viewer', None)
        try:
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as exited:
                cli.main([])
            self.assertEqual(exited.exception.code, 2)
            self.assertIn('COMMAND', stderr.getvalue())
            self.assertNotIn('yale.native_viewer', sys.modules)
        finally:
            if saved_native is not None:
                sys.modules['yale.native_viewer'] = saved_native

    def test_bin_yale_works_via_symlink_without_pixi_env(self):
        repo_root = Path(__file__).resolve().parents[1]
        launcher = repo_root / 'bin' / 'yale'
        with TemporaryDirectory() as directory:
            symlink = Path(directory) / 'yale'
            symlink.symlink_to(launcher)
            env = {'PATH': '/usr/bin:/bin'}
            result = subprocess.run(
                [str(symlink), 'aws', 'login', '--help'],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('usage: yale aws login', result.stdout)

    def test_bin_yale_falls_back_to_dev_pixi_env(self):
        repo_root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bin').mkdir()
            launcher = root / 'bin' / 'yale'
            shutil.copy2(repo_root / 'bin' / 'yale', launcher)
            (root / 'src').symlink_to(repo_root / 'src')
            dev_bin = root / '.pixi' / 'envs' / 'dev' / 'bin'
            dev_bin.mkdir(parents=True)
            (dev_bin / 'python').symlink_to(sys.executable)
            result = subprocess.run(
                [str(launcher), 'aws', 'login', '--help'],
                cwd=directory,
                env={'PATH': '/usr/bin:/bin'},
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('usage: yale aws login', result.stdout)

    def test_bin_yale_fails_when_no_pixi_env_exists(self):
        repo_root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bin').mkdir()
            launcher = root / 'bin' / 'yale'
            shutil.copy2(repo_root / 'bin' / 'yale', launcher)
            result = subprocess.run(
                [str(launcher), '--help'],
                cwd=directory,
                env={'PATH': '/usr/bin:/bin'},
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Pixi environment not found', result.stderr)
        self.assertIn('pixi install --locked', result.stderr)


class CliDownloadPointCloudsTests(unittest.TestCase):
    def test_parse_wgs84_point_handles_whitespace_and_rejects_invalid(self):
        from yale.downloads import parse_wgs84_point

        self.assertEqual(parse_wgs84_point('32.0446, -104.7239'), (-104.7239, 32.0446))
        self.assertEqual(parse_wgs84_point('  32.0446  ,   -104.7239  '), (-104.7239, 32.0446))
        self.assertEqual(parse_wgs84_point('  32.0446   -104.7239\t'), (-104.7239, 32.0446))
        self.assertEqual(parse_wgs84_point('32.0446°, -104.7239°'), (-104.7239, 32.0446))
        for bad in ('', '32.0446', '32.0, -104.0, 5.0', '91.0, 0.0', '0.0, 181.0', 'abc, def'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_wgs84_point(bad)

    def test_rect_intersects_polygon_handles_concave_and_diagonal_shapes(self):
        from yale.downloads import rect_intersects_polygon

        # L-shaped concave polygon in (lon, lat):
        # covers [0, 2] x [0, 2] except the upper-right [1, 2] x [1, 2] notch.
        l_shape = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)]
        self.assertTrue(rect_intersects_polygon((0.2, 0.2, 0.8, 0.8), l_shape))
        self.assertTrue(rect_intersects_polygon((1.2, 0.2, 1.8, 0.8), l_shape))
        # Tile strictly inside the concave notch does NOT intersect the polygon.
        self.assertFalse(rect_intersects_polygon((1.1, 1.1, 1.9, 1.9), l_shape))
        # Tile completely containing the polygon intersects.
        self.assertTrue(rect_intersects_polygon((-1.0, -1.0, 3.0, 3.0), l_shape))
        # Disjoint tile outside AABB.
        self.assertFalse(rect_intersects_polygon((3.0, 3.0, 4.0, 4.0), l_shape))

    def test_polygon_filter_and_dry_run_with_settings_and_overrides(self):
        from yale.downloads import FREE_PROVIDER, PROVIDERS, DownloadTile

        # Triangle covering bottom-left of [0, 2] x [0, 2]
        tile_hit = DownloadTile('hit.laz', 'https://example.usgs.gov/hit.laz', 1024 * 1024, 'Hit',
                                (0.0, 0.0, 0.5, 0.5))
        tile_miss = DownloadTile('miss.laz', 'https://example.usgs.gov/miss.laz', 2 * 1024 * 1024, 'Miss',
                                 (1.5, 1.5, 2.0, 2.0))

        class FakePublic:
            label = 'USGS National Map (free)'
            downloaded = []

            def search(self, bounds):
                return [tile_hit, tile_miss], False

            def download(self, tile, directory, progress):
                self.downloaded.append((tile.name, directory))
                return directory / tile.name

        fake = FakePublic()
        stdout, stderr = StringIO(), StringIO()
        with TemporaryDirectory() as tmp:
            settings_file = Path(tmp) / 'custom.yaml'
            settings_file.write_text('downloads:\n  point_cloud_method: usgs-public\n', encoding='utf-8')
            with (patch.dict(PROVIDERS, {FREE_PROVIDER: lambda: fake}),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                code = cli.main([
                    'download-point-clouds',
                    '--settings', str(settings_file),
                    '--dry-run',
                    '0.0, 0.0', '0.0, 2.0', '2.0, 0.0',
                ])

        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(stdout.getvalue().strip(), 'hit.laz')
        self.assertEqual(fake.downloaded, [])

    def test_paid_download_requires_confirmation_and_respects_yes_and_settings(self):
        from yale.downloads import PAID_PROVIDER, PROVIDERS, DownloadTile, paid_ledger

        tile = DownloadTile('paid.laz', 'Projects/Test/LAZ/paid.laz', 2 * 1024**2, 'Paid',
                            (-104.8, 32.0, -104.7, 32.1))

        class FakePaid:
            label = 'USGS S3 (Requester Pays)'

            def __init__(self):
                self.downloaded = []

            def search(self, bounds):
                return [tile], False

            def download(self, tile_obj, directory, progress):
                self.downloaded.append((tile_obj.name, directory))
                return directory / tile_obj.name

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            xdg = root / 'xdg'
            out_dir = root / 'out'
            settings_file = root / 'settings.yaml'
            settings_file.write_text(
                'downloads:\n'
                '  point_cloud_method: usgs-requester-pays\n'
                '  aws_monthly_usd_limit: 3.5\n'
                '  aws_monthly_gib_limit: 15.0\n'
                '  aws_usd_per_gib: 0.10\n',
                encoding='utf-8',
            )

            # Non-interactive without --yes fails without downloading.
            fake = FakePaid()
            stdout, stderr = StringIO(), StringIO()
            with (patch.dict(os.environ, {'XDG_CONFIG_HOME': str(xdg)}, clear=False),
                  patch.dict(PROVIDERS, {PAID_PROVIDER: lambda: fake}),
                  patch.object(sys.stdin, 'isatty', return_value=False),
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                code = cli.main([
                    'download-point-clouds',
                    '--settings', str(settings_file),
                    '-o', str(out_dir),
                    '32.05, -104.75',
                ])
                ledger_usd = paid_ledger().settings()['monthly_usd']

            self.assertEqual(code, 1)
            self.assertEqual(fake.downloaded, [])
            self.assertIn('requires confirmation', stderr.getvalue())
            self.assertEqual(ledger_usd, 3.5)

            # With --yes, downloads to -o directory and prints output path.
            fake2 = FakePaid()
            stdout2, stderr2 = StringIO(), StringIO()
            with (patch.dict(os.environ, {'XDG_CONFIG_HOME': str(xdg)}, clear=False),
                  patch.dict(PROVIDERS, {PAID_PROVIDER: lambda: fake2}),
                  redirect_stdout(stdout2), redirect_stderr(stderr2)):
                code2 = cli.main([
                    'download-point-clouds',
                    '--settings', str(settings_file),
                    '-o', str(out_dir),
                    '--yes',
                    '32.05, -104.75',
                ])

            self.assertEqual(code2, 0, stderr2.getvalue())
            self.assertEqual(fake2.downloaded, [('paid.laz', out_dir.resolve())])
            self.assertEqual(stdout2.getvalue().strip(), str(out_dir.resolve() / 'paid.laz'))

    def test_download_point_clouds_does_not_import_native_viewer(self):
        from yale.downloads import FREE_PROVIDER, PROVIDERS

        class EmptyPublic:
            label = 'USGS National Map (free)'

            def search(self, bounds):
                return [], False

        saved_native = sys.modules.pop('yale.native_viewer', None)
        try:
            with (patch.dict(PROVIDERS, {FREE_PROVIDER: lambda: EmptyPublic()}),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                code = cli.main(['download-point-clouds', '-m', FREE_PROVIDER, '32.05, -104.75'])
            self.assertEqual(code, 0)
            self.assertNotIn('yale.native_viewer', sys.modules)
        finally:
            if saved_native is not None:
                sys.modules['yale.native_viewer'] = saved_native


class CliDemAndSinkholesTests(unittest.TestCase):
    def test_dem_and_hillshade_sinkholes_point_cloud_input(self):
        import numpy as np
        import yale.sinkholes as sinkholes

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            tile = root / 'sample.laz'
            tile.write_bytes(b'LASF' + b'\x00' * 300)
            settings_file = root / 'settings.yaml'
            settings_file.write_text(
                'dem_folder: custom_dems/\n'
                'hillshade_folder: custom_hs/\n'
                'sinkholes_folder: custom_sh/\n'
                'qgis:\n'
                '  project_file: map.qgz\n',
                encoding='utf-8',
            )

            dem_npz = root / 'cache' / 'sample.dem.npz'
            fake_dem_data = {
                'dem_z': np.zeros((4, 4), dtype=np.float32),
                'dem_depth': np.zeros((4, 4), dtype=np.float32),
                'x_min': 0.0,
                'y_min': 0.0,
                'resolution': 1.0,
            }
            fake_info = {'origin': [0.0, 0.0, 0.0], 'count': 16}

            # Test yale dem
            stdout, stderr = StringIO(), StringIO()
            with (patch.object(cli, '_prepare_tile_for_dem', return_value=(tile, fake_info, {})),
                  patch.object(sinkholes, 'build_dem', return_value=(dem_npz, 3, 12)) as build_dem,
                  redirect_stdout(stdout), redirect_stderr(stderr)):
                code = cli.main(['dem', '--settings', str(settings_file), str(root)])

            self.assertEqual(code, 0, stderr.getvalue())
            self.assertEqual(build_dem.call_args.kwargs['dem_folder'], root / 'custom_dems')
            self.assertEqual(build_dem.call_args.kwargs['tile_name'], 'sample')
            self.assertEqual(stdout.getvalue().strip(), str(root / 'custom_dems' / 'sample.tif'))

            # Test yale hillshade-sinkholes -pc (with QGIS import enabled, and then with --no-qgis)
            stdout2, stderr2 = StringIO(), StringIO()
            with (patch.object(cli, '_prepare_tile_for_dem', return_value=(tile, fake_info, {})),
                  patch.object(sinkholes, 'build_dem', return_value=(dem_npz, 3, 12)),
                  patch.object(sinkholes, 'load_dem_data', return_value=fake_dem_data),
                  patch.object(sinkholes, 'compute_hillshade', return_value=np.zeros((4, 4, 3), dtype=np.uint8)),
                  patch.object(sinkholes, 'write_hillshade_geotiff') as write_hs,
                  patch.object(sinkholes, 'extract_sinkhole_points', return_value=[]),
                  patch.object(sinkholes, 'write_sinkholes_geojson',
                               return_value=root / 'custom_sh' / 'sample.geojson') as write_sh,
                  patch.object(sinkholes, 'run_qgis_add') as run_qgis,
                  redirect_stdout(stdout2), redirect_stderr(stderr2)):
                code2 = cli.main(['hillshade-sinkholes', '--settings', str(settings_file), '-pc', str(tile)])

            self.assertEqual(code2, 0, stderr2.getvalue())
            write_hs.assert_called_once()
            self.assertEqual(write_hs.call_args.args[0], root / 'custom_hs' / 'sample_hillshade.tif')
            write_sh.assert_called_once()
            self.assertEqual(write_sh.call_args.args[0], root / 'custom_sh' / 'sample.geojson')
            run_qgis.assert_called_once()
            self.assertEqual(run_qgis.call_args.args[0]['project_file'], str(root / 'map.qgz'))
            lines = stdout2.getvalue().strip().splitlines()
            self.assertEqual(lines, [
                str(root / 'custom_hs' / 'sample_hillshade.tif'),
                str(root / 'custom_sh' / 'sample.geojson'),
            ])

            # With --no-qgis, QGIS integration is skipped.
            with (patch.object(cli, '_prepare_tile_for_dem', return_value=(tile, fake_info, {})),
                  patch.object(sinkholes, 'build_dem', return_value=(dem_npz, 3, 12)),
                  patch.object(sinkholes, 'load_dem_data', return_value=fake_dem_data),
                  patch.object(sinkholes, 'compute_hillshade', return_value=np.zeros((4, 4, 3), dtype=np.uint8)),
                  patch.object(sinkholes, 'write_hillshade_geotiff'),
                  patch.object(sinkholes, 'extract_sinkhole_points', return_value=[]),
                  patch.object(sinkholes, 'write_sinkholes_geojson', return_value=None),
                  patch.object(sinkholes, 'run_qgis_add') as run_qgis_skipped,
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                code3 = cli.main([
                    'hillshade-sinkholes', '--settings', str(settings_file), '--no-qgis',
                    '--point-cloud-input', str(tile),
                ])

            self.assertEqual(code3, 0)
            run_qgis_skipped.assert_not_called()

    def test_hillshade_sinkholes_dem_geotiff_input_roundtrip(self):
        import numpy as np
        import yale.sinkholes as sinkholes

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            dem_tif = root / 'terrain.tif'
            # 7x7 flat surface at z=100 with a 2 m deep sinkhole at center (3, 3)
            dem_z = np.full((7, 7), 100.0, dtype=np.float32)
            dem_z[3, 3] = 98.0
            utm13_wkt = (
                'PROJCS["NAD83 / UTM zone 13N",'
                'GEOGCS["NAD83",DATUM["North_American_Datum_1983",'
                'SPHEROID["GRS 1980",6378137,298.257222101]],'
                'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
                'PROJECTION["Transverse_Mercator"],'
                'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-105],'
                'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
                'PARAMETER["false_northing",0],UNIT["metre",1]]'
            )
            sinkholes.write_geotiff(
                dem_tif, dem_z, 500000.0, 3550000.0, 1.0, [0.0, 0.0, 0.0],
                srs={'horizontal': utm13_wkt},
            )

            hs_dir = root / 'hs'
            sh_dir = root / 'sh'
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli.main([
                    'hillshade-sinkholes',
                    '-d', str(dem_tif),
                    '--hillshade-folder', str(hs_dir),
                    '--sinkholes-folder', str(sh_dir),
                    '--no-qgis',
                ])

            self.assertEqual(code, 0, stderr.getvalue())
            self.assertTrue((hs_dir / 'terrain_hillshade.tif').is_file())
            self.assertTrue((sh_dir / 'terrain.geojson').is_file())
            geojson = json.loads((sh_dir / 'terrain.geojson').read_text(encoding='utf-8'))
            point_features = [f for f in geojson['features'] if (f.get('geometry') or {}).get('type') == 'Point']
            self.assertEqual(len(point_features), 1)
            self.assertAlmostEqual(point_features[0]['properties']['depth'], 2.0, places=3)

    def test_hillshade_sinkholes_requires_exactly_one_input_flag(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exited:
            cli.main(['hillshade-sinkholes'])
        self.assertEqual(exited.exception.code, 2)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exited2:
            cli.main(['hillshade-sinkholes', '-pc', 'a.laz', '-d', 'a.tif'])
        self.assertEqual(exited2.exception.code, 2)


class CliUninstallTests(unittest.TestCase):
    def test_uninstall_removes_install_dir_and_symlink_and_preserves_config_by_default(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            install_dir = root / 'share' / 'yale'
            bin_dir = root / 'bin'
            xdg_cfg = root / 'xdg_cfg'
            cfg_dir = xdg_cfg / 'lidar_viewer'
            (install_dir / 'bin').mkdir(parents=True)
            (install_dir / 'bin' / 'yale').write_text('#!/bin/sh\n', encoding='utf-8')
            bin_dir.mkdir(parents=True)
            symlink = bin_dir / 'yale'
            symlink.symlink_to(install_dir / 'bin' / 'yale')
            cfg_dir.mkdir(parents=True)
            (cfg_dir / 'aws-profile.json').write_text('{"profile":"p"}', encoding='utf-8')

            env = {
                'YALE_INSTALL_DIR': str(install_dir),
                'YALE_BIN_DIR': str(bin_dir),
                'XDG_CONFIG_HOME': str(xdg_cfg),
            }

            # Non-interactive without --yes fails safely without removing anything.
            with (patch.dict(os.environ, env, clear=False),
                  patch.object(sys.stdin, 'isatty', return_value=False),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                self.assertEqual(cli.main(['uninstall']), 1)
            self.assertTrue(install_dir.exists())
            self.assertTrue(symlink.is_symlink())

            # --dry-run lists paths without deleting.
            dry_out = StringIO()
            with (patch.dict(os.environ, env, clear=False),
                  redirect_stdout(dry_out), redirect_stderr(StringIO())):
                self.assertEqual(cli.main(['uninstall', '--dry-run']), 0)
            self.assertIn(str(install_dir), dry_out.getvalue())
            self.assertTrue(install_dir.exists())

            # --yes removes install_dir and symlink, keeps config_dir.
            with (patch.dict(os.environ, env, clear=False),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                self.assertEqual(cli.main(['uninstall', '--yes']), 0)
            self.assertFalse(install_dir.exists())
            self.assertFalse(symlink.exists())
            self.assertTrue(cfg_dir.exists())

            # --purge-config --yes removes config_dir too.
            with (patch.dict(os.environ, env, clear=False),
                  redirect_stdout(StringIO()), redirect_stderr(StringIO())):
                self.assertEqual(cli.main(['uninstall', '--purge-config', '--yes']), 0)
            self.assertFalse(cfg_dir.exists())

    def test_uninstall_refuses_to_remove_git_checkout(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / '.git').mkdir()
            stderr = StringIO()
            env = {
                'YALE_INSTALL_DIR': str(root),
                'YALE_BIN_DIR': str(root / 'bin'),
            }
            with (patch.dict(os.environ, env, clear=False),
                  redirect_stderr(stderr)):
                code = cli.main(['uninstall', '--yes'])
            self.assertEqual(code, 1)
            self.assertIn('.git checkout', stderr.getvalue())
            self.assertTrue(root.exists())
