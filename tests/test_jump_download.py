import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from yale.downloads import FREE_PROVIDER, PAID_PROVIDER, PROVIDERS
from yale.qt_viewer import (
    NavigationDownloads, QApplication, QDialog, QLabel, QTableWidget, QWidget,
    YaleWindow, format_distance_km, haversine_km, jump_distance_km, nearest_tile_xy,
)


def _app():
    return QApplication.instance() or QApplication([])


class _FakeStatusBar:
    def __init__(self):
        self.messages = []

    def showMessage(self, message, timeout=0):
        self.messages.append((message, timeout))


class _FakeViewport:
    def __init__(self, tiles):
        self.tiles = tiles
        self.tile_edge = 1000.0
        self.covered_by_tile = True


class _FakeGeoref:
    def __init__(self):
        self.origin = np.array([500_000.0, 3_500_000.0, 0.0])

    def lonlat(self, xy):
        # Simple linear degree approximation around (-104, 32).
        return -104.0 + float(xy[0]) / 90_000.0, 32.0 + float(xy[1]) / 111_000.0


class _FakeWindow(QWidget):
    def __init__(self, directory, tiles):
        super().__init__()
        self.viewport = _FakeViewport(tiles)
        self.georef = _FakeGeoref()
        self.loading = False
        self.scene_crs = ('EPSG:32613', '')
        self.download_provider = FREE_PROVIDER
        self.tile_directories = [directory]
        self.appended = []
        self.opened = []
        self.jumped_to = []
        self.toasts = []
        self.status_updates = 0
        self._status = _FakeStatusBar()

    def statusBar(self):
        return self._status

    def append_local_tiles(self, entries, errors):
        self.appended.append((entries, errors))

    def open_downloaded_tiles(self, entries, errors, jump_lonlat=None):
        self.opened.append((entries, errors, jump_lonlat))

    def jump_to_xy(self, xy):
        self.jumped_to.append(xy.copy())
        return True

    def show_toast(self, message):
        self.toasts.append(message)

    def update_tile_status(self):
        self.status_updates += 1

    def remember_tile_directories(self, paths):
        pass


class JumpDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _app()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.tiles = {
            'tile_a.laz': {
                'shift': np.array([0.0, 0.0, 0.0]),
                'extents': np.array([1000.0, 1000.0, 100.0]),
                'info': {'name': 'tile_a.laz', 'bounds': [499_500.0, 3_499_500.0, 0.0, 500_500.0, 3_500_500.0, 100.0]},
            }
        }
        self.window = _FakeWindow(self.directory, self.tiles)
        self.nav = NavigationDownloads(self.window, self.directory)
        self.addCleanup(self.nav.stop)

    def test_distance_helpers(self):
        nearest = nearest_tile_xy(self.tiles, np.array([2500.0, 0.0]))
        np.testing.assert_allclose(nearest, [500.0, 0.0])
        km = jump_distance_km(self.tiles, self.window.georef, -104.0 + 2500.0 / 90_000.0, 32.0, np.array([2500.0, 0.0]))
        self.assertIsNotNone(km)
        self.assertAlmostEqual(km, haversine_km(-104.0 + 500.0 / 90_000.0, 32.0, -104.0 + 2500.0 / 90_000.0, 32.0))
        self.assertGreater(km, 1.5)
        self.assertLess(km, 2.5)
        self.assertEqual(format_distance_km(0.246), '0.25 km')
        self.assertEqual(format_distance_km(12.34), '12.3 km')

    def test_jump_uses_matching_local_tile_without_remote_search(self):
        target_xy = np.array([1200.0, 0.0])
        with patch.object(self.nav.local, 'load') as local_load, \
                patch.object(self.nav, 'run') as remote_run:
            self.nav.lookup_jump('32.0000, -103.9867', -103.9867, 32.0, target_xy, 0.7)
            self.assertEqual(self.nav.phase, 'local')
            local_load.assert_called_once()

            local_entry = {
                'path': str(self.directory / 'tile_b.laz'),
                'info': {'bounds': [500_500.0, 3_499_500.0, 0.0, 501_500.0, 3_500_500.0, 100.0]},
            }
            self.nav.local_ready({'tiles': [local_entry]})

        remote_run.assert_not_called()
        self.assertIsNone(self.nav.phase)
        self.assertEqual(len(self.window.appended), 1)
        np.testing.assert_allclose(self.window.jumped_to[0], target_xy)

    def test_jump_prompts_with_location_distance_and_downloads_then_jumps(self):
        target_xy = np.array([2500.0, 0.0])
        lon = -104.0 + 2500.0 / 90_000.0
        lat = 32.0
        distance_km = jump_distance_km(self.tiles, self.window.georef, lon, lat, target_xy)

        with patch.object(self.nav.local, 'load'), \
                patch.object(self.nav, 'run') as remote_run:
            self.nav.lookup_jump('32.0000, -103.9722', lon, lat, target_xy, distance_km)
            self.nav.local_ready({'tiles': []})
            self.assertEqual(self.nav.phase, 'search')
            remote_run.assert_called_once()
            self.assertEqual(remote_run.call_args[0][0], 'search')

        tile = {
            'name': 'target_tile.laz',
            'title': 'Target Tile',
            'locator': 'https://example.com/target_tile.laz',
            'size': 12_345_678,
            'bounds': (lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01),
        }
        captured = {}

        def fake_exec(dialog):
            labels = [w.text() for w in dialog.findChildren(QLabel)]
            table = dialog.findChild(QTableWidget)
            captured['labels'] = labels
            captured['tile_name'] = table.item(0, 0).text()
            return QDialog.DialogCode.Accepted

        with patch.object(QDialog, 'exec', fake_exec), \
                patch.object(self.nav, 'run') as download_run:
            self.nav.received({'tiles': [tile]})
            download_run.assert_called_once_with('download', str(self.directory), json.dumps(tile))

        expected_dist = format_distance_km(distance_km)
        self.assertIn(
            f'32.0000, -103.9722 is outside the currently downloaded tiles by {expected_dist}. Download tile?',
            captured['labels'],
        )
        self.assertIn(PROVIDERS[FREE_PROVIDER].label, captured['labels'])
        self.assertEqual(captured['tile_name'], 'target_tile.laz')
        self.assertEqual(self.nav.phase, 'download')

        downloaded_path = str(self.directory / 'target_tile.laz')
        with patch.object(self.nav.catalog, 'load') as catalog_load:
            self.nav.received({
                'paths': [downloaded_path],
                'completed': {downloaded_path: tile['locator']},
                'errors': [],
            })
            catalog_load.assert_called_once()

        self.nav.catalog_ready({'tiles': [{'path': downloaded_path}], 'errors': []})
        self.assertIsNone(self.nav.phase)
        self.assertEqual(len(self.window.appended), 1)
        np.testing.assert_allclose(self.window.jumped_to[0], target_xy)

    def test_jump_prompt_shows_estimated_charge_for_paid_provider(self):
        target_xy = np.array([2500.0, 0.0])
        lon = -104.0 + 2500.0 / 90_000.0
        lat = 32.0
        self.window.download_provider = PAID_PROVIDER

        with patch.object(self.nav.local, 'load'), patch.object(self.nav, 'run'):
            self.nav.lookup_jump('32.0000, -103.9722', lon, lat, target_xy, 1.8)
            self.nav.local_ready({'tiles': []})

        tile = {
            'name': 'paid_tile.laz',
            'title': 'Paid Tile',
            'locator': 's3://usgs-lidar/paid_tile.laz',
            'size': 50_000_000,
            'bounds': (lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01),
        }
        captured = {}

        def fake_exec(dialog):
            captured['labels'] = [w.text() for w in dialog.findChildren(QLabel)]
            return QDialog.DialogCode.Rejected

        with patch('yale.qt_viewer.paid_cost_text', return_value='Estimated AWS charge: $0.01') as cost_fn, \
                patch.object(QDialog, 'exec', fake_exec):
            self.nav.received({'tiles': [tile]})
            cost_fn.assert_called_once_with([tile])

        self.assertIn('Estimated AWS charge: $0.01', captured['labels'])
        self.assertIsNone(self.nav.phase)
        self.assertIsNone(self.nav.jump_target)

    def test_jump_supersedes_passive_local_lookup(self):
        self.nav.phase = 'local'
        self.nav.request_scene = self.tiles
        target_xy = np.array([1500.0, 0.0])

        self.nav.lookup_jump('32.0000, -103.9833', -103.9833, 32.0, target_xy, 1.0)
        self.assertIsNotNone(self.nav.pending_jump)

        with patch.object(self.nav.local, 'load') as local_load:
            self.nav.local_ready({'tiles': []})
            local_load.assert_called_once()
        self.assertIsNone(self.nav.pending_jump)
        self.assertIsNotNone(self.nav.jump_target)
        self.assertEqual(self.nav.phase, 'local')

    def test_jump_with_no_tiles_open_prompts_downloads_and_opens_for_target(self):
        self.window.viewport.tiles = {}
        self.window.georef = None
        self.window.scene_crs = None
        lon, lat = -104.6850, 32.0822

        with patch.object(self.nav.local, 'load') as local_load, \
                patch.object(self.nav, 'run') as remote_run:
            self.nav.lookup_jump('32.0822, -104.6850', lon, lat, None, None)
            local_load.assert_not_called()
            self.assertEqual(self.nav.phase, 'search')
            remote_run.assert_called_once()
            self.assertEqual(remote_run.call_args[0][0], 'search')

        tile = {
            'name': 'first_tile.laz',
            'title': 'First Tile',
            'locator': 'https://example.com/first_tile.laz',
            'size': 9_876_543,
            'bounds': (lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01),
        }
        captured = {}

        def fake_exec(dialog):
            captured['labels'] = [w.text() for w in dialog.findChildren(QLabel)]
            table = dialog.findChild(QTableWidget)
            captured['tile_name'] = table.item(0, 0).text()
            return QDialog.DialogCode.Accepted

        with patch.object(QDialog, 'exec', fake_exec), \
                patch.object(self.nav, 'run') as download_run:
            self.nav.received({'tiles': [tile]})
            download_run.assert_called_once_with('download', str(self.directory), json.dumps(tile))

        self.assertIn(
            'No point cloud is open. Download tile covering 32.0822, -104.6850?',
            captured['labels'],
        )
        self.assertEqual(captured['tile_name'], 'first_tile.laz')
        self.assertEqual(self.nav.phase, 'download')

        downloaded_path = str(self.directory / 'first_tile.laz')
        with patch.object(self.nav.catalog, 'load') as catalog_load:
            self.nav.received({
                'paths': [downloaded_path],
                'completed': {downloaded_path: tile['locator']},
                'errors': [],
            })
            catalog_load.assert_called_once()

        entry = {'path': downloaded_path, 'srs': {'horizontal': 'EPSG:32613', 'vertical': ''}}
        self.nav.catalog_ready({'tiles': [entry], 'errors': []})
        self.assertIsNone(self.nav.phase)
        self.assertIsNone(self.nav.jump_target)
        self.assertEqual(self.window.appended, [])
        self.assertEqual(self.window.opened, [([entry], [], (lon, lat))])

    def test_jump_with_no_tiles_open_handles_no_covering_tile_and_rejection(self):
        self.window.viewport.tiles = {}
        self.window.georef = None
        self.window.scene_crs = None
        lon, lat = -104.6850, 32.0822

        with patch.object(self.nav, 'run'):
            self.nav.lookup_jump('32.0822, -104.6850', lon, lat, None, None)
        self.nav.received({'tiles': []})
        self.assertIsNone(self.nav.phase)
        self.assertIsNone(self.nav.jump_target)
        self.assertEqual(self.window.toasts[-1], 'No downloadable tile covers this location.')

        with patch.object(self.nav, 'run'):
            self.nav.lookup_jump('32.0822, -104.6850', lon, lat, None, None)
        tile = {
            'name': 'first_tile.laz',
            'title': 'First Tile',
            'locator': 'https://example.com/first_tile.laz',
            'size': 1_000_000,
            'bounds': (lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01),
        }
        with patch.object(QDialog, 'exec', return_value=QDialog.DialogCode.Rejected):
            self.nav.received({'tiles': [tile]})
        self.assertIsNone(self.nav.phase)
        self.assertIsNone(self.nav.jump_target)
        self.assertGreaterEqual(self.window.status_updates, 1)

    def test_jump_to_point_without_open_tile_starts_download_lookup(self):
        dummy = _FakeWindow(self.directory, {})
        dummy.georef = None
        dummy.scene_crs = None
        dummy.navigation_downloads = self.nav
        dummy.jump_waiting = dummy.pending_jump_lonlat = dummy.jump_future = None
        dummy.cancel_point_jump = lambda: YaleWindow.cancel_point_jump(dummy)

        with patch.object(self.nav, 'lookup_jump') as lookup_jump:
            YaleWindow.jump_to_point(dummy, '32.0822, -104.6850')
            lookup_jump.assert_called_once_with('32.0822, -104.6850', -104.6850, 32.0822, None, None)

        dummy.loading = True
        with patch.object(self.nav, 'lookup_jump') as lookup_jump:
            YaleWindow.jump_to_point(dummy, '32.0822, -104.6850')
            lookup_jump.assert_not_called()
        self.assertEqual(dummy.toasts[-1], 'Wait for the current tile to finish loading.')

    def test_open_downloaded_tiles_sets_pending_jump_and_opens_anchor(self):
        dummy = _FakeWindow(self.directory, {})
        dummy.pending_catalog = None
        dummy.pending_jump_lonlat = None
        opened_anchors = []
        dummy.begin_open = opened_anchors.append
        path_a = str(self.directory / 'a.laz')
        path_b = str(self.directory / 'b.laz')
        entries = [
            {'path': path_a, 'srs': {'horizontal': 'EPSG:32613', 'vertical': ''}},
            {'path': path_b, 'srs': {'horizontal': 'EPSG:32613', 'vertical': ''}},
        ]

        YaleWindow.open_downloaded_tiles(dummy, entries, [], jump_lonlat=(-104.6850, 32.0822))
        self.assertEqual(dummy.pending_catalog, entries)
        self.assertEqual(dummy.pending_jump_lonlat, (-104.6850, 32.0822))
        self.assertEqual(opened_anchors, [Path(path_a)])

        YaleWindow.open_downloaded_tiles(dummy, [], ['bad file'], jump_lonlat=(-104.6850, 32.0822))
        self.assertEqual(dummy.toasts[-1], 'Downloaded tiles could not be opened.')

    def test_credential_error_shows_dialog_with_settings_action(self):
        from yale.qt_viewer import QMessageBox

        self.window.choose_settings = unittest.mock.MagicMock()
        self.nav.provider = 'usgs-requester-pays'
        self.nav.phase = 'search'
        self.nav.request_scene = self.window.viewport.tiles
        self.nav.pending_jump = ('32.0, -104.0', -104.0, 32.0, None, None)
        self.nav.worker.failure_type = 'CredentialError'
        message = (
            'Could not resolve credentials for AWS profile lidar-viewer. '
            'Sign in or check your AWS CLI configuration.'
        )

        captured = {}

        def fake_exec(box):
            captured['title'] = box.windowTitle()
            captured['text'] = box.text()
            captured['informative'] = box.informativeText()
            open_button = next(
                b for b in box.buttons() if b.text() == 'Open AWS settings…'
            )
            box.clickedButton = lambda: open_button
            return 0

        with patch.object(QMessageBox, 'exec', fake_exec):
            self.nav.failed(message)

        if sys.platform != 'darwin':
            self.assertEqual(captured['title'], 'AWS sign-in required')
        self.assertEqual(captured['text'], message)
        self.assertIn('USGS National Map', captured['informative'])
        self.assertIsNone(self.nav.pending_jump)
        self.assertIsNone(self.nav.phase)
        self.window.choose_settings.assert_called_once_with(initial_group='Point Cloud Downloads')


if __name__ == '__main__':
    unittest.main()
