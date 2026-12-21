import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from yale.viewer_config import (
    SIDEBAR_SECTIONS, center_pick_backend, default_folder, dem_folder, ensure_folder_settings,
    folder_cache, hillshade_folder, load_folder_settings, merge_settings,
    mesh_settings, qgis_settings, read_settings, satellite_cache_tile_distances, sidebar_sections,
    sinkhole_settings, sinkholes_folder,
)


class ViewerConfigTests(unittest.TestCase):
    def test_default_folder_and_cache(self):
        settings = Path('/project/viewer/settings.yaml')
        self.assertEqual(default_folder({}, settings), Path('/project/viewer/default_project'))
        folder = default_folder({'default_folder': 'test project'}, settings)
        self.assertEqual(folder_cache(folder), Path('/project/viewer/test project/.cache/full-resolution'))
        self.assertEqual(default_folder({'default_folder': '/tiles'}, settings), Path('/tiles'))
        with self.assertRaisesRegex(ValueError, 'default_folder'):
            default_folder({'default_folder': ''}, settings)

    def test_dem_and_hillshade_folders(self):
        settings = Path('/project/folder/settings.yaml')
        self.assertIsNone(dem_folder({}, settings))
        self.assertEqual(hillshade_folder({}, settings), Path('/project/folder/hillshades'))
        self.assertEqual(sinkholes_folder({}, settings), Path('/project/folder/sinkholes'))
        for key, reader in (('dem_folder', dem_folder), ('hillshade_folder', hillshade_folder),
                            ('sinkholes_folder', sinkholes_folder)):
            self.assertIsNone(reader({key: None}, settings))
            self.assertEqual(reader({key: 'out/'}, settings), Path('/project/folder/out'))
            self.assertEqual(reader({key: '/qgis/out'}, settings), Path('/qgis/out'))
            for value in ('', '   ', 123, ['out']):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    reader({key: value}, settings)

    def test_qgis_settings(self):
        settings = Path('/project/folder/settings.yaml')
        repo_root = Path(__file__).resolve().parents[1]
        defaults = qgis_settings({}, settings)
        self.assertIsNone(defaults['project_file'])
        self.assertEqual(defaults['script'], str((repo_root / 'examples' / 'add_to_qgis.py').resolve()))
        self.assertEqual(defaults['hillshades_group'], 'hillshades')
        self.assertEqual(defaults['sinkholes_group'], 'sinkholes')
        self.assertEqual(defaults['sinkholes_style_file'],
                         str((repo_root / 'examples' / 'sinkholes_layer_style.qml').resolve()))
        self.assertIsNone(defaults['python_path'])

        configured = qgis_settings({'qgis': {
            'project_file': 'map.qgz',
            'script': 'add_to_qgis.py',
            'hillshades_group': 'hs',
            'sinkholes_group': 'sh',
            'sinkholes_style_file': 'custom.qml',
            'python_path': '/usr/share/qgis/python',
        }}, settings)
        self.assertEqual(configured['project_file'], str(Path('/project/folder/map.qgz')))
        self.assertEqual(configured['script'], str(Path('/project/folder/add_to_qgis.py')))
        self.assertEqual(configured['hillshades_group'], 'hs')
        self.assertEqual(configured['sinkholes_group'], 'sh')
        self.assertEqual(configured['sinkholes_style_file'], str(Path('/project/folder/custom.qml')))
        self.assertEqual(configured['python_path'], '/usr/share/qgis/python')
        self.assertEqual(qgis_settings({'qgis': {'sinkholes_style_file': ''}}, settings)['sinkholes_style_file'], '')

        for bad in (
            {'unknown': 1},
            {'project_file': ''},
            {'script': ''},
            {'hillshades_group': 123},
            {'sinkholes_style_file': 123},
            {'python_path': ''},
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'qgis'):
                qgis_settings({'qgis': bad}, settings)

    def test_sidebar_order_and_expansion(self):
        config = Path('/viewer/settings.yaml')
        self.assertEqual(sidebar_sections({}, config), tuple((name, True) for name in SIDEBAR_SECTIONS))
        entries = [{'section': 'navigation', 'expanded': False}, {'section': 'coordinates'}]
        self.assertEqual(sidebar_sections({'sidebar_sections': entries}, config), (
            ('navigation', False), ('coordinates', True), ('classifications', True),
            ('tile_overview', True), ('jump_to_point', True), ('selected_point', True),
            ('triangulation', True), ('sinkhole_extraction', True), ('cave_surveys', True),
        ))

    def test_invalid_sidebar_configuration(self):
        config = Path('/viewer/settings.yaml')
        entry = {'section': 'navigation'}
        for entries in ({}, ['navigation'], [{'section': 'unknown'}], [entry, entry],
                        [{'section': 'navigation', 'expanded': 'false'}]):
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, 'sidebar section|sidebar_sections'):
                sidebar_sections({'sidebar_sections': entries}, config)

    def test_center_pick_backend(self):
        path = Path('/viewer/settings.yaml')
        self.assertEqual(center_pick_backend({}, path), 'auto')
        self.assertEqual(center_pick_backend({'center_pick_backend': 'python'}, path), 'python')
        for backend in ('native', False, ['auto']):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, 'center_pick_backend'):
                center_pick_backend({'center_pick_backend': backend}, path)

    def test_triangulation_thresholds(self):
        settings = mesh_settings({'triangulation': {'max_edge_length': 1}}, 'settings.yaml')
        self.assertEqual(settings, {'max_edge_length': 1., 'edge_spacing_ratio': 20., 'spacing_neighbors': 6})
        for value in ({'max_edge_length': 0}, {'edge_spacing_ratio': .5}, {'spacing_neighbors': True}):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'triangulation'):
                mesh_settings({'triangulation': value}, 'settings.yaml')

    def test_satellite_cache_tile_distances(self):
        path = Path('/viewer/settings.yaml')
        self.assertEqual(satellite_cache_tile_distances({}, path), 10.0)
        self.assertEqual(satellite_cache_tile_distances({'satellite_cache_tile_distances': 0}, path), 0.0)
        self.assertEqual(satellite_cache_tile_distances({'satellite_cache_tile_distances': 2.5}, path), 2.5)
        for value in (-1, True, '10', float('inf'), float('nan')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'satellite_cache_tile_distances'):
                satellite_cache_tile_distances({'satellite_cache_tile_distances': value}, path)

    def test_sinkhole_extraction_settings(self):
        settings = sinkhole_settings({'sinkhole_extraction': {'resolution': 0.5, 'classifications': [2, 1, 2]}},
                                     'settings.yaml')
        self.assertEqual(settings['resolution'], 0.5)
        self.assertEqual(settings['classifications'], [1, 2])
        self.assertEqual(settings['colormap'], 'rainbow_4_reverse')
        for value in (
            {'resolution': 0},
            {'classifications': []},
            {'classifications': [256]},
            {'min_sinkhole_depth': -0.1},
            {'min_sinkhole_area': -1},
            {'min_depth_for_colormap': 6.0, 'max_depth_for_colormap': 6.0},
            {'colormap': 'not_a_colormap'},
            {'rasterize_method': 'invalid'},
            {'hillshade_z_factor': 0},
            {'hillshade_altitude': 95},
            {'hillshade_overview_levels': [1]},
            {'unknown': 1},
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'sinkhole_extraction'):
                sinkhole_settings({'sinkhole_extraction': value}, 'settings.yaml')

    def test_ensure_folder_settings_creates_commented_stub_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'repo' / 'settings.yaml'
            global_path.parent.mkdir()
            global_path.write_text('point_size_px: 3\n', encoding='utf-8')
            examples = global_path.parent / 'examples'
            examples.mkdir()
            example_names = ('add_to_qgis.py', 'sinkholes_layer_style.qml')
            for name in example_names:
                (examples / name).write_text(f'# template {name}\n', encoding='utf-8')
            project = root / 'project'
            project.mkdir()

            created = ensure_folder_settings(project, global_path)
            self.assertEqual(created, project / 'settings.yaml')
            text = created.read_text(encoding='utf-8')
            self.assertIn(str(global_path.resolve()), text)
            self.assertIn('project folder', text.lower())
            self.assertIn('# dem_folder: null', text)
            self.assertIn('# hillshade_folder: hillshades/', text)
            self.assertIn('# sinkholes_folder: sinkholes/', text)
            self.assertIn('# qgis:', text)
            self.assertIn('#   project_file: null', text)
            self.assertIn('#   script: add_to_qgis.py', text)
            self.assertIn('#   hillshades_group: "hillshades"', text)
            self.assertIn('#   sinkholes_group: "sinkholes"', text)
            self.assertIn('#   sinkholes_style_file: sinkholes_layer_style.qml', text)
            self.assertIn('#   python_path: null', text)
            self.assertEqual(read_settings(created, allow_empty=True), {})
            for name in example_names:
                self.assertEqual((project / name).read_text(encoding='utf-8'), f'# template {name}\n')

            custom = 'point_size_px: 7\n'
            created.write_text(custom, encoding='utf-8')
            (project / 'add_to_qgis.py').write_text('# customized\n', encoding='utf-8')
            ensure_folder_settings(project, global_path)
            self.assertEqual(created.read_text(encoding='utf-8'), custom)
            self.assertEqual((project / 'add_to_qgis.py').read_text(encoding='utf-8'), '# customized\n')

    def test_load_folder_settings_merges_overrides_and_preserves_globals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'repo' / 'settings.yaml'
            global_path.parent.mkdir()
            global_path.write_text(
                'point_size_px: 3\n'
                'triangulation:\n'
                '  max_edge_length: 2.0\n'
                '  edge_spacing_ratio: 20\n'
                '  spacing_neighbors: 6\n'
                'sinkhole_extraction:\n'
                '  resolution: 1.0\n'
                '  min_sinkhole_depth: 0.3\n'
                'keys:\n'
                '  forward: "T"\n'
                '  close: "Esc"\n',
                encoding='utf-8',
            )
            project = root / 'project'
            project.mkdir()

            # Missing or comment-only project settings keep global values unchanged.
            merged, source = load_folder_settings(global_path, project)
            self.assertEqual(merged['point_size_px'], 3)
            self.assertEqual(source, 'settings.yaml')

            ensure_folder_settings(project, global_path)
            merged, source = load_folder_settings(global_path, project)
            self.assertEqual(merged['point_size_px'], 3)
            self.assertEqual(source, 'settings.yaml')

            # Overrides replace scalars and deep-merge mappings.
            (project / 'settings.yaml').write_text(
                'point_size_px: 5\n'
                'triangulation:\n'
                '  max_edge_length: 6.5\n'
                'sinkhole_extraction:\n'
                '  min_sinkhole_depth: 0.8\n'
                'keys:\n'
                '  forward: "I"\n',
                encoding='utf-8',
            )
            merged, source = load_folder_settings(global_path, project)
            self.assertEqual(source, str(project / 'settings.yaml'))
            self.assertEqual(merged['point_size_px'], 5)
            self.assertEqual(merged['triangulation'], {
                'max_edge_length': 6.5, 'edge_spacing_ratio': 20, 'spacing_neighbors': 6,
            })
            self.assertEqual(merged['sinkhole_extraction'], {
                'resolution': 1.0, 'min_sinkhole_depth': 0.8,
            })
            self.assertEqual(merged['keys'], {'forward': 'I', 'close': 'Esc'})

            # Opening the repo folder itself does not treat global settings as an override.
            merged_self, source_self = load_folder_settings(global_path, global_path.parent)
            self.assertEqual(merged_self['point_size_px'], 3)
            self.assertEqual(source_self, 'settings.yaml')

    def test_missing_global_settings_uses_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_global = root / 'repo' / 'settings.yaml'
            project = root / 'project'
            project.mkdir()

            merged, source = load_folder_settings(missing_global, project)
            self.assertEqual(merged, {})
            self.assertEqual(source, 'settings.yaml')

            (project / 'settings.yaml').write_text('point_size_px: 6\n', encoding='utf-8')
            merged, source = load_folder_settings(missing_global, project)
            self.assertEqual(merged, {'point_size_px': 6})
            self.assertEqual(source, str(project / 'settings.yaml'))

    def test_load_folder_settings_rejects_invalid_project_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'settings.yaml'
            global_path.write_text('point_size_px: 3\n', encoding='utf-8')
            project = root / 'project'
            project.mkdir()
            project_settings = project / 'settings.yaml'

            project_settings.write_text('- not a mapping\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, str(project_settings)):
                load_folder_settings(global_path, project)

            project_settings.write_text('point_size_px: [\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, str(project_settings)):
                load_folder_settings(global_path, project)

    def test_open_folder_scaffolds_and_applies_project_settings(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from yale.native_viewer import SETTINGS_PATH
        from yale.qt_viewer import QApplication, YaleWindow, ViewerSettings

        app = QApplication.instance() or QApplication([])
        global_content = read_settings(SETTINGS_PATH) if SETTINGS_PATH.is_file() else {}
        keys = ViewerSettings(SETTINGS_PATH, global_content)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder_a = root / 'folder_a'
            folder_b = root / 'folder_b'
            folder_bad = root / 'folder_bad'
            folder_a.mkdir()
            folder_b.mkdir()
            folder_bad.mkdir()

            (folder_b / 'settings.yaml').write_text(
                'dem_folder: qgis_dems/\n'
                'hillshade_folder: qgis_hillshades/\n'
                'point_size_px: 8\n'
                'selection_radius_px: 15\n'
                'satellite_cache_tile_distances: 4\n'
                'triangulation:\n'
                '  max_edge_length: 5.5\n'
                'sinkhole_extraction:\n'
                '  min_sinkhole_depth: 1.2\n'
                'sidebar_sections:\n'
                '  - {section: navigation, expanded: false}\n',
                encoding='utf-8',
            )
            (folder_bad / 'settings.yaml').write_text('point_size_px: 999\n', encoding='utf-8')

            args = SimpleNamespace(tile=None, tile_dirs=[folder_a], cache_dir=None, benchmark=None)
            with patch.object(YaleWindow, 'open_local_catalog'):
                window = YaleWindow(args, keys)
                try:
                    # Opening folder_a creates a commented empty settings.yaml and uses global settings.
                    window.open_folder(folder_a)
                    stub = folder_a / 'settings.yaml'
                    self.assertTrue(stub.is_file())
                    self.assertIn(str(SETTINGS_PATH.resolve()), stub.read_text(encoding='utf-8'))
                    self.assertEqual(window.viewport.keys.point_size, keys.point_size)
                    self.assertEqual(window.viewport.point_size, keys.point_size)

                    # Opening folder_b preserves its existing settings.yaml and applies its overrides.
                    before_b = (folder_b / 'settings.yaml').read_text(encoding='utf-8')
                    window.open_folder(folder_b)
                    self.assertEqual((folder_b / 'settings.yaml').read_text(encoding='utf-8'), before_b)
                    self.assertEqual(window.viewport.keys.point_size, 8)
                    self.assertEqual(window.viewport.keys.dem_folder, (folder_b / 'qgis_dems').resolve())
                    self.assertEqual(window.viewport.keys.hillshade_folder,
                                     (folder_b / 'qgis_hillshades').resolve())
                    self.assertEqual(window.viewport.point_size, 8)
                    self.assertEqual(window.sidebar.point_size.value(), 8)
                    self.assertEqual(window.viewport.keys.selection_radius, 15.0)
                    self.assertEqual(window.satellite.cache.max_tile_distances, 4.0)
                    self.assertEqual(window.viewport.keys.mesh_settings['max_edge_length'], 5.5)
                    self.assertEqual(window.viewport.keys.mesh_settings['edge_spacing_ratio'],
                                     keys.mesh_settings['edge_spacing_ratio'])
                    self.assertEqual(window.viewport.keys.sinkhole_settings['min_sinkhole_depth'], 1.2)
                    self.assertFalse(window.sidebar.sections['navigation'].toggle.isChecked())
                    self.assertIs(window.sidebar.body_layout.itemAt(0).widget(),
                                  window.sidebar.sections['navigation'])

                    # Opening a folder with invalid settings shows a copyable modal error dialog and keeps folder_b active.
                    from yale.qt_viewer import QMessageBox, Qt
                    shown = []

                    def fake_exec(dialog):
                        shown.append((dialog.windowTitle(), dialog.text(), dialog.textInteractionFlags()))
                        return QMessageBox.StandardButton.Ok

                    with patch.object(QMessageBox, 'exec', fake_exec):
                        window.open_folder(folder_bad)
                    self.assertEqual(window.tile_directories, (folder_b.resolve(),))
                    self.assertEqual(window.viewport.keys.point_size, 8)
                    self.assertEqual(window.viewport.keys.dem_folder, (folder_b / 'qgis_dems').resolve())
                    self.assertEqual(window.viewport.keys.hillshade_folder,
                                     (folder_b / 'qgis_hillshades').resolve())
                    self.assertEqual(len(shown), 1)
                    title, message, flags = shown[0]
                    if sys.platform != 'darwin':
                        self.assertEqual(title, 'Could not open folder')
                    self.assertIn('point_size_px', message)
                    self.assertTrue(bool(flags & Qt.TextInteractionFlag.TextSelectableByMouse))
                    self.assertTrue(bool(flags & Qt.TextInteractionFlag.TextSelectableByKeyboard))
                finally:
                    window.close()
                    app.processEvents()

    def test_configure_linux_platform_theme(self):
        from yale.qt_viewer import configure_linux_platform_theme

        with tempfile.TemporaryDirectory() as tmp:
            plugins_dir = Path(tmp)
            themes_dir = plugins_dir / 'platformthemes'
            themes_dir.mkdir()
            (themes_dir / 'libqxdgdesktopportal.so').write_bytes(b'')

            # Linux desktop with bundled portal-only Qt enables xdgdesktopportal.
            env = {'WAYLAND_DISPLAY': 'wayland-0', 'XDG_CURRENT_DESKTOP': 'KDE'}
            self.assertTrue(configure_linux_platform_theme(env=env, platform='linux', plugins_dir=plugins_dir))
            self.assertEqual(env['QT_QPA_PLATFORMTHEME'], 'xdgdesktopportal')

            # Works on non-KDE Linux desktops (e.g. GNOME) as well.
            env = {'DISPLAY': ':0', 'XDG_CURRENT_DESKTOP': 'GNOME'}
            self.assertTrue(configure_linux_platform_theme(env=env, platform='linux', plugins_dir=plugins_dir))
            self.assertEqual(env['QT_QPA_PLATFORMTHEME'], 'xdgdesktopportal')

            # Untouched on macOS and Windows.
            for platform in ('darwin', 'win32'):
                env = {'DISPLAY': ':0', 'XDG_CURRENT_DESKTOP': 'KDE'}
                self.assertFalse(configure_linux_platform_theme(env=env, platform=platform, plugins_dir=plugins_dir))
                self.assertNotIn('QT_QPA_PLATFORMTHEME', env)

            # Respects explicit user overrides, including empty string.
            for existing in ('kde', ''):
                env = {'WAYLAND_DISPLAY': 'wayland-0', 'XDG_CURRENT_DESKTOP': 'KDE', 'QT_QPA_PLATFORMTHEME': existing}
                self.assertFalse(configure_linux_platform_theme(env=env, platform='linux', plugins_dir=plugins_dir))
                self.assertEqual(env['QT_QPA_PLATFORMTHEME'], existing)

            # Skips offscreen and headless sessions.
            for env in (
                {'WAYLAND_DISPLAY': 'wayland-0', 'XDG_CURRENT_DESKTOP': 'KDE', 'QT_QPA_PLATFORM': 'offscreen'},
                {'XDG_CURRENT_DESKTOP': 'KDE'},
                {'WAYLAND_DISPLAY': 'wayland-0'},
            ):
                self.assertFalse(configure_linux_platform_theme(env=env, platform='linux', plugins_dir=plugins_dir))
                self.assertNotIn('QT_QPA_PLATFORMTHEME', env)

            # Skips when another native platform theme (e.g. system KDE/GTK) is available.
            (themes_dir / 'KDEPlasmaPlatformTheme6.so').write_bytes(b'')
            env = {'WAYLAND_DISPLAY': 'wayland-0', 'XDG_CURRENT_DESKTOP': 'KDE'}
            self.assertFalse(configure_linux_platform_theme(env=env, platform='linux', plugins_dir=plugins_dir))
            self.assertNotIn('QT_QPA_PLATFORMTHEME', env)
