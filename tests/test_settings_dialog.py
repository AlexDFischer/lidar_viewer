import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from terrain.viewer_config import (
    TerrainSettings, delete_nested_value, get_nested_value, iter_setting_fields,
    overridden_paths, parse_settings_model, read_settings, set_nested_value, write_settings,
)


class SettingsModelTests(unittest.TestCase):
    def test_all_fields_have_titles_and_descriptions(self):
        specs = iter_setting_fields(TerrainSettings)
        paths = [spec.path for spec in specs]
        self.assertIn('point_size_px', paths)
        self.assertIn('qgis.project_file', paths)
        self.assertIn('triangulation.max_edge_length', paths)
        self.assertIn('sinkhole_extraction.colormap', paths)
        self.assertIn('keys.forward', paths)
        self.assertIn('sidebar_sections', paths)
        self.assertIn('class_colors', paths)
        for spec in specs:
            self.assertTrue(spec.title.strip(), f'Missing title for {spec.path}')
            self.assertTrue(spec.description.strip(), f'Missing description for {spec.path}')

    def test_overridden_paths_and_nested_helpers(self):
        overrides = {
            'point_size_px': 7,
            'qgis': {'project_file': 'map.qgz'},
            'triangulation': {'max_edge_length': 4.0},
            'class_colors': {2: '#112233'},
        }
        self.assertEqual(
            overridden_paths(overrides),
            {'point_size_px', 'qgis.project_file', 'triangulation.max_edge_length', 'class_colors'},
        )
        set_nested_value(overrides, 'sinkhole_extraction.resolution', 0.5)
        self.assertEqual(get_nested_value(overrides, 'sinkhole_extraction.resolution'), 0.5)
        delete_nested_value(overrides, 'sinkhole_extraction.resolution')
        self.assertNotIn('sinkhole_extraction', overrides)

    def test_parse_repo_settings_yaml(self):
        from terrain.native_viewer import SETTINGS_PATH
        model = parse_settings_model(read_settings(SETTINGS_PATH), SETTINGS_PATH.name)
        self.assertEqual(model.default_folder, 'downloads/')
        self.assertGreaterEqual(model.point_size_px, 1)


class SettingsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    def test_dialog_scope_toggle_override_warnings_and_save(self):
        from terrain.qt_viewer import QApplication, ViewerSettings
        from terrain.settings_dialog import SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'settings.yaml'
            project_dir = root / 'my_project'
            project_dir.mkdir()
            project_path = project_dir / 'settings.yaml'

            write_settings(global_path, TerrainSettings().model_dump())
            write_settings(project_path, {
                'point_size_px': 9,
                'triangulation': {'max_edge_length': 5.0},
            })

            dialog = SettingsDialog(
                global_path,
                project_folder=project_dir,
                shortcut_validator=ViewerSettings.validate_shortcuts,
            )
            try:
                # Built from every Pydantic field in TerrainSettings.
                expected_paths = {spec.path for spec in iter_setting_fields(TerrainSettings)}
                self.assertEqual(set(dialog.rows.keys()), expected_paths)

                # Starts in project scope when a separate project folder is open.
                self.assertEqual(dialog.scope, 'project')
                self.assertIn('Current Project Settings', dialog.scope_banner.text())
                self.assertEqual(dialog.rows['point_size_px'].editor.get_value(), 9)
                self.assertEqual(dialog.rows['triangulation.max_edge_length'].editor.get_value(), 5.0)
                self.assertEqual(dialog.rows['point_size_px'].scope_badge.text(), 'Overridden in project')
                self.assertEqual(dialog.rows['selection_radius_px'].scope_badge.text(), 'Using global setting')
                self.assertTrue(dialog.rows['selection_radius_px'].scope_badge.isVisibleTo(dialog))
                self.assertFalse(dialog.rows['default_folder'].editor.isEnabled())
                self.assertFalse(dialog.rows['point_size_px'].override_warning.isVisibleTo(dialog))

                # Switching to Global scope shows warning icon+text on overridden fields only.
                dialog.set_scope('global')
                self.assertEqual(dialog.scope, 'global')
                self.assertIn('Global Settings', dialog.scope_banner.text())
                self.assertEqual(dialog.rows['point_size_px'].editor.get_value(), 3)
                self.assertTrue(dialog.rows['point_size_px'].override_warning.isVisibleTo(dialog))
                self.assertTrue(dialog.rows['triangulation.max_edge_length'].override_warning.isVisibleTo(dialog))
                self.assertFalse(dialog.rows['selection_radius_px'].override_warning.isVisibleTo(dialog))

                # Edit a global setting and a project override, then save.
                dialog.rows['selection_radius_px'].editor.spin.setValue(14.0)
                dialog.set_scope('project')
                dialog.rows['sinkhole_extraction.resolution'].editor.spin.setValue(0.5)
                dialog._reset_project_override('point_size_px')

                applied = []
                dialog.settings_applied.connect(lambda: applied.append(True))
                self.assertTrue(dialog.validate_and_save())
                self.assertEqual(applied, [True])

                saved_global = read_settings(global_path)
                saved_project = read_settings(project_path, allow_empty=True)
                self.assertEqual(saved_global['selection_radius_px'], 14.0)
                self.assertNotIn('point_size_px', saved_project)
                self.assertEqual(saved_project['triangulation']['max_edge_length'], 5.0)
                self.assertEqual(saved_project['sinkhole_extraction']['resolution'], 0.5)
            finally:
                dialog.close()
                app.processEvents()

    def test_dialog_rejects_invalid_cross_field_and_duplicate_shortcuts(self):
        from terrain.qt_viewer import QApplication, ViewerSettings
        from terrain.settings_dialog import SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            global_path = Path(tmp) / 'settings.yaml'
            write_settings(global_path, TerrainSettings().model_dump())

            dialog = SettingsDialog(
                global_path,
                project_folder=None,
                shortcut_validator=ViewerSettings.validate_shortcuts,
            )
            try:
                self.assertEqual(dialog.scope, 'global')
                self.assertFalse(dialog.project_radio.isEnabled())

                # Invalid colormap range: min >= max
                dialog.rows['sinkhole_extraction.min_depth_for_colormap'].editor.spin.setValue(8.0)
                self.assertFalse(dialog.validate_and_save())
                self.assertIn('min_depth_for_colormap', dialog.error_label.text())

                # Restore colormap range, introduce duplicate shortcut
                dialog.rows['sinkhole_extraction.min_depth_for_colormap'].editor.spin.setValue(0.3)
                dialog.rows['keys.backward'].editor.set_value('T')
                dialog._on_field_changed('keys.backward')
                self.assertFalse(dialog.validate_and_save())
                self.assertIn('both use', dialog.error_label.text())
            finally:
                dialog.close()
                app.processEvents()

    def test_file_menu_settings_live_applies_to_window(self):
        from terrain.qt_viewer import QApplication, TerrainWindow, ViewerSettings
        import terrain.qt_viewer as qt_viewer

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'settings.yaml'
            project_dir = root / 'proj'
            project_dir.mkdir()
            write_settings(global_path, TerrainSettings().model_dump())
            keys = ViewerSettings(global_path, read_settings(global_path))

            args = SimpleNamespace(tile=None, tile_dirs=[project_dir], cache_dir=None, benchmark=None)
            with patch.object(qt_viewer, 'SETTINGS_PATH', global_path), \
                    patch.object(TerrainWindow, 'open_local_catalog'):
                window = TerrainWindow(args, keys)
                try:
                    # File -> Settings action exists and opens SettingsDialog.
                    self.assertIsNotNone(window.settings_action)
                    window.choose_settings()
                    self.assertIsNotNone(window.settings_dialog)

                    # Edit point_size_px and selection_radius_px in project scope and Apply.
                    dialog = window.settings_dialog
                    dialog.rows['point_size_px'].editor.spin.setValue(11)
                    dialog.rows['selection_radius_px'].editor.spin.setValue(18.0)
                    dialog.rows['triangulation.max_edge_length'].editor.spin.setValue(4.5)
                    self.assertTrue(dialog.validate_and_save())

                    # Immediately reflected in the running window without restart.
                    self.assertEqual(window.viewport.keys.point_size, 11)
                    self.assertEqual(window.viewport.point_size, 11)
                    self.assertEqual(window.sidebar.point_size.value(), 11)
                    self.assertEqual(window.viewport.keys.selection_radius, 18.0)
                    self.assertEqual(window.viewport.keys.mesh_settings['max_edge_length'], 4.5)
                finally:
                    if window.settings_dialog is not None:
                        window.settings_dialog.close()
                    window.close()
                    app.processEvents()
