import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Annotated
import unittest
from unittest.mock import patch

from pydantic import BaseModel, Field

from yale.viewer_config import (
    SettingGroup, YaleSettings, delete_nested_value, get_nested_value, grouped_setting_fields,
    iter_setting_fields, overridden_paths, parse_settings_model, read_settings, set_nested_value,
    write_settings,
)


class SettingsModelTests(unittest.TestCase):
    def test_all_fields_have_titles_descriptions_and_groups(self):
        specs = iter_setting_fields(YaleSettings)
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
            self.assertTrue(spec.group.strip(), f'Missing group for {spec.path}')

    def test_grouped_setting_fields_and_annotation_override(self):
        grouped = grouped_setting_fields(YaleSettings)
        group_names = [name for name, _specs in grouped]
        self.assertEqual(
            group_names,
            [
                'Folders',
                'QGIS Integration',
                'Display & Navigation',
                'Triangulation',
                'Sinkhole Extraction',
                'Sidebar',
                'Keyboard Shortcuts',
                'Classification Colors',
            ],
        )
        flattened = [spec.path for _name, specs in grouped for spec in specs]
        self.assertEqual(set(flattened), {spec.path for spec in iter_setting_fields(YaleSettings)})
        self.assertEqual(len(flattened), len(set(flattened)))

        # Child field SettingGroup overrides parent model SettingGroup.
        class Child(BaseModel):
            inherited: int = Field(default=1)
            overridden: Annotated[int, SettingGroup('Custom')] = Field(default=2)

        class Parent(BaseModel):
            child: Annotated[Child, SettingGroup('ParentGroup')] = Field(default_factory=Child)

        by_path = {spec.path: spec.group for spec in iter_setting_fields(Parent)}
        self.assertEqual(by_path['child.inherited'], 'ParentGroup')
        self.assertEqual(by_path['child.overridden'], 'Custom')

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
        from yale.native_viewer import SETTINGS_PATH
        model = parse_settings_model(read_settings(SETTINGS_PATH), SETTINGS_PATH.name)
        self.assertEqual(model.default_folder, 'downloads/')
        self.assertGreaterEqual(model.point_size_px, 1)


class SettingsDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    def test_dialog_scope_toggle_override_warnings_and_save(self):
        from yale.qt_viewer import QApplication, ViewerSettings
        from yale.settings_dialog import SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'settings.yaml'
            project_dir = root / 'my_project'
            project_dir.mkdir()
            project_path = project_dir / 'settings.yaml'

            write_settings(global_path, YaleSettings().model_dump())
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
                # Built from every Pydantic field in YaleSettings, organized into left-side groups.
                expected_paths = {spec.path for spec in iter_setting_fields(YaleSettings)}
                self.assertEqual(set(dialog.rows.keys()), expected_paths)
                expected_groups = [name for name, _specs in grouped_setting_fields(YaleSettings)]
                self.assertEqual(dialog.group_names, expected_groups)
                self.assertEqual(dialog.group_list.count(), len(expected_groups))
                self.assertEqual(dialog.current_group, 'Folders')
                self.assertTrue(dialog.rows['default_folder'].isVisibleTo(dialog))
                self.assertFalse(dialog.rows['point_size_px'].isVisibleTo(dialog))

                # Selecting a group on the left switches the visible page.
                self.assertTrue(dialog.select_group('Display & Navigation'))
                self.assertEqual(dialog.current_group, 'Display & Navigation')
                self.assertTrue(dialog.rows['point_size_px'].isVisibleTo(dialog))
                self.assertFalse(dialog.rows['default_folder'].isVisibleTo(dialog))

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
                self.assertFalse(dialog.rows['selection_radius_px'].override_warning.isVisibleTo(dialog))
                self.assertTrue(dialog.select_group('Triangulation'))
                self.assertTrue(dialog.rows['triangulation.max_edge_length'].override_warning.isVisibleTo(dialog))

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
        from yale.qt_viewer import QApplication, ViewerSettings
        from yale.settings_dialog import SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            global_path = Path(tmp) / 'settings.yaml'
            write_settings(global_path, YaleSettings().model_dump())

            dialog = SettingsDialog(
                global_path,
                project_folder=None,
                shortcut_validator=ViewerSettings.validate_shortcuts,
            )
            try:
                self.assertEqual(dialog.scope, 'global')
                self.assertFalse(dialog.project_radio.isEnabled())

                # Invalid colormap range: min >= max (also switches to Sinkhole Extraction group)
                dialog.rows['sinkhole_extraction.min_depth_for_colormap'].editor.spin.setValue(8.0)
                self.assertFalse(dialog.validate_and_save())
                self.assertIn('min_depth_for_colormap', dialog.error_label.text())
                self.assertEqual(dialog.current_group, 'Sinkhole Extraction')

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
        from yale.qt_viewer import QApplication, YaleWindow, ViewerSettings
        import yale.qt_viewer as qt_viewer

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            global_path = root / 'settings.yaml'
            project_dir = root / 'proj'
            project_dir.mkdir()
            write_settings(global_path, YaleSettings().model_dump())
            keys = ViewerSettings(global_path, read_settings(global_path))

            args = SimpleNamespace(tile=None, tile_dirs=[project_dir], cache_dir=None, benchmark=None)
            with patch.object(qt_viewer, 'SETTINGS_PATH', global_path), \
                    patch.object(YaleWindow, 'open_local_catalog'):
                window = YaleWindow(args, keys)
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
