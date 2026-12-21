import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Annotated
import unittest
from unittest.mock import patch

from pydantic import BaseModel, Field

from yale.viewer_config import (
    SettingGroup, YaleSettings, delete_nested_value, diff_settings, get_nested_value,
    grouped_setting_fields, iter_setting_fields, overridden_paths, parse_settings_model,
    read_settings, set_nested_value, write_settings,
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
                'Point Cloud Downloads',
                'Google Maps Tiles',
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

    def test_diff_settings_only_keeps_non_default_entries(self):
        defaults = YaleSettings().model_dump()
        self.assertEqual(diff_settings(defaults, defaults), {})

        modified = YaleSettings.model_validate({
            'point_size_px': 7,
            'hillshade_folder': None,
            'triangulation': {'max_edge_length': 5.0},
            'class_colors': {**defaults['class_colors'], 2: '#112233'},
        }).model_dump()
        self.assertEqual(
            diff_settings(modified, defaults),
            {
                'hillshade_folder': None,
                'point_size_px': 7,
                'triangulation': {'max_edge_length': 5.0},
                'class_colors': {2: '#112233'},
            },
        )

    def test_parse_repo_settings_yaml(self):
        from yale.native_viewer import SETTINGS_PATH
        content = read_settings(SETTINGS_PATH) if SETTINGS_PATH.is_file() else {}
        model = parse_settings_model(content, SETTINGS_PATH.name)
        self.assertEqual(model.default_folder, 'default_project/')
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

                # Starts in Global scope even when a separate project folder is open,
                # showing warning icon+text on overridden fields only.
                self.assertEqual(dialog.scope, 'global')
                self.assertIn('Global Settings', dialog.scope_banner.text())
                self.assertEqual(dialog.rows['point_size_px'].editor.get_value(), 3)
                self.assertTrue(dialog.rows['point_size_px'].override_warning.isVisibleTo(dialog))
                self.assertFalse(dialog.rows['selection_radius_px'].override_warning.isVisibleTo(dialog))
                self.assertTrue(dialog.select_group('Triangulation'))
                self.assertTrue(dialog.rows['triangulation.max_edge_length'].override_warning.isVisibleTo(dialog))

                # Switching to Project scope shows project overrides and reset-to-global controls.
                dialog.set_scope('project')
                self.assertEqual(dialog.scope, 'project')
                self.assertIn('Current Project Settings', dialog.scope_banner.text())
                self.assertTrue(dialog.select_group('Display & Navigation'))
                self.assertEqual(dialog.rows['point_size_px'].editor.get_value(), 9)
                self.assertEqual(dialog.rows['triangulation.max_edge_length'].editor.get_value(), 5.0)
                self.assertEqual(dialog.rows['point_size_px'].scope_badge.text(), 'Overridden in project')
                self.assertEqual(dialog.rows['selection_radius_px'].scope_badge.text(), 'Using global setting')
                self.assertTrue(dialog.rows['selection_radius_px'].scope_badge.isVisibleTo(dialog))
                self.assertFalse(dialog.rows['default_folder'].editor.isEnabled())
                self.assertFalse(dialog.rows['point_size_px'].override_warning.isVisibleTo(dialog))

                # Edit a global setting and a project override, then save.
                dialog.set_scope('global')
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
                self.assertEqual(saved_global, {'selection_radius_px': 14.0})
                self.assertNotIn('point_size_px', saved_project)
                self.assertEqual(saved_project['triangulation']['max_edge_length'], 5.0)
                self.assertEqual(saved_project['sinkhole_extraction']['resolution'], 0.5)
            finally:
                dialog.close()
                app.processEvents()

    def test_global_scope_non_default_badge_reset_and_minimal_yaml_dump(self):
        from yale.qt_viewer import QApplication, ViewerSettings
        from yale.settings_dialog import SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            global_path = Path(tmp) / 'settings.yaml'
            write_settings(global_path, {'triangulation': {'max_edge_length': 4.5}})

            dialog = SettingsDialog(
                global_path,
                project_folder=None,
                shortcut_validator=ViewerSettings.validate_shortcuts,
            )
            try:
                self.assertEqual(dialog.scope, 'global')

                # Pre-existing non-default setting shows bold badge and Reset to default button.
                dialog.select_group('Triangulation')
                max_edge_row = dialog.rows['triangulation.max_edge_length']
                ratio_row = dialog.rows['triangulation.edge_spacing_ratio']
                self.assertTrue(max_edge_row.scope_badge.isVisibleTo(dialog))
                self.assertEqual(max_edge_row.scope_badge.text(), 'Modified from default')
                self.assertIn('font-weight: bold', max_edge_row.scope_badge.styleSheet())
                self.assertTrue(max_edge_row.reset_button.isVisibleTo(dialog))
                self.assertEqual(max_edge_row.reset_button.text(), 'Reset to default')
                self.assertFalse(ratio_row.scope_badge.isVisibleTo(dialog))
                self.assertFalse(ratio_row.reset_button.isVisibleTo(dialog))

                # Editing a default setting marks it non-default; reverting hides badge & button.
                dialog.select_group('Display & Navigation')
                ps_row = dialog.rows['point_size_px']
                self.assertFalse(ps_row.scope_badge.isVisibleTo(dialog))
                self.assertFalse(ps_row.reset_button.isVisibleTo(dialog))
                ps_row.editor.spin.setValue(8)
                self.assertTrue(ps_row.scope_badge.isVisibleTo(dialog))
                self.assertEqual(ps_row.scope_badge.text(), 'Modified from default')
                self.assertTrue(ps_row.reset_button.isVisibleTo(dialog))
                self.assertEqual(ps_row.reset_button.text(), 'Reset to default')

                # Save dumps only the two changed settings, not all defaults.
                self.assertTrue(dialog.validate_and_save())
                self.assertEqual(
                    read_settings(global_path),
                    {'point_size_px': 8, 'triangulation': {'max_edge_length': 4.5}},
                )

                # Manually reverting to default hides badge & button.
                ps_row.editor.spin.setValue(3)
                self.assertFalse(ps_row.scope_badge.isVisibleTo(dialog))
                self.assertFalse(ps_row.reset_button.isVisibleTo(dialog))

                # Clicking Reset to default resets the editor value and removes it from saved YAML.
                dialog.select_group('Triangulation')
                max_edge_row.reset_button.click()
                self.assertEqual(max_edge_row.editor.get_value(), 2.0)
                self.assertFalse(max_edge_row.scope_badge.isVisibleTo(dialog))
                self.assertFalse(max_edge_row.reset_button.isVisibleTo(dialog))

                self.assertTrue(dialog.validate_and_save())
                self.assertEqual(read_settings(global_path), {})
                self.assertIn('# Global YALE settings overrides.', global_path.read_text(encoding='utf-8'))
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

    def test_downloads_group_embeds_aws_and_google_api_key_controls(self):
        from yale.downloads import PAID_PROVIDER, paid_ledger
        from yale.qt_viewer import AwsCredentialsPanel, QApplication, ViewerSettings
        from yale.satellite import satellite_options
        from yale.settings_dialog import SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xdg = root / 'xdg'
            global_path = root / 'settings.yaml'
            write_settings(global_path, {})

            with patch.dict(os.environ, {'XDG_CONFIG_HOME': str(xdg)}, clear=False):
                os.environ.pop('GOOGLE_MAPS_TILE_API_KEY', None)
                dialog = SettingsDialog(
                    global_path,
                    shortcut_validator=ViewerSettings.validate_shortcuts,
                    aws_credentials_factory=AwsCredentialsPanel,
                    initial_group='Point Cloud Downloads',
                )
                try:
                    self.assertEqual(dialog.current_group, 'Point Cloud Downloads')
                    self.assertIsInstance(dialog._aws_credentials_panel, AwsCredentialsPanel)
                    self.assertTrue(dialog._aws_section.isHidden())
                    self.assertTrue(dialog._google_api_section.isHidden())

                    # Switching to paid point cloud provider shows AWS panel + limits.
                    pc_combo = dialog.rows['downloads.point_cloud_method'].editor.combo
                    pc_combo.setCurrentIndex(pc_combo.findData(PAID_PROVIDER))
                    self.assertFalse(dialog._aws_section.isHidden())
                    rate_desc = dialog.rows['downloads.aws_usd_per_gib'].desc_label
                    self.assertTrue(rate_desc.openExternalLinks())
                    self.assertIn('<a href="https://registry.opendata.aws/usgs-lidar/">', rate_desc.text())
                    self.assertIn('<a href="https://aws.amazon.com/s3/pricing/">', rate_desc.text())
                    dialog.rows['downloads.aws_monthly_usd_limit'].editor.spin.setValue(2.5)
                    dialog.rows['downloads.aws_monthly_gib_limit'].editor.spin.setValue(12.0)

                    # Switching to Google Map Tiles API requires an API key and selects Google Maps Tiles.
                    sat_combo = dialog.rows['downloads.satellite_method'].editor.combo
                    sat_combo.setCurrentIndex(sat_combo.findData('tile_api'))
                    self.assertFalse(dialog._google_api_section.isHidden())
                    self.assertFalse(dialog.validate_and_save())
                    self.assertEqual(dialog.current_group, 'Google Maps Tiles')
                    self.assertIn('Google Map Tiles API key', dialog.error_label.text())

                    # Providing the key succeeds, saves key to XDG config (not settings.yaml), and updates ledger.
                    dialog._google_api_key_edit.setText('test-google-key')
                    self.assertTrue(dialog.validate_and_save())

                    saved_yaml = global_path.read_text(encoding='utf-8')
                    self.assertNotIn('test-google-key', saved_yaml)
                    saved_data = read_settings(global_path)
                    self.assertEqual(saved_data['downloads']['point_cloud_method'], PAID_PROVIDER)
                    self.assertEqual(saved_data['downloads']['satellite_method'], 'tile_api')
                    self.assertEqual(saved_data['downloads']['aws_monthly_usd_limit'], 2.5)
                    self.assertEqual(paid_ledger().settings()['monthly_usd'], 2.5)
                    self.assertEqual(paid_ledger().settings()['monthly_gib'], 12.0)
                    self.assertEqual(satellite_options(method_override='tile_api')['api_key'], 'test-google-key')
                finally:
                    dialog.close()
                    app.processEvents()

    def test_closing_with_unsaved_changes_prompts_confirmation(self):
        from yale.qt_viewer import QApplication, ViewerSettings
        from yale.settings_dialog import QMessageBox, SettingsDialog

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            global_path = Path(tmp) / 'settings.yaml'
            write_settings(global_path, {})

            dialog = SettingsDialog(
                global_path,
                shortcut_validator=ViewerSettings.validate_shortcuts,
            )
            try:
                dialog.show()
                app.processEvents()
                self.assertFalse(dialog.has_unsaved_changes())

                # Unsaved edit prompts on close; Cancel keeps dialog open.
                dialog.rows['point_size_px'].editor.spin.setValue(9)
                self.assertTrue(dialog.has_unsaved_changes())
                with patch.object(
                    QMessageBox, 'warning', return_value=QMessageBox.StandardButton.Cancel
                ) as warn_mock:
                    dialog.close()
                    app.processEvents()
                    self.assertEqual(warn_mock.call_count, 1)
                    self.assertTrue(dialog.isVisible())

                # Reverting the change back to saved value closes without prompting.
                dialog.rows['point_size_px'].editor.spin.setValue(3)
                self.assertFalse(dialog.has_unsaved_changes())
                with patch.object(QMessageBox, 'warning') as warn_mock:
                    dialog.close()
                    app.processEvents()
                    self.assertEqual(warn_mock.call_count, 0)
                    self.assertFalse(dialog.isVisible())

                # Re-open, apply a change, then close without prompting.
                dialog.show()
                app.processEvents()
                dialog.rows['point_size_px'].editor.spin.setValue(7)
                self.assertTrue(dialog.validate_and_save())
                self.assertFalse(dialog.has_unsaved_changes())

                # Make another unapplied edit and confirm Discard closes without saving it.
                dialog.rows['point_size_px'].editor.spin.setValue(12)
                self.assertTrue(dialog.has_unsaved_changes())
                with patch.object(
                    QMessageBox, 'warning', return_value=QMessageBox.StandardButton.Discard
                ) as warn_mock:
                    dialog.close()
                    app.processEvents()
                    self.assertEqual(warn_mock.call_count, 1)
                    self.assertFalse(dialog.isVisible())
                self.assertEqual(read_settings(global_path), {'point_size_px': 7})
            finally:
                dialog.done(0)
                app.processEvents()
