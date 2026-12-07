from pathlib import Path
import unittest

from viewer_config import (
    SIDEBAR_SECTIONS, center_pick_backend, default_folder, folder_cache, mesh_settings,
    satellite_cache_tile_distances, sidebar_sections, sinkhole_settings,
)


class ViewerConfigTests(unittest.TestCase):
    def test_default_folder_and_cache(self):
        settings = Path('/project/viewer/settings.yaml')
        self.assertEqual(default_folder({}, settings), Path('/project/viewer/downloads'))
        folder = default_folder({'default_folder': 'test project'}, settings)
        self.assertEqual(folder_cache(folder), Path('/project/viewer/test project/.cache/full-resolution'))
        self.assertEqual(default_folder({'default_folder': '/tiles'}, settings), Path('/tiles'))
        with self.assertRaisesRegex(ValueError, 'default_folder'):
            default_folder({'default_folder': ''}, settings)

    def test_sidebar_order_and_expansion(self):
        config = Path('/viewer/settings.yaml')
        self.assertEqual(sidebar_sections({}, config), tuple((name, True) for name in SIDEBAR_SECTIONS))
        entries = [{'section': 'navigation', 'expanded': False}, {'section': 'coordinates'}]
        self.assertEqual(sidebar_sections({'sidebar_sections': entries}, config), (
            ('navigation', False), ('coordinates', True), ('classifications', True),
            ('tile_overview', True), ('jump_to_point', True), ('selected_point', True),
            ('triangulation', True), ('sinkhole_extraction', True),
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
        self.assertEqual(settings, {'max_edge_length': 1., 'edge_spacing_ratio': 1.8, 'spacing_neighbors': 6})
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
            {'unknown': 1},
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'sinkhole_extraction'):
                sinkhole_settings({'sinkhole_extraction': value}, 'settings.yaml')
