import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from yale.local_tiles import catalog_local_tiles, remember_directories, startup_scene


def find_local_tiles(cache, directories, xy, crs, reader):
    return catalog_local_tiles(cache, directories, reader, xy=xy, signature=crs)


def write_tile(path, west, east):
    data = bytearray(300)
    data[:4] = b'LASF'
    data[24:26] = bytes((1, 2))
    struct.pack_into('<I', data, 107, 1)
    struct.pack_into('<6d', data, 179, east, west, 20, 10, 100, 80)
    path.write_bytes(data)


class LocalTileIndexTests(unittest.TestCase):
    def test_startup_catalog_can_be_scoped_to_selected_folders(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cache = root / 'cache'
            project = root / 'project'
            old = root / 'other'
            project.mkdir()
            old.mkdir()
            for target in (project / 'anchor.laz', project / 'neighbor.laz', old / 'old.laz'):
                write_tile(target, 0, 10)
            reader = Mock(return_value=dict(horizontal='A'))
            remember_directories(cache, [old])
            all_entries = catalog_local_tiles(cache, [project], reader)
            self.assertEqual(len(all_entries), 3)
            entries = catalog_local_tiles(cache, [project], reader, include_remembered=False)
            self.assertEqual(len(entries), 2)
            self.assertEqual({Path(entry['path']).parent for entry in entries}, {project})
            self.assertEqual(startup_scene(entries), entries)

    def test_startup_scene_uses_largest_compatible_group(self):
        def tile(path, horizontal, vertical=None):
            return dict(path=path, srs=dict(horizontal=horizontal, vertical=vertical))
        entries = [tile('first', 'B'), tile('second', 'A', 'V'), tile('third', 'A', 'V'),
                   tile('fourth', None), tile('fifth', None), tile('sixth', 'A', 'different')]
        self.assertEqual(startup_scene(entries), entries[1:3])
        self.assertEqual(startup_scene([]), [])

    def test_remembered_folder_bounds_and_crs_match_without_rereading_headers(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            downloads = root / 'downloads'
            downloads.mkdir()
            cache = root / 'cache'
            tile = downloads / 'hashed_tile.laz'
            other = downloads / 'wrong_crs.las'
            write_tile(tile, 0, 10)
            write_tile(other, 0, 10)
            reader = Mock(side_effect=lambda path: dict(horizontal='A' if path == tile else 'B',
                                                       vertical='height'))
            remember_directories(cache, [downloads])
            result = find_local_tiles(cache, [], (5, 15), ('A', 'height'), reader)
            self.assertEqual([entry['path'] for entry in result], [str(tile)])
            self.assertEqual(reader.call_count, 2)
            reader.reset_mock()
            self.assertEqual(find_local_tiles(cache, [], (5, 15), ('A', 'height'), reader), result)
            reader.assert_not_called()
            self.assertEqual(find_local_tiles(cache, [], (5, 15), ('A', 'other height'), reader), [])

    def test_changed_removed_and_unreadable_tiles(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / 'cache'
            tile = root / 'tile.laz'
            reader = Mock(return_value=dict(horizontal='A'))
            write_tile(tile, 0, 10)
            self.assertTrue(find_local_tiles(cache, [root], (10, 15), ('A', None), reader))
            original_time = tile.stat().st_mtime_ns
            write_tile(tile, 20, 30)
            os.utime(tile, ns=(original_time, original_time + 1_000_000_000))
            self.assertFalse(find_local_tiles(cache, [root], (10, 15), ('A', None), reader))
            self.assertTrue(find_local_tiles(cache, [root], (25, 15), ('A', None), reader))
            tile.write_bytes(b'broken')
            self.assertFalse(find_local_tiles(cache, [root], (25, 15), ('A', None), reader))
            write_tile(tile, 20, 30)
            self.assertTrue(find_local_tiles(cache, [root], (25, 15), ('A', None), reader))
            tile.unlink()
            self.assertFalse(find_local_tiles(cache, [root], (25, 15), ('A', None), reader))
