"""Measure catalog scaling and tile residency with Qt Widgets and offscreen OpenGL."""
from argparse import ArgumentParser
import json
from pathlib import Path
import os
import resource
import tempfile
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pdal

import qt_viewer as qt
from yale.full_resolution import VERTEX
from yale.native_viewer import Camera, Renderer, SETTINGS_PATH, init_sdl
from yale.viewer_config import read_settings


def timing(samples):
    return f'{np.median(samples) * 1000:.2f} ms median, {np.percentile(samples, 95) * 1000:.2f} ms p95'


def measure_catalog(keys, frames):
    print('Catalog update and overview paint (no GPU draw)')
    view = qt.YaleViewport(keys)
    overview = qt.TileOverview()
    overview.resize(300, 144)
    view.camera = Camera({'bounds': [-50, -50, -10, 50, 50, 10]}, 1.6)
    view.camera.fit(1.6, top=True)
    for count in (4, 76, 512):
        view.tiles = {}
        for index in range(count):
            shift = np.array([index % 24 * 100, index // 24 * 100, 0.])
            bounds = np.r_[shift - [50, 50, 10], shift + [50, 50, 10]].tolist()
            view.add_tile(dict(path=f'tile-{index}', info=dict(bounds=bounds)), np.zeros(3))
        view.update_scene_bounds()
        overview.set_tiles(view.tiles)
        selection, paints = [], []
        for frame in range(frames):
            view.camera.position[:2] = (40 + frame % 20, 44)
            start = perf_counter()
            view.update_neighborhood()
            selection.append(perf_counter() - start)
            overview.set_view(view.camera, view.camera.matrix(1.6), view.wanted_tiles, view.tile_edge)
            start = perf_counter()
            overview.grab()
            paints.append(perf_counter() - start)
        print(f'{count:>3} tiles | neighborhood {timing(selection)} | overview {timing(paints)}')


def write_tiles(directory, points_per_tile):
    rng = np.random.default_rng(15)
    points = np.zeros(points_per_tile, dtype=[(axis, 'f8') for axis in 'XYZ'] + [('Classification', 'u1')])
    points['Z'] = rng.uniform(98, 102, points_per_tile)
    points['Classification'] = rng.choice([1, 2, 5], points_per_tile)
    for y in range(2):
        for x in range(4):
            points['X'] = 500000 + 100*x + rng.uniform(0, 100, points_per_tile)
            points['Y'] = 4000000 + 100*y + rng.uniform(0, 100, points_per_tile)
            points['X'][:2] = [500000 + 100*x, 500100 + 100*x]
            points['Y'][:2] = [4000000 + 100*y, 4000100 + 100*y]
            stage = {'type': 'writers.las', 'filename': str(directory/f'tile-{x}-{y}.laz'),
                     'a_srs': 'EPSG:32613', 'compression': True}
            pdal.Pipeline(json.dumps([stage]), arrays=[points]).execute()


def measure_residency(app, keys, points_per_tile, frames):
    with tempfile.TemporaryDirectory(prefix='yale-residency-') as directory:
        root = Path(directory)
        write_tiles(root, points_per_tile)
        args = SimpleNamespace(tile=None, tile_dirs=[root], cache_dir=root/'cache', benchmark=None)
        sdl, gl_window, gl_context = init_sdl(True)
        renderer = Renderer(sdl.SDL_GL_GetProcAddress)
        print('Headless OpenGL renderer:', renderer.GetString(0x1f01).decode())
        with patch.object(qt.YaleWindow, 'check_context', lambda self: None):
            window = qt.YaleWindow(args, keys)
        view = window.viewport
        view.renderer = renderer
        window.show()
        peak = 0

        def paint():
            nonlocal peak
            app.processEvents()
            view.paintGL()
            renderer.Finish()
            renderer.check_error('tile residency benchmark')
            counts = [renderer.count, *(item.count for item in view.neighbor_renderers.values())]
            peak = max(peak, sum(counts) * VERTEX.itemsize)
            if sum(bool(count) for count in counts) > 4:
                raise RuntimeError('More than four point buffers were resident')

        def wait_for_tiles(expected):
            start = perf_counter()
            while perf_counter() - start < 180:
                paint()
                if set(view.drawn_tiles) == expected:
                    return perf_counter() - start
                sleep(.002)
            raise RuntimeError(f'Tile transition timed out: {window.statusBar().currentMessage()}')

        def center(x, y):
            view.camera.position[:2] = x, y
            view.change_view()
            return wait_for_tiles(set(view.wanted_tiles))

        def frame_times():
            values = []
            for _ in range(frames):
                start = perf_counter()
                paint()
                values.append(perf_counter() - start)
            return timing(values)

        try:
            def tile(x, y):
                return str(root/f'tile-{x}-{y}.laz')

            wait_for_tiles({tile(0, 0)})
            print(f'One resident tile × {points_per_tile:,} points | {frame_times()}')
            first_corner = center(49, 49)
            if len(view.drawn_tiles) != 4:
                raise RuntimeError('Expected four resident tiles at the corner')
            print(f'Four resident tiles | {frame_times()}')
            distant = center(300, 100)
            if view.drawn_tiles != (tile(3, 1),) or renderer.count or len(view.neighbor_renderers) != 1:
                raise RuntimeError('Distant point buffers were not evicted')
            if 'picker' in view.tile or 'source_rows' in view.tile:
                raise RuntimeError('The evicted initial tile kept its point mappings')
            revisit = center(49, 49)
            if 'picker' not in view.tile or 'source_rows' not in view.tile:
                raise RuntimeError('Revisiting the initial tile did not restore point picking')
            print(f'Corner first approach {first_corner*1000:.0f} ms | distant tile {distant*1000:.0f} ms | '
                  f'corner revisit {revisit*1000:.0f} ms')
            print(f'Peak resident point-buffer allocation: {peak / 1024**2:.1f} MiB (calculated, no meshes)')
            print(f'Peak benchmark process RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB')
        finally:
            view.release_neighbors()
            view.renderer = None
            window.close()
            renderer.close()
            sdl.SDL_GL_DeleteContext(gl_context)
            sdl.SDL_DestroyWindow(gl_window)
            sdl.SDL_Quit()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=60)
    parser.add_argument('--points-per-tile', type=int, default=250_000)
    parser.add_argument('--catalog-only', action='store_true')
    args = parser.parse_args()
    if args.frames < 1 or args.points_per_tile < 2:
        parser.error('Frames must be positive and tiles need at least two points.')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    os.environ.setdefault('SDL_VIDEODRIVER', 'offscreen')
    app = qt.QApplication([])
    global_content = read_settings(SETTINGS_PATH) if SETTINGS_PATH.is_file() else {}
    keys = qt.ViewerSettings(SETTINGS_PATH, global_content)
    measure_catalog(keys, args.frames)
    if not args.catalog_only:
        measure_residency(app, keys, args.points_per_tile, args.frames)


if __name__ == '__main__':
    main()
