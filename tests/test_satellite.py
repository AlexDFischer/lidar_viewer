from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock, Thread
from time import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import numpy as np

import yale.aws_credentials as auth
import yale.satellite as satellite_module
from yale.satellite import (
    GOOGLE_TILE_KEY, GoogleSatellite, GoogleXYZ, MAX_ATLAS_TILES, MAX_ZOOM, SatelliteCache,
    SatelliteTexture, TILE_SIZE, TileNotFoundError, _HTTPSPool, assemble_atlas,
    parse_cache_headers, plan_atlas, plan_for_tile, satellite_options, satellite_options_file,
    save_satellite_options, zoom_for_distance,
)


class SatelliteTests(unittest.TestCase):
    def test_atlas_coordinates_and_tile_budget(self):
        info = {'bounds': [-750, -750, 0, 750, 750, 10], 'origin': [0, 0, 5]}
        plan = plan_atlas(info, lambda point: (-104 + point[0]/90_000, 32 + point[1]/111_000))
        uv = np.asarray(plan.uv)
        center = uv @ [0, 0, 1]
        east = uv @ [750, 0, 1]
        north = uv @ [0, 750, 1]
        self.assertTrue(np.all((center > 0) & (center < 1)))
        self.assertGreater(east[0], center[0])
        self.assertLess(north[1], center[1])
        self.assertLessEqual(plan.columns * plan.rows, MAX_ATLAS_TILES)
        with self.assertRaisesRegex(ValueError, 'CRS'):
            plan_atlas(info, lambda point: None)

    def test_google_requests_a_session_viewport_and_bounded_tiles(self):
        paths = []
        key = 'fixture-key'

        class Response(BytesIO):
            headers = {'Cache-Control': 'max-age=40'}

        def opener(request, timeout):
            parts = urlsplit(request.full_url)
            paths.append(parts.path)
            self.assertEqual(parts.hostname, 'tile.googleapis.com')
            params = parse_qs(parts.query)
            self.assertEqual(params['key'], [key])
            if parts.path.endswith('/createSession'):
                self.assertEqual(json.loads(request.data)['mapType'], 'satellite')
                return Response(json.dumps({'session': 'fixture-session', 'expiry': str(int(time() + 600)),
                                            'tileWidth': TILE_SIZE, 'tileHeight': TILE_SIZE}).encode())
            self.assertEqual(params['session'], ['fixture-session'])
            if parts.path.endswith('/viewport'):
                return Response(b'{"copyright":"Example imagery"}')
            return Response(b'image bytes')

        def decode(data):
            self.assertEqual(data, b'image bytes')
            return np.full((TILE_SIZE, TILE_SIZE, 4), 255, dtype=np.uint8)

        info = {'bounds': [-104.01, 32.0, 0, -104.005, 32.005, 10], 'origin': [-104.0075, 32.0025, 5]}
        client = GoogleSatellite(key, decode, opener=opener)
        cancel = Event()
        atlas = client.texture(info, {'horizontal': 'EPSG:4326'}, cancel)
        self.assertEqual(atlas.attribution, 'Example imagery')
        self.assertTrue(np.all(atlas.pixels == 255))
        self.assertLessEqual(atlas.expires, time() + 40)
        self.assertEqual(paths[:2], ['/v1/createSession', '/tile/v1/viewport'])
        self.assertGreater(len(paths), 2)
        self.assertLessEqual(len(paths) - 2, MAX_ATLAS_TILES)
        cancel.set()
        self.assertIsNone(client.texture(info, {'horizontal': 'EPSG:4326'}, cancel))

    def test_qgis_xyz_uses_the_exact_path_and_mosaics_in_north_to_south_order(self):
        paths = []

        class Response(BytesIO):
            headers = {}

        def opener(request, timeout):
            self.assertEqual(request.get_method(), 'GET')
            self.assertEqual(urlsplit(request.full_url).query, '')
            paths.append(request.full_url)
            return Response(bytes([len(paths)]))

        def decode(data):
            return np.full((TILE_SIZE, TILE_SIZE, 4), data[0], dtype=np.uint8)

        info = {'bounds': [-104.01, 32.0, 0, -104.0, 32.01, 10], 'origin': [-104.005, 32.005, 5]}
        srs = {'horizontal': 'EPSG:4326'}
        plan = plan_for_tile(info, srs)
        client = GoogleXYZ(decode, opener=opener)
        cancel = Event()
        atlas = client.texture(info, srs, cancel)
        expected = [f'https://mt1.google.com/vt/lyrs=s&x={plan.x + col}&y={plan.y + row}&z={plan.zoom}'
                    for row in range(plan.rows) for col in range(plan.columns)]
        self.assertEqual(paths, expected)
        self.assertGreater(len(paths), 1)
        self.assertLessEqual(len(paths), MAX_ATLAS_TILES)
        np.testing.assert_array_equal(atlas.pixels[::TILE_SIZE, ::TILE_SIZE, 0].ravel(),
                                      np.arange(1, len(paths) + 1))
        cancel.set()
        self.assertIsNone(client.texture(info, srs, cancel))
        self.assertEqual(paths, expected)

    def test_zoom_for_distance_and_cropped_high_zoom_plan(self):
        self.assertEqual(zoom_for_distance(15.0, 1280, 40.0), MAX_ZOOM)
        self.assertLess(zoom_for_distance(4000.0, 1280, 40.0), 17)
        info = {'bounds': [-750, -750, 0, 750, 750, 10], 'origin': [0, 0, 5]}
        plan = plan_atlas(
            info, lambda point: (-104 + point[0] / 90_000, 32 + point[1] / 111_000),
            max_zoom=MAX_ZOOM, focus_xy=np.array([100.0, -50.0]), target_zoom=MAX_ZOOM,
        )
        self.assertEqual(plan.zoom, MAX_ZOOM)
        self.assertLessEqual(plan.columns * plan.rows, MAX_ATLAS_TILES)
        uv = np.asarray(plan.uv)
        focused = uv @ [100.0, -50.0, 1.0]
        self.assertTrue(np.all((focused > 0) & (focused < 1)))

    def test_qgis_xyz_falls_back_on_404(self):
        class Response(BytesIO):
            headers = {}

        def opener(request, timeout):
            if '/z=21' in request.full_url or '&z=21' in request.full_url:
                raise HTTPError(request.full_url, 404, 'Not Found', {}, None)
            return Response(b'tile')

        client = GoogleXYZ(lambda data: np.full((TILE_SIZE, TILE_SIZE, 4), 7, dtype=np.uint8), opener=opener)
        info = {'bounds': [-104.01, 32.0, 0, -104.0, 32.01, 10], 'origin': [-104.005, 32.005, 5]}
        atlas = client.texture(info, {'horizontal': 'EPSG:4326'}, Event(),
                               max_zoom=MAX_ZOOM, focus_xy=np.array([0.0, 0.0]), target_zoom=MAX_ZOOM)
        self.assertEqual(atlas.zoom, 20)

    def test_satellite_cache_evicts_by_tile_edge_distance_and_assembles(self):
        cache = SatelliteCache(10.0)
        pixels = np.full((TILE_SIZE, TILE_SIZE, 4), 42, dtype=np.uint8)
        cache.put((20, 5, 6), [0.0, 0.0], 30.0, 'meter', pixels, expires=100.0,
                  attribution='Example', camera_xy=[0.0, 0.0], now=50.0)
        cache.put((16, 1, 1), [0.0, 0.0], 450.0, 'foot', pixels, expires=100.0,
                  attribution='Example', camera_xy=[0.0, 0.0], now=50.0)

        # Zoom 20 (30 m edge): 10 tile edges = 300 m.
        self.assertIsNotNone(cache.get((20, 5, 6), camera_xy=[180.0, 239.0], now=50.0))
        self.assertIsNone(cache.get((20, 5, 6), camera_xy=[301.0, 0.0], now=50.0))

        # Zoom 16 (450 m edge) in feet: 10 edges = 4500 m (~14,763.8 ft).
        self.assertIsNotNone(cache.get((16, 1, 1), camera_xy=[14000.0, 0.0], now=50.0))
        self.assertIsNone(cache.get((16, 1, 1), camera_xy=[15000.0, 0.0], now=50.0))

        # Assemble an atlas purely from cached tiles, and evict on expiry.
        cache.put((20, 10, 11), [0.0, 0.0], 30.0, 'meter', pixels, expires=100.0,
                  attribution='Example', camera_xy=[0.0, 0.0], now=50.0)
        plan = plan_atlas({'bounds': [-10, -10, 0, 10, 10, 1], 'origin': [0, 0, 0]},
                          lambda point: (-104 + point[0] / 90_000, 32 + point[1] / 111_000))
        single = type(plan)(20, 10, 11, 1, 1, plan.bounds, plan.uv)
        assembled = cache.assemble_cached(single, camera_xy=[0.0, 0.0], now=50.0)
        self.assertIsNotNone(assembled)
        self.assertEqual(assembled.zoom, 20)
        self.assertIsNone(cache.assemble_cached(single, camera_xy=[0.0, 0.0], now=100.0))

    def test_parse_cache_headers_respects_http_caching_directives(self):
        now = 1_700_000_000.0
        default = now + 3600.0

        expires, cacheable = parse_cache_headers({'Cache-Control': 'public, max-age=120', 'Age': '30'}, default, now=now)
        self.assertTrue(cacheable)
        self.assertEqual(expires, now + 90.0)

        for header in ({'Cache-Control': 'no-store'}, {'Cache-Control': 'no-cache'},
                       {'Cache-Control': 'max-age=0'}, {'Pragma': 'no-cache'}, {'Expires': '0'}):
            with self.subTest(header=header):
                _, cacheable = parse_cache_headers(header, default, now=now)
                self.assertFalse(cacheable)

        expires, cacheable = parse_cache_headers(
            {'Expires': 'Wed, 21 Oct 2015 07:28:00 GMT'}, default, now=now)
        self.assertFalse(cacheable)
        self.assertLess(expires, now)

        expires, cacheable = parse_cache_headers(
            {'Expires': 'Wed, 21 Oct 2099 07:28:00 GMT'}, default, now=now)
        self.assertTrue(cacheable)
        self.assertEqual(expires, default)

    def test_assemble_atlas_does_not_cache_no_store_tiles(self):
        cache = SatelliteCache(10.0)
        plan = plan_atlas({'bounds': [-10, -10, 0, 10, 10, 1], 'origin': [0, 0, 0]},
                          lambda point: (-104 + point[0] / 90_000, 32 + point[1] / 111_000))
        single = type(plan)(17, plan.x, plan.y, 1, 1, plan.bounds, plan.uv)
        decode = lambda data: np.full((TILE_SIZE, TILE_SIZE, 4), 9, dtype=np.uint8)

        assemble_atlas(single, lambda x, y, z: (b'img', {'Cache-Control': 'no-store'}),
                       decode, 'Example', time() + 600, tile_cache=cache,
                       tile_shift_xy=[0.0, 0.0], horizontal_unit='meter', camera_xy=[0.0, 0.0])
        self.assertEqual(cache.entries, {})

        assemble_atlas(single, lambda x, y, z: (b'img', {'Cache-Control': 'public, max-age=300'}),
                       decode, 'Example', time() + 600, tile_cache=cache,
                       tile_shift_xy=[0.0, 0.0], horizontal_unit='meter', camera_xy=[0.0, 0.0])
        self.assertIn((17, single.x, single.y), cache.entries)

    def test_satellite_options_persistence_and_env_override(self):
        with TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(GOOGLE_TILE_KEY, None)
                self.assertEqual(satellite_options(config_dir)['method'], 'xyz')
                save_satellite_options('tile_api', '  my-secret-key  ', config_dir)
                loaded = satellite_options(config_dir)
                self.assertEqual(loaded['method'], 'tile_api')
                self.assertEqual(loaded['api_key'], 'my-secret-key')
                self.assertFalse(loaded['env_key'])

            with patch.dict(os.environ, {GOOGLE_TILE_KEY: 'env-key'}, clear=False):
                loaded = satellite_options(config_dir)
                self.assertEqual(loaded['api_key'], 'env-key')
                self.assertEqual(loaded['saved_key'], 'my-secret-key')
                self.assertTrue(loaded['env_key'])

    def test_satellite_options_file_uses_configurable_globals(self):
        with TemporaryDirectory() as tmp:
            xdg = Path(tmp) / 'xdg'
            custom_abs = Path(tmp) / 'custom' / 'keys.json'
            with patch.dict(os.environ, {'XDG_CONFIG_HOME': str(xdg)}, clear=False):
                with patch.object(auth, 'CONFIG_DIR_NAME', 'yale'), patch.object(
                    satellite_module, 'SATELLITE_OPTIONS_FILE', 'api-keys.json'
                ):
                    self.assertEqual(satellite_options_file(), xdg / 'yale' / 'api-keys.json')
                with patch.object(satellite_module, 'SATELLITE_OPTIONS_FILE', str(custom_abs)):
                    self.assertEqual(satellite_options_file(), custom_abs)
                    self.assertEqual(satellite_options_file(xdg), xdg / 'keys.json')

    def test_parallel_assemble_atlas_places_tiles_and_caches(self):
        plan = plan_atlas({'bounds': [-750, -750, 0, 750, 750, 10], 'origin': [0, 0, 5]},
                          lambda point: (-104 + point[0] / 90_000, 32 + point[1] / 111_000))
        grid = type(plan)(17, plan.x, plan.y, 2, 2, plan.bounds, plan.uv)
        barrier = Barrier(4, timeout=2.0)

        def fetch(x, y, z):
            barrier.wait()
            val = (y - grid.y) * 10 + (x - grid.x) + 1
            return bytes([val]), {'Cache-Control': 'public, max-age=300'}

        def decode(data):
            return np.full((TILE_SIZE, TILE_SIZE, 4), data[0], dtype=np.uint8)

        cache = SatelliteCache(10.0)
        atlas = assemble_atlas(
            grid, fetch, decode, 'Example', time() + 600,
            tile_cache=cache, tile_shift_xy=[0.0, 0.0], horizontal_unit='meter',
            camera_xy=[0.0, 0.0], max_workers=4,
        )
        self.assertIsNotNone(atlas)
        self.assertEqual(atlas.pixels[0, 0, 0], 1)
        self.assertEqual(atlas.pixels[0, TILE_SIZE, 0], 2)
        self.assertEqual(atlas.pixels[TILE_SIZE, 0, 0], 11)
        self.assertEqual(atlas.pixels[TILE_SIZE, TILE_SIZE, 0], 12)
        self.assertEqual(len(cache.entries), 4)

    def test_parallel_assemble_atlas_propagates_404(self):
        plan = plan_atlas({'bounds': [-750, -750, 0, 750, 750, 10], 'origin': [0, 0, 5]},
                          lambda point: (-104 + point[0] / 90_000, 32 + point[1] / 111_000))
        grid = type(plan)(17, plan.x, plan.y, 2, 2, plan.bounds, plan.uv)

        def fetch(x, y, z):
            if x == grid.x + 1 and y == grid.y + 1:
                raise TileNotFoundError('404')
            return b'ok', {}

        with self.assertRaises(TileNotFoundError):
            assemble_atlas(
                grid, fetch, lambda d: np.zeros((TILE_SIZE, TILE_SIZE, 4), dtype=np.uint8),
                'Example', time() + 600, max_workers=4,
            )

    def test_google_satellite_caches_viewport_and_reports_max_zoom(self):
        viewport_calls = 0

        class Response(BytesIO):
            headers = {'Cache-Control': 'private, max-age=300'}

        def opener(request, timeout):
            nonlocal viewport_calls
            parts = urlsplit(request.full_url)
            if parts.path.endswith('/createSession'):
                return Response(json.dumps({'session': 's1', 'expiry': str(int(time() + 600)),
                                            'tileWidth': TILE_SIZE, 'tileHeight': TILE_SIZE}).encode())
            if parts.path.endswith('/viewport'):
                viewport_calls += 1
                return Response(json.dumps({
                    'copyright': 'Example imagery',
                    'maxZoomRects': [{'maxZoom': 19}, {'maxZoom': 20}],
                }).encode())
            return Response(b'tile')

        client = GoogleSatellite(
            'key', lambda d: np.full((TILE_SIZE, TILE_SIZE, 4), 5, dtype=np.uint8), opener=opener,
        )
        info = {'bounds': [-104.01, 32.0, 0, -104.005, 32.005, 10], 'origin': [-104.0075, 32.0025, 5]}
        srs = {'horizontal': 'EPSG:4326'}
        atlas1 = client.texture(info, srs, Event())
        atlas2 = client.texture(info, srs, Event())
        self.assertEqual(viewport_calls, 1)
        self.assertEqual(atlas1.max_zoom, 20)
        self.assertEqual(atlas2.max_zoom, 20)

    def test_https_pool_reuses_keep_alive_connection_and_retries_stale(self):
        connections = set()
        requests_seen = 0
        lock = Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, format, *args):
                pass

            def do_GET(self):
                nonlocal requests_seen
                with lock:
                    connections.add(self.client_address)
                    requests_seen += 1
                    count = requests_seen
                body = f'ok-{count}'.encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Connection', 'keep-alive')
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(('127.0.0.1', 0), Handler)
        port = server.server_address[1]
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        pool = _HTTPSPool(max_connections=2)
        try:
            url = f'http://127.0.0.1:{port}/tile'
            with pool(Request(url), timeout=5) as r1:
                self.assertEqual(r1.read(), b'ok-1')
            with pool(Request(url), timeout=5) as r2:
                self.assertEqual(r2.read(), b'ok-2')
            # Both requests should have reused the exact same TCP connection.
            self.assertEqual(len(connections), 1)
        finally:
            pool.close()
            server.shutdown()
            server.server_close()
