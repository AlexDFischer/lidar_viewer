from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import urlsplit

from yale import debug as yale_debug
from yale.downloads import DownloadTile, USGSIndexPublic, USGSRequesterPays
from yale.lidar_catalog import (
    HOBU_RESOURCES_URL,
    MAPSERVER_URL,
    PRD_TNM_STAGED_PREFIX,
    ROCKYWEB_PROJECTS,
    CatalogError,
    ElevationIndexCatalog,
)


LPC_LINK = f'{ROCKYWEB_PROJECTS}/KY_CentralEast_A23/KY_CentralEast_1_A23'
VPC_URL = f'{LPC_LINK}/KY_CentralEast_1_A23.vpc'
VPC_S3_URL = f'{PRD_TNM_STAGED_PREFIX}Elevation/LPC/Projects/KY_CentralEast_A23/KY_CentralEast_1_A23/KY_CentralEast_1_A23.vpc'

SAMPLE_MAPSERVER = {
    'features': [{
        'attributes': {
            'project': 'KY_CentralEast_A23',
            'workunit': 'KY_CentralEast_1_A23',
            'lpc_link': LPC_LINK,
            'horiz_crs': '6473',
            'vert_crs': '6360',
        },
    }],
}

SAMPLE_VPC = {
    'type': 'FeatureCollection',
    'features': [
        {
            'id': 'tile_inside',
            'bbox': [-86.12, 37.18, 100.0, -86.09, 37.21, 200.0],
            'assets': {'data': {'href': './LAZ/tile_inside.laz'}},
        },
        {
            'id': 'tile_outside',
            'bbox': [-85.00, 38.00, 100.0, -84.99, 38.01, 200.0],
            'assets': {'data': {'href': './LAZ/tile_outside.laz'}},
        },
        {
            'id': 'tile_bad_host',
            'bbox': [-86.12, 37.18, 100.0, -86.09, 37.21, 200.0],
            'assets': {'data': {'href': 'https://evil.example/tile.laz'}},
        },
    ],
}

SAMPLE_HOBU = {
    'type': 'FeatureCollection',
    'features': [
        {
            'type': 'Feature',
            'properties': {'name': 'KY_CentralEast_1_A23'},
            'geometry': {
                'type': 'Polygon',
                'coordinates': [[[-86.2, 37.1], [-86.0, 37.1], [-86.0, 37.3], [-86.2, 37.3], [-86.2, 37.1]]],
            },
        },
        {
            'type': 'Feature',
            'properties': {'name': 'WA_FarAway_2021'},
            'geometry': {
                'type': 'Polygon',
                'coordinates': [[[-122.4, 47.5], [-122.2, 47.5], [-122.2, 47.7], [-122.4, 47.7], [-122.4, 47.5]]],
            },
        },
    ],
}


class FakeResponse(BytesIO):
    status = 200

    def __init__(self, body=b'', headers=None):
        super().__init__(body)
        self.headers = headers or {}


class FakeOpener:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def open(self, request, timeout=None):
        self.calls.append((request.get_method(), request.full_url))
        return self.handler(request)


class LidarCatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache_dir = Path(tmp.name) / 'catalog'

    def test_mapserver_and_vpc_filters_bounds_and_caches_vpc(self):
        def handler(req):
            if req.full_url.startswith(MAPSERVER_URL):
                return FakeResponse(json.dumps(SAMPLE_MAPSERVER).encode())
            if req.full_url == VPC_S3_URL:
                return FakeResponse(json.dumps(SAMPLE_VPC).encode())
            raise AssertionError(f'Unexpected URL: {req.full_url}')

        opener = FakeOpener(handler)
        catalog = ElevationIndexCatalog(opener=opener, cache_dir=self.cache_dir)
        bounds = [(-86.11, 37.19, -86.10, 37.20)]

        tiles, truncated = catalog.search(bounds)
        self.assertFalse(truncated)
        self.assertEqual([t.name for t in tiles], ['tile_inside.laz'])
        self.assertEqual(tiles[0].url, f'{LPC_LINK}/LAZ/tile_inside.laz')
        self.assertEqual(tiles[0].size, None)
        self.assertEqual(tiles[0].bounds, (-86.12, 37.18, -86.09, 37.21))
        self.assertEqual(sum(1 for _, u in opener.calls if u == VPC_S3_URL), 1)

        # Second search should reuse cached VPC without fetching it again.
        tiles_again, _ = catalog.search(bounds)
        self.assertEqual([t.name for t in tiles_again], ['tile_inside.laz'])
        self.assertEqual(sum(1 for _, u in opener.calls if u == VPC_S3_URL), 1)

    def test_vpc_falls_back_to_rockyweb_when_prd_tnm_missing(self):
        def handler(req):
            if req.full_url.startswith(MAPSERVER_URL):
                return FakeResponse(json.dumps(SAMPLE_MAPSERVER).encode())
            if req.full_url == VPC_S3_URL:
                raise HTTPError(req.full_url, 404, 'Not Found', {}, None)
            if req.full_url == VPC_URL:
                return FakeResponse(json.dumps(SAMPLE_VPC).encode())
            raise AssertionError(f'Unexpected URL: {req.full_url}')

        opener = FakeOpener(handler)
        catalog = ElevationIndexCatalog(opener=opener, cache_dir=self.cache_dir)
        tiles, _ = catalog.search([(-86.11, 37.19, -86.10, 37.20)])
        self.assertEqual([t.name for t in tiles], ['tile_inside.laz'])
        self.assertIn(('GET', VPC_S3_URL), opener.calls)
        self.assertIn(('GET', VPC_URL), opener.calls)

    def test_hobu_fallback_when_mapserver_fails(self):
        hobu_vpc_url = f'{PRD_TNM_STAGED_PREFIX}Elevation/LPC/Projects/KY_CentralEast_1_A23/KY_CentralEast_1_A23.vpc'

        def handler(req):
            if req.full_url.startswith(MAPSERVER_URL):
                raise HTTPError(req.full_url, 504, 'Gateway Timeout', {}, None)
            if req.full_url == HOBU_RESOURCES_URL:
                return FakeResponse(json.dumps(SAMPLE_HOBU).encode())
            if req.full_url == hobu_vpc_url:
                return FakeResponse(json.dumps(SAMPLE_VPC).encode())
            raise AssertionError(f'Unexpected URL: {req.full_url}')

        opener = FakeOpener(handler)
        catalog = ElevationIndexCatalog(opener=opener, cache_dir=self.cache_dir)
        tiles, _ = catalog.search([(-86.11, 37.19, -86.10, 37.20)])
        self.assertEqual([t.name for t in tiles], ['tile_inside.laz'])
        self.assertTrue((self.cache_dir / 'hobu-resources.geojson').is_file())

    def test_usgs_index_public_falls_back_to_tnmaccess(self):
        broken_index = Mock()
        broken_index.search.side_effect = CatalogError('down')

        tnm_url = f'{LPC_LINK}/LAZ/fallback.laz'

        def handler(req):
            self.assertEqual(urlsplit(req.full_url).hostname, 'tnmaccess.nationalmap.gov')
            return FakeResponse(json.dumps({
                'total': 1,
                'items': [{'downloadURL': tnm_url, 'sizeInBytes': 1234, 'title': 'Fallback'}],
            }).encode())

        provider = USGSIndexPublic(opener=FakeOpener(handler), index_catalog=broken_index)
        tiles, truncated = provider.search([(-86.11, 37.19, -86.10, 37.20)])
        self.assertFalse(truncated)
        self.assertEqual([t.locator for t in tiles], [tnm_url])
        self.assertEqual(tiles[0].size, 1234)

    def test_requester_pays_populates_missing_size_via_s3_head(self):
        from yale.aws_credentials import ResolvedCredentials
        from yale.aws_lidar import LidarS3

        home = self.cache_dir.parent
        tile_url = f'{LPC_LINK}/LAZ/tile_inside.laz'
        catalog = Mock()
        catalog.search.return_value = ([
            DownloadTile('tile_inside.laz', tile_url, None, 'KY_CentralEast_1_A23', (-86.12, 37.18, -86.09, 37.21)),
        ], False)

        s3_calls = []

        class S3Opener:
            def open(self, request, timeout=None):
                s3_calls.append((request.method, urlsplit(request.full_url).path))
                return FakeResponse(headers={'Content-Length': '987654', 'ETag': '"etag-1"'})

        creds = ResolvedCredentials({
            'access_key_id': 'AKIAEXAMPLE1234567890',
            'secret_access_key': 'exampleSecretKey01234567890123456789',
            'session_token': 'example-session-token',
        }, 'test')

        with patch.dict(os.environ, {'XDG_CONFIG_HOME': str(home / 'config')}):
            provider = USGSRequesterPays(
                catalog=catalog,
                client_factory=lambda directory, state: LidarS3(directory, state, S3Opener()),
                credentials=lambda: creds,
            )
            tiles, _ = provider.search([(-86.11, 37.19, -86.10, 37.20)])

        self.assertEqual(len(tiles), 1)
        self.assertEqual(tiles[0].size, 987654)
        self.assertEqual(tiles[0].locator, 'Projects/KY_CentralEast_A23/KY_CentralEast_1_A23/LAZ/tile_inside.laz')
        self.assertEqual(s3_calls, [('HEAD', '/Projects/KY_CentralEast_A23/KY_CentralEast_1_A23/LAZ/tile_inside.laz')])
        catalog.tile_size.assert_not_called()

    def test_untrusted_url_rejected(self):
        catalog = ElevationIndexCatalog(opener=FakeOpener(lambda r: FakeResponse(b'{}')), cache_dir=self.cache_dir)
        with self.assertRaises(CatalogError):
            catalog.head_size('https://evil.example/file.laz')

    def test_debug_flag_logs_to_stdout_and_propagates_env(self):
        prev = yale_debug.is_debug()
        self.addCleanup(yale_debug.set_debug, prev)
        self.addCleanup(yale_debug.set_debug_stream, None)

        yale_debug.set_debug(False)
        self.assertNotIn(yale_debug.DEBUG_ENV, os.environ)
        buf = StringIO()
        with patch('sys.stdout', buf):
            yale_debug.debug_log('test', 'hidden')
        self.assertEqual(buf.getvalue(), '')

        yale_debug.set_debug(True)
        self.assertTrue(yale_debug.DEBUG)
        self.assertEqual(os.environ.get(yale_debug.DEBUG_ENV), '1')
        with patch('sys.stdout', buf):
            yale_debug.debug_log('catalog', 'HTTP GET start')
        self.assertIn('[YALE DEBUG', buf.getvalue())
        self.assertIn('[catalog] HTTP GET start', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
