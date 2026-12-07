from dataclasses import asdict
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import urlsplit

from terrain.aws_lidar import LidarS3, LimitError
from terrain.aws_credentials import ResolvedCredentials
from terrain.downloads import (
    FREE_PROVIDER, PAID_PROVIDER, DownloadError, DownloadTile, USGSRequesterPays,
    download_method, paid_estimate, paid_ledger, requester_pays_key, save_download_method,
)


KEY = 'Projects/Test_Survey/tile.laz'
BODY = b'LASF' + bytes(4092)
CREDENTIALS = ResolvedCredentials({
    'access_key_id': 'AKIAEXAMPLE1234567890',
    'secret_access_key': 'exampleSecretKey01234567890123456789',
    'session_token': 'example-session-token',
}, 'test')


class Response(BytesIO):
    def __init__(self, body=b'', size=len(BODY)):
        super().__init__(body)
        self.headers = {'Content-Length': str(size), 'ETag': '"version-1"'}


class RequesterPaysTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        environment = patch.dict(os.environ, {'XDG_CONFIG_HOME': str(home/'config')})
        environment.start()
        self.addCleanup(environment.stop)
        self.directory = home/'downloads'
        self.directory.mkdir()
        self.requests = []
        self.head_size = len(BODY)
        self.head_errors = {}

        def client_factory(directory, state):
            return LidarS3(directory, state, self)

        self.provider = USGSRequesterPays(client_factory=client_factory, credentials=lambda: CREDENTIALS)

    def open(self, request, timeout):
        self.requests.append(request)
        if request.method == 'HEAD':
            path = urlsplit(request.full_url).path.removeprefix('/')
            if path in self.head_errors:
                raise HTTPError(request.full_url, self.head_errors[path], 'test error', {}, None)
            return Response(size=self.head_size)
        return Response(BODY)

    def test_catalog_builds_s3_keys_without_credentials_or_aws_requests(self):
        catalog = Mock()
        catalog.search.return_value = ([
            DownloadTile('tile.laz', f'https://rockyweb.usgs.gov/staged/Elevation/LPC/Projects/Test_Survey/LAZ/tile.laz',
                         len(BODY), 'Test Survey', (-105, 32, -104, 33)),
            DownloadTile('unknown.laz', 'https://rockyweb.usgs.gov/staged/Projects/Test_Survey/LAZ/unknown.laz'),
        ], False)
        credentials = Mock(side_effect=AssertionError('Catalog lookup does not use credentials'))
        provider = USGSRequesterPays(catalog=catalog, credentials=credentials)
        tiles, _ = provider.search([(-105, 32, -104, 33)])
        self.assertEqual([tile.locator for tile in tiles], ['Projects/Test_Survey/LAZ/tile.laz'])
        self.assertEqual(tiles[0].alternate_keys, (KEY,))
        self.assertEqual(tiles[0].bounds, (-105, 32, -104, 33))
        self.assertEqual(self.requests, [])
        credentials.assert_not_called()

    def test_paid_transfer_uses_temporary_credentials_and_persistent_usage(self):
        tile = DownloadTile('tile.laz', KEY, len(BODY))
        destination = self.provider.download(tile, self.directory, lambda *_: None)
        self.assertEqual(destination.read_bytes(), BODY)
        self.assertEqual([request.method for request in self.requests], ['HEAD', 'GET'])
        for request in self.requests:
            self.assertEqual(request.get_header('X-amz-request-payer'), 'requester')
            self.assertEqual(request.get_header('X-amz-security-token'), CREDENTIALS.values['session_token'])
            self.assertEqual(urlsplit(request.full_url).path, '/' + KEY)
        self.assertEqual(self.requests[-1].get_header('If-match'), '"version-1"')
        usage = paid_ledger().summary()
        self.assertEqual(usage['counts'], {'HEAD': 1, 'GET': 1})
        self.assertEqual(usage['received_bytes'], len(BODY))
        self.provider.credentials = Mock(side_effect=AssertionError('Local reuse should not need a credential'))
        self.assertEqual(self.provider.download(tile, self.directory, lambda *_: None), destination)
        self.assertEqual(len(self.requests), 2)
        self.assertNotIn(CREDENTIALS.values['secret_access_key'].encode(), paid_ledger().path.read_bytes())

    def test_nested_catalog_path_preserves_laz_directory(self):
        name = 'USGS_LPC_NM_SouthEast_2018_D19_13S_ER_23500_47500.laz'
        survey = 'NM_SouthEast_2018_D19'
        work_unit = 'NM_SouthEast_B1_2018'
        self.provider.catalog = Mock()
        self.provider.catalog.search.return_value = ([
            DownloadTile(name, f'https://rockyweb.usgs.gov/staged/LPC/Projects/{survey}/{work_unit}/LAZ/{name}',
                         len(BODY)),
        ], False)

        tiles, _ = self.provider.search([(-105, 32, -104, 33)])
        tile, = tiles
        self.assertEqual(tile.locator, f'Projects/{survey}/{work_unit}/LAZ/{name}')
        self.assertEqual(tile.alternate_keys, (f'Projects/{work_unit}/{name}',
                                               f'Projects/{survey}/{work_unit}/{name}'))
        self.provider.download(tile, self.directory, lambda *_: None)
        self.assertEqual([(request.method, urlsplit(request.full_url).path) for request in self.requests], [
            ('HEAD', '/' + tile.locator), ('GET', '/' + tile.locator),
        ])

    def test_alternate_key_is_attempted_only_after_not_found(self):
        alternate = 'Projects/Parent/Test_Survey/tile.laz'
        tile = DownloadTile('tile.laz', KEY, len(BODY), alternate_keys=(alternate,))
        self.head_errors[KEY] = 403
        with self.assertRaisesRegex(ValueError, 'HTTP 403'):
            self.provider.download(tile, self.directory, lambda *_: None)
        self.assertEqual([request.method for request in self.requests], ['HEAD'])

        self.requests.clear()
        self.head_errors[KEY] = 404
        self.provider.download(tile, self.directory, lambda *_: None)
        self.assertEqual([(request.method, urlsplit(request.full_url).path) for request in self.requests], [
            ('HEAD', '/' + KEY), ('HEAD', '/' + alternate), ('GET', '/' + alternate),
        ])
        self.assertEqual(paid_ledger().summary()['counts'], {'HEAD': 3, 'GET': 1})
        self.assertGreater(paid_estimate([asdict(tile)]),
                           paid_estimate([asdict(DownloadTile(tile.name, KEY, len(BODY)))]))

    def test_head_larger_than_user_approval_never_sends_get(self):
        tile = DownloadTile('tile.laz', KEY, len(BODY) - 1)
        with self.assertRaisesRegex(DownloadError, 'above the approved size'):
            self.provider.download(tile, self.directory, lambda *_: None)
        self.assertEqual([request.method for request in self.requests], ['HEAD'])
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_transfer_limit_blocks_get_and_is_not_reset_by_a_second_ledger(self):
        paid_ledger().configure({'monthly_gib': .001})
        self.head_size = 2 * 1024**2
        with self.assertRaises(LimitError):
            self.provider.download(DownloadTile('tile.laz', KEY, self.head_size), self.directory, lambda *_: None)
        self.assertEqual([request.method for request in self.requests], ['HEAD'])
        ledger = paid_ledger()
        usage = ledger.summary()
        self.assertEqual(usage['counts'], {'HEAD': 1})
        ledger.reserve('HEAD', KEY, 0, 'test')
        self.assertEqual(paid_ledger().summary()['recent'][0]['status'], 'pending')

    def test_bucket_key_and_saved_method(self):
        self.assertEqual(requester_pays_key(f's3://usgs-lidar/{KEY}'), KEY)
        with self.assertRaises(DownloadError):
            requester_pays_key(f's3://other-bucket/{KEY}')
        self.assertEqual(download_method(), FREE_PROVIDER)
        save_download_method(PAID_PROVIDER)
        self.assertEqual(download_method(), PAID_PROVIDER)
