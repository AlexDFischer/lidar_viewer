from io import BytesIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from urllib.parse import parse_qs, urlsplit

from yale.downloads import Cancelled, DownloadError, USGSPublic, covering_tiles, search_bounds


HOST = 'https://prd-tnm.s3.amazonaws.com/staged'
FIRST = f'{HOST}/first.laz'
SECOND = f'{HOST}/second.las'


def sample_las():
    data = bytearray(300)
    data[:4] = b'LASF'
    data[24:26] = bytes((1, 2))
    struct.pack_into('<I', data, 96, 227)
    struct.pack_into('<I', data, 107, 1)
    return bytes(data)


class Response(BytesIO):
    status = 200

    def __init__(self, body, size=None):
        super().__init__(body)
        self.headers = {} if size is None else {'Content-Length': str(size)}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.requests = []
        self.responses = []
        self.provider = USGSPublic(self)
        self.tile = self.provider.parse_tile({'downloadURL': FIRST, 'sizeInBytes': 300})

    def open(self, request, timeout):
        self.requests.append(request)
        return self.responses.pop(0)

    def test_pages_count_raw_products_and_skip_duplicate_and_unsupported_links(self):
        self.provider.page_size = 2
        self.responses.extend([
            Response(json.dumps({'total': 4, 'items': [
                {'downloadURL': FIRST, 'sizeInBytes': 300},
                {'downloadURL': 'https://localhost/bad.laz'},
            ]}).encode()),
            Response(json.dumps({'total': 4, 'items': [
                {'downloadURL': FIRST}, {'downloadURL': SECOND},
            ]}).encode()),
        ])
        tiles, truncated = self.provider.search([(-105, 32, -104, 33)])
        self.assertEqual([tile.locator for tile in tiles], [FIRST, SECOND])
        self.assertFalse(truncated)
        first, second = [parse_qs(urlsplit(req.full_url).query) for req in self.requests]
        self.assertEqual(first['bbox'], ['-105.000000000,32.000000000,-104.000000000,33.000000000'])
        self.assertEqual(first['datasets'], ['Lidar Point Cloud (LPC)'])
        self.assertEqual(second['offset'], ['2'])

    def test_malformed_service_response_is_reported(self):
        self.responses.append(Response(b'<html>offline</html>'))
        with self.assertRaisesRegex(DownloadError, 'unreadable search result'):
            self.provider.search([(-105, 32, -104, 33)])

    def test_search_limit_reports_more_products_without_requesting_another_page(self):
        self.provider.result_limit = 1
        self.responses.append(Response(json.dumps({'total': 2, 'items': [
            {'downloadURL': 'http://rockyweb.usgs.gov/staged/original file.laz'},
        ]}).encode()))
        tiles, truncated = self.provider.search([(-105, 32, -104, 33)])
        self.assertTrue(truncated)
        self.assertEqual(tiles[0].name, 'original file.laz')
        self.assertEqual(tiles[0].locator, 'https://rockyweb.usgs.gov/staged/original%20file.laz')
        self.assertEqual(len(self.requests), 1)

    def test_valid_download_is_reused_without_request_and_existing_file_is_preserved(self):
        (self.directory / 'first.laz').write_bytes(b'unrelated file')
        self.responses.append(Response(sample_las(), 300))
        path = self.provider.download(self.tile, self.directory, lambda *_: None)
        self.assertNotEqual(path.name, 'first.laz')
        self.assertEqual(path.read_bytes(), sample_las())
        self.assertEqual((self.directory / 'first.laz').read_bytes(), b'unrelated file')
        self.assertEqual(self.provider.download(self.tile, self.directory, lambda *_: None), path)
        self.assertEqual(len(self.requests), 1)

    def test_truncation_and_cancellation_leave_no_partial_file(self):
        self.responses.append(Response(sample_las()[:250], 300))
        with self.assertRaisesRegex(DownloadError, 'incomplete'):
            self.provider.download(self.tile, self.directory, lambda *_: None)
        self.assertEqual(list(self.directory.iterdir()), [])

        class InterruptedResponse(Response):
            def read(self, size):
                if self.tell():
                    raise Cancelled()
                return super().read(250)

        self.responses.append(InterruptedResponse(sample_las(), 300))
        with self.assertRaises(Cancelled):
            self.provider.download(self.tile, self.directory, lambda *_: None)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_antimeridian_search_uses_two_boxes(self):
        left, right = search_bounds(179.999, 52, 1)
        self.assertEqual(left[2], 180)
        self.assertEqual(right[0], -180)
        self.assertLess(left[0], 179.999)
        self.assertGreater(right[2], -180)

    def test_navigation_lists_all_unopened_tiles_that_cover_current_position(self):
        tile = self.provider.parse_tile({'downloadURL': SECOND, 'boundingBox': {
            'minX': '-105', 'minY': 32, 'maxX': -104, 'maxY': 33,
        }})
        covered = dict(name=tile.name, locator=tile.locator, bounds=tile.bounds)
        overlap = dict(name='overlap.laz', locator=f'{HOST}/overlap.laz',
                       bounds=(-104.75, 32.25, -104.25, 32.75))
        adjacent = dict(name='adjacent.laz', locator=f'{HOST}/adjacent.laz',
                        bounds=(-104.4995, 32.25, -104.25, 32.75))
        unknown = dict(name='first.laz', locator=FIRST, bounds=None)
        nearby = [(-104.501, 32.499, -104.499, 32.501)]
        results = [unknown, covered, adjacent, overlap]
        self.assertEqual(covering_tiles(results, (-104.5, 32.5), nearby, set(), set()),
                         [covered, overlap, unknown])
        self.assertEqual(covering_tiles(results, (-104.5, 32.5), nearby, {tile.name}, {FIRST}),
                         [overlap])
        self.assertEqual(covering_tiles(results, (-105.4, 32.5), nearby, set(), set()), [])

    def test_downloads_with_same_filename_and_size_keep_both_files(self):
        second = self.provider.parse_tile({'downloadURL': f'{HOST}/different-survey/first.laz',
                                           'sizeInBytes': 300})
        data = sample_las()
        other_data = data[:-1] + b'\x01'
        self.responses.extend([Response(data, len(data)), Response(other_data, len(other_data))])
        first_path = self.provider.download(self.tile, self.directory, lambda *_: None)
        second_path = self.provider.download(second, self.directory, lambda *_: None)
        self.assertNotEqual(first_path, second_path)
        self.assertEqual(first_path.read_bytes(), data)
        self.assertEqual(second_path.read_bytes(), other_data)


    def test_worker_reports_credential_error_type(self):
        import io
        import json
        import sys
        from unittest.mock import patch
        from yale.aws_credentials import CredentialError
        from yale import debug as yale_debug
        from yale import downloads

        self.addCleanup(yale_debug.set_debug_stream, yale_debug._stream)

        message = 'Could not resolve credentials for AWS profile lidar-viewer.'

        class FailingProvider:
            def search(self, bounds):
                raise CredentialError(message)

        output = io.StringIO()
        stderr = io.StringIO()
        with patch.dict(downloads.PROVIDERS, {'usgs-requester-pays': FailingProvider}), \
                patch.object(sys, 'argv', ['downloads', 'usgs-requester-pays', 'search', '[-105,32,-104,33]']), \
                patch.object(sys, 'stdout', output), \
                patch.object(sys, 'stderr', stderr):
            code = downloads.main()

        self.assertEqual(code, 1)
        payload = json.loads(output.getvalue().strip())
        self.assertEqual(payload, {'error': message, 'error_type': 'CredentialError'})
        self.assertNotIn('Traceback', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
