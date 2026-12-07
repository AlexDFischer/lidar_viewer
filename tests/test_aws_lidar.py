from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.parse import urlparse, parse_qs
from terrain.aws_lidar import LidarS3, UsageLedger, LimitError, signed_request, LIST_MAX_BYTES

CREDS = {'access_key_id':'AKIAEXAMPLE1234567890', 'secret_access_key':'exampleSecretKey01234567890123456789', 'session_token':''}

class Response(BytesIO):
    def __init__(self, body=b'', headers=None):
        super().__init__(body)
        self.headers = headers or {}

class FakeS3:
    def __init__(self):
        self.requests=[]
        self.body=b'LASF'+b'\0'*400
        self.fail=False
    def open(self, request, timeout):
        self.requests.append(request)
        if self.fail:
            raise TimeoutError('simulated timeout')
        if request.method=='HEAD':
            return Response(headers={'Content-Length':str(len(self.body)), 'ETag':'"test-etag"'})
        if parse_qs(urlparse(request.full_url).query).get('list-type'):
            return Response(b'''<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><CommonPrefixes><Prefix>MT%20Survey/</Prefix></CommonPrefixes><Contents><Key>MT%20Survey/tile.laz</Key><Size>404</Size></Contents><NextContinuationToken>next123</NextContinuationToken></ListBucketResult>''')
        return Response(self.body, {'Content-Length':str(len(self.body))})

class AWSTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.data=self.root/'data';self.data.mkdir()
        self.fake=FakeS3()
        self.s3=LidarS3(self.data,self.root/'state',self.fake)
        self.s3.connect(CREDS)

    def wait(self, result):
        for _ in range(100):
            job=self.s3.status()['jobs'][-1]
            if job['status'] not in ('queued','downloading'):
                return job
            time.sleep(.01)
        self.fail('Worker did not finish')

    def test_signing_requester_pays_and_encoded_paths(self):
        req=signed_request('GET','MT Survey/a+b.laz',{'prefix':'a b','list-type':'2'},CREDS,
                           now=datetime(2026,11,17,tzinfo=timezone.utc))
        self.assertEqual(req.get_header('X-amz-request-payer'),'requester')
        self.assertIn('/MT%20Survey/a%2Bb.laz?',req.full_url)
        self.assertIn('prefix=a%20b',req.full_url)
        self.assertIn('/20261117/us-west-2/s3/aws4_request',req.get_header('Authorization'))
        self.assertNotIn(CREDS['secret_access_key'], req.full_url+req.get_header('Authorization'))
        self.assertEqual(req.get_header('X-amz-date'),'20261117T000000Z')

    def test_list_quote_download_cache_and_secret_redaction(self):
        listing=self.s3.list('MT Survey/')
        self.assertEqual(listing['folders'],['MT Survey/'])
        self.assertEqual(listing['objects'][0]['key'],'MT Survey/tile.laz')
        offer=self.s3.quote('MT Survey/tile.laz')
        self.assertGreater(offer['estimate_usd'],0)
        job=self.wait(self.s3.download(offer['quote_id']))
        self.assertEqual(job['status'],'complete')
        self.assertEqual((self.data/job['filename']).read_bytes(),self.fake.body)
        count=len(self.fake.requests)
        self.assertTrue(self.s3.quote('MT Survey/tile.laz')['cached'])
        self.assertEqual(len(self.fake.requests),count)
        self.assertEqual(self.fake.requests[-1].get_header('If-match'),'"test-etag"')
        status=self.s3.status()
        self.assertEqual(status['usage']['counts'],{'GET':1,'HEAD':1,'LIST':1})
        for secret in (CREDS['secret_access_key'],CREDS['access_key_id']):
            self.assertNotIn(secret,json.dumps(status))
            self.assertNotIn(secret,(self.root/'state/aws-usage.sqlite3').read_bytes().decode('latin1'))

    def test_budget_blocks_network_and_persists_across_restarts(self):
        self.s3.ledger.configure({'monthly_gib':.001})
        self.s3.list()
        with self.assertRaises(LimitError):
            self.s3.list()
        self.assertEqual(len(self.fake.requests),1)
        replacement=LidarS3(self.data,self.root/'state',self.fake)
        replacement.connect(CREDS)
        with self.assertRaises(LimitError): replacement.list()
        self.assertEqual(len(self.fake.requests),1)

    def test_failed_download_keeps_full_reservation_and_no_partial_file(self):
        offer=self.s3.quote('tile.laz')
        self.fake.fail=True
        job=self.wait(self.s3.download(offer['quote_id']))
        self.assertEqual(job['status'],'failed')
        usage=self.s3.ledger.summary()
        self.assertEqual(usage['budgeted_bytes'],len(self.fake.body))
        self.assertEqual(usage['received_bytes'],0)
        self.assertEqual(len(self.fake.requests),2)
        self.assertEqual(list(self.data.iterdir()),[])

    def test_atomic_reservations_prevent_concurrent_budget_bypass(self):
        self.s3.ledger.configure({'monthly_gib':.001})
        outcomes=[]
        def reserve():
            try:self.s3.ledger.reserve('GET','tile.laz',600000,'fake');outcomes.append('ok')
            except LimitError:outcomes.append('blocked')
        threads=[threading.Thread(target=reserve) for _ in range(2)]
        for thread in threads:thread.start()
        for thread in threads:thread.join()
        self.assertCountEqual(outcomes,['ok','blocked'])

    def test_invalid_settings_and_disconnect(self):
        for value in ('nan','inf',-1,0):
            with self.assertRaises(ValueError):self.s3.ledger.configure({'usd_per_gib':value})
        self.s3.disconnect()
        with self.assertRaises(ValueError):self.s3.list()
        self.assertFalse(self.s3.status()['connected'])

if __name__=='__main__':unittest.main()
