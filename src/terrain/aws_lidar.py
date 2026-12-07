"""UI-independent Requester Pays downloads with persistent, conservative usage limits.

Only reads the fixed USGS bucket. Credentials never enter the usage database.
The estimate is an app-local guardrail, not AWS billing or an account-wide cap.
"""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote
from urllib.request import Request, build_opener, HTTPRedirectHandler
import xml.etree.ElementTree as ET

BUCKET = 'usgs-lidar'
REGION = 'us-west-2'
HOST = f'{BUCKET}.s3.{REGION}.amazonaws.com'
NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}
NANO = 1_000_000_000
GIB = 1024**3
LIST_MAX_BYTES = 1024**2

class LimitError(ValueError):
    pass

class S3ResponseError(ValueError):
    def __init__(self, status, key):
        self.status = status
        if status == 404:
            message = f'S3 object not found (HTTP 404): {key}'
        elif status == 403:
            message = 'S3 denied access (HTTP 403). Check the AWS session and bucket read permissions.'
        else:
            message = f'AWS returned HTTP {status}.'
        super().__init__(message)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def number(value, minimum, maximum):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError('Enter a valid number') from None
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'Value must be between {minimum} and {maximum}')
    return value

def signed_request(method, key, query, credentials, extra=None, now=None):
    """AWS Signature Version 4; no redirects, presigned URLs, or auto retries."""
    stamp = (now or datetime.now(timezone.utc)).strftime('%Y%m%dT%H%M%SZ')
    day = stamp[:8]
    path = '/' + quote(key, safe='/~')
    canonical_query = '&'.join(f'{quote(str(k), safe="~")}={quote(str(v), safe="~")}'
                               for k, v in sorted((query or {}).items()))
    payload_hash = hashlib.sha256(b'').hexdigest()
    headers = {'host': HOST, 'x-amz-date': stamp, 'x-amz-content-sha256': payload_hash,
               'x-amz-request-payer': 'requester'}
    if credentials.get('session_token'):
        headers['x-amz-security-token'] = credentials['session_token']
    headers.update(extra or {})
    headers = {k.lower(): ' '.join(v.split()) for k, v in headers.items()}
    signed_headers = ';'.join(sorted(headers))
    canonical_headers = ''.join(f'{k}:{headers[k]}\n' for k in sorted(headers))
    canonical = '\n'.join([method, path, canonical_query, canonical_headers, signed_headers, payload_hash])
    scope = f'{day}/{REGION}/s3/aws4_request'
    to_sign = f'AWS4-HMAC-SHA256\n{stamp}\n{scope}\n{hashlib.sha256(canonical.encode()).hexdigest()}'
    signing_key = ('AWS4' + credentials['secret_access_key']).encode()
    for part in (day, REGION, 's3', 'aws4_request'):
        signing_key = hmac.new(signing_key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(signing_key, to_sign.encode(), hashlib.sha256).hexdigest()
    headers['authorization'] = (f'AWS4-HMAC-SHA256 Credential={credentials["access_key_id"]}/{scope}, '
                                f'SignedHeaders={signed_headers}, Signature={signature}')
    return Request(f'https://{HOST}{path}' + ('?' + canonical_query if canonical_query else ''),
                   headers=headers, method=method)

class UsageLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript('''
              CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, value TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, created TEXT NOT NULL, month TEXT NOT NULL,
                operation TEXT NOT NULL, object_key TEXT NOT NULL, status TEXT NOT NULL,
                budgeted_bytes INTEGER NOT NULL, received_bytes INTEGER NOT NULL DEFAULT 0,
                estimate_nano INTEGER NOT NULL, key_fingerprint TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS downloads (
                object_key TEXT PRIMARY KEY, filename TEXT NOT NULL, size INTEGER NOT NULL, etag TEXT NOT NULL);
            ''')
            db.execute('INSERT OR IGNORE INTO settings VALUES (1, ?)', (json.dumps({
                'monthly_usd': 1.0, 'monthly_gib': 5.0, 'usd_per_gib': .12,
                'list_per_1000': .005, 'get_per_1000': .0004}),))
    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            yield db

    def settings(self):
        with self.db() as db:
            return json.loads(db.execute('SELECT value FROM settings WHERE id=1').fetchone()[0])

    def configure(self, values):
        current = self.settings()
        # A positive floor prevents a mistaken zero rate from disabling the cost guard.
        limits = {'monthly_usd': (.001, 10000), 'monthly_gib': (.001, 100000),
                  'usd_per_gib': (.01, 100), 'list_per_1000': (.0001, 100),
                  'get_per_1000': (.0001, 100)}
        for key, (low, high) in limits.items():
            if key in values:
                current[key] = number(values[key], low, high)
        with self.db() as db:
            db.execute('UPDATE settings SET value=? WHERE id=1', (json.dumps(current),))
        return current

    @staticmethod
    def estimate(operation, size, settings):
        request_rate = settings['list_per_1000'] if operation == 'LIST' else settings['get_per_1000']
        cost = Decimal(str(request_rate))/1000 + Decimal(size)/GIB*Decimal(str(settings['usd_per_gib']))
        return int((cost*NANO).to_integral_value(rounding=ROUND_CEILING))

    def reserve(self, operation, key, size, fingerprint):
        if operation not in ('LIST', 'HEAD', 'GET') or not isinstance(size, int) or size < 0:
            raise ValueError('Invalid operation reservation')
        now = datetime.now(timezone.utc).isoformat()
        month = now[:7]
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            settings = json.loads(db.execute('SELECT value FROM settings WHERE id=1').fetchone()[0])
            used_cost, used_bytes = db.execute('SELECT COALESCE(SUM(estimate_nano),0), COALESCE(SUM(budgeted_bytes),0) FROM events WHERE month=?', (month,)).fetchone()
            cost = self.estimate(operation, size, settings)
            if used_cost+cost > int(Decimal(str(settings['monthly_usd']))*NANO):
                raise LimitError('Monthly estimated-dollar limit reached. No AWS request was sent.')
            if used_bytes+size > int(Decimal(str(settings['monthly_gib']))*GIB):
                raise LimitError('Monthly transfer limit reached. No AWS request was sent.')
            cursor = db.execute('INSERT INTO events (created,month,operation,object_key,status,budgeted_bytes,estimate_nano,key_fingerprint) VALUES (?,?,?,?,?,?,?,?)',
                                (now, month, operation, key, 'pending', size, cost, fingerprint))
            return cursor.lastrowid

    def finish(self, event, status, received=0):
        with self.db() as db:
            db.execute('UPDATE events SET status=?, received_bytes=? WHERE id=?', (status, received, event))

    def summary(self):
        month = datetime.now(timezone.utc).strftime('%Y-%m')
        with self.db() as db:
            cost, budgeted, received, requests = db.execute('SELECT COALESCE(SUM(estimate_nano),0), COALESCE(SUM(budgeted_bytes),0), COALESCE(SUM(received_bytes),0), COUNT(*) FROM events WHERE month=?', (month,)).fetchone()
            counts = dict(db.execute('SELECT operation,COUNT(*) FROM events WHERE month=? GROUP BY operation', (month,)))
            rows = db.execute('SELECT id,created,operation,object_key,status,budgeted_bytes,received_bytes,estimate_nano FROM events ORDER BY id DESC LIMIT 30').fetchall()
        fields = ['id','created','operation','key','status','budgeted_bytes','received_bytes','estimate_nano']
        return dict(month=month, estimate_usd=cost/NANO, budgeted_bytes=budgeted,
                    received_bytes=received, requests=requests, counts=counts,
                    recent=[dict(zip(fields,row)) for row in rows], settings=self.settings())

    def cached(self, key, data_dir):
        with self.db() as db:
            row = db.execute('SELECT filename,size,etag FROM downloads WHERE object_key=?', (key,)).fetchone()
        if row:
            path = Path(data_dir)/row[0]
            if path.is_file() and path.stat().st_size == row[1]:
                return dict(filename=row[0], size=row[1], etag=row[2], cached=True)
        return None

    def save_download(self, key, filename, size, etag):
        with self.db() as db:
            db.execute('INSERT OR REPLACE INTO downloads VALUES (?,?,?,?)', (key, filename, size, etag))

class LidarS3:
    def __init__(self, data_dir, state_dir, opener=None):
        self.data_dir = Path(data_dir)
        self.ledger = UsageLedger(Path(state_dir)/'aws-usage.sqlite3')
        self.opener = opener or build_opener(NoRedirect())
        self.lock = threading.RLock()
        self.credentials = None
        self.quotes = {}
        self.jobs = {}
        self.token = secrets.token_urlsafe(32)

    def connect(self, values):
        access = str(values.get('access_key_id', '')).strip()
        secret = str(values.get('secret_access_key', '')).strip()
        token = str(values.get('session_token', '')).strip()
        if not re.fullmatch(r'[A-Z0-9]{16,128}', access) or not re.fullmatch(r'[A-Za-z0-9/+=]{20,256}', secret):
            raise ValueError('Enter an AWS access key ID and secret access key (not a single API token).')
        if len(token) > 16384 or any(c in token for c in '\r\n'):
            raise ValueError('Invalid session token')
        with self.lock:
            self.credentials = dict(access_key_id=access, secret_access_key=secret, session_token=token)
            self.quotes.clear()
        return self.status()

    def disconnect(self):
        with self.lock:
            self.credentials = None
            self.quotes.clear()
            for job in self.jobs.values():
                if job['status'] in ('queued', 'downloading'):
                    job['_cancel'].set()
        return self.status()

    def status(self):
        with self.lock:
            return dict(connected=bool(self.credentials), bucket=BUCKET, region=REGION,
                        key_suffix=self.credentials['access_key_id'][-4:] if self.credentials else '',
                        token=self.token, usage=self.ledger.summary(),
                        jobs=[{k:v for k,v in j.items() if not k.startswith('_')} for j in self.jobs.values()])

    def _credentials(self):
        with self.lock:
            if not self.credentials:
                raise ValueError('Add AWS credentials first.')
            return dict(self.credentials)

    @staticmethod
    def _fingerprint(credentials):
        return hashlib.sha256(credentials['access_key_id'].encode()).hexdigest()[:12]

    def _open(self, method, key, query, credentials, extra=None):
        try:
            return self.opener.open(signed_request(method, key, query, credentials, extra), timeout=30)
        except HTTPError as exc:
            status = exc.code
            exc.close()
            raise S3ResponseError(status, key) from None
        except (URLError, TimeoutError, OSError):
            raise ValueError('AWS connection failed. No automatic retry was made; the usage reservation was retained.') from None

    def list(self, prefix='', continuation=''):
        if len(prefix) > 2048 or len(continuation) > 16384:
            raise ValueError('Prefix or page token is too long')
        credentials = self._credentials()
        event = self.ledger.reserve('LIST', prefix, LIST_MAX_BYTES, self._fingerprint(credentials))
        received = 0
        try:
            query = {'list-type':'2','delimiter':'/','max-keys':'100','prefix':prefix,'encoding-type':'url'}
            if continuation:
                query['continuation-token'] = continuation
            with closing(self._open('GET', '', query, credentials)) as response:
                raw = response.read(LIST_MAX_BYTES+1)
                received = len(raw)
                if received > LIST_MAX_BYTES:
                    raise ValueError('Listing exceeded the response limit; narrow the prefix.')
            root = ET.fromstring(raw)
            folders = [unquote(e.text or '') for e in root.findall('s:CommonPrefixes/s:Prefix', NS)]
            objects = []
            for item in root.findall('s:Contents', NS):
                key = unquote(item.findtext('s:Key', '', NS))
                if key.lower().endswith(('.las', '.laz')):
                    objects.append(dict(key=key, size=int(item.findtext('s:Size','0',NS)),
                                        cached=bool(self.ledger.cached(key, self.data_dir))))
            self.ledger.finish(event, 'complete', received)
            return dict(prefix=prefix, folders=folders, objects=objects,
                        next_token=root.findtext('s:NextContinuationToken','',NS))
        except Exception:
            self.ledger.finish(event, 'failed', received)
            raise

    @staticmethod
    def validate_key(key):
        if not isinstance(key, str) or len(key) > 2048 or not key.lower().endswith(('.las','.laz')):
            raise ValueError('Choose a LAS or LAZ object key in usgs-lidar.')
        return key

    def quote(self, key):
        key = self.validate_key(key)
        cached = self.ledger.cached(key, self.data_dir)
        if cached:
            return cached
        credentials = self._credentials()
        event = self.ledger.reserve('HEAD', key, 0, self._fingerprint(credentials))
        try:
            with closing(self._open('HEAD', key, {}, credentials)) as response:
                size = int(response.headers['Content-Length'])
                etag = response.headers.get('ETag', '')
            if size < 227 or not etag or '\n' in etag or '\r' in etag:
                raise ValueError('AWS did not return usable object size and ETag metadata.')
            settings = self.ledger.settings()
            result = dict(quote_id=secrets.token_urlsafe(24), key=key, size=size, etag=etag,
                          estimate_usd=self.ledger.estimate('GET',size,settings)/NANO,
                          cached=False, expires=time.time()+600)
            with self.lock:
                self.quotes = {k:v for k,v in self.quotes.items() if v['expires'] > time.time()}
                self.quotes[result['quote_id']] = result
            self.ledger.finish(event, 'complete')
            return result
        except Exception:
            self.ledger.finish(event, 'failed')
            raise

    def download(self, quote_id):
        with self.lock:
            if any(j['status'] in ('queued','downloading') for j in self.jobs.values()):
                raise ValueError('One download is already active. Wait for it or cancel it first.')
            offer = self.quotes.get(quote_id)
            if not offer or offer['expires'] < time.time():
                raise ValueError('Download estimate expired. Get a new estimate.')
            credentials = self._credentials()
            cached = self.ledger.cached(offer['key'], self.data_dir)
            if cached:
                return cached
            event = self.ledger.reserve('GET', offer['key'], offer['size'], self._fingerprint(credentials))
            del self.quotes[quote_id]
            job_id = secrets.token_urlsafe(16)
            job = dict(id=job_id, key=offer['key'], size=offer['size'], received=0,
                       status='queued', message='', _cancel=threading.Event())
            self.jobs[job_id] = job
            # Keep the recent job list bounded; the full request ledger remains on disk.
            for old_id in list(self.jobs)[:-20]:
                if self.jobs[old_id]['status'] not in ('queued','downloading'):
                    del self.jobs[old_id]
            threading.Thread(target=self._download, args=(job,offer,credentials,event), daemon=True).start()
            return dict(job_id=job_id, cached=False)

    def cancel(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise ValueError('Unknown download')
            self.jobs[job_id]['_cancel'].set()
        return dict(ok=True)

    def job_status(self, job_id):
        with self.lock:
            return {key: value for key, value in self.jobs[job_id].items() if key != '_cancel'}

    def _download(self, job, offer, credentials, event):
        leaf = Path(offer['key']).stem[:160] + Path(offer['key']).suffix.lower()
        filename = hashlib.sha256(offer['key'].encode()).hexdigest()[:16]+'_'+leaf
        dest = self.data_dir / filename
        tmp = None
        received = 0
        try:
            if job['_cancel'].is_set():
                raise ValueError('Cancelled before transfer.')
            with self.lock:
                job['status'] = 'downloading'
            with closing(self._open('GET', offer['key'], {}, credentials, {'if-match':offer['etag']})) as response:
                if int(response.headers.get('Content-Length','-1')) != offer['size']:
                    raise ValueError('Object size changed; transfer stopped before reading its body.')
                with tempfile.NamedTemporaryFile(dir=self.data_dir, prefix='.terrain-', suffix='.part',
                                                 delete=False) as f:
                    tmp = Path(f.name)
                    while received < offer['size']:
                        if job['_cancel'].is_set():
                            raise ValueError('Download cancelled. Its full cost reservation is retained.')
                        block = response.read(min(256*1024, offer['size']-received))
                        if not block:
                            raise ValueError('Incomplete download; no automatic retry was made.')
                        f.write(block)
                        received += len(block)
                        with self.lock:
                            job['received'] = received
            if received != offer['size']:
                raise ValueError('Incomplete download')
            with tmp.open('rb') as f:
                if f.read(4) != b'LASF':
                    raise ValueError('Downloaded object is not a LAS/LAZ file')
            os.replace(tmp, dest)
            self.ledger.save_download(offer['key'], filename, received, offer['etag'])
            self.ledger.finish(event, 'complete', received)
            with self.lock:
                job.update(status='complete', filename=filename)
        except Exception as exc:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            self.ledger.finish(event, 'cancelled' if job['_cancel'].is_set() else 'failed', received)
            with self.lock:
                # Error text is generated locally; HTTP errors never expose request headers.
                job.update(status='cancelled' if job['_cancel'].is_set() else 'failed', message=str(exc))
        finally:
            credentials.clear()
