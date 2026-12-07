"""Point-cloud download providers and the worker used by Terrain's download dialog."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import tempfile
from time import monotonic, sleep
import traceback
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from terrain.aws_lidar import BUCKET, NANO, LidarS3, S3ResponseError, UsageLedger

from terrain.aws_credentials import config_directory, resolve_credentials, save_preference
from terrain.las_header import header


def log_verbose(message):
    print(f'[Terrain download] {message}', file=sys.stderr, flush=True)


def _format_http_error(url, error):
    body = ''
    try:
        raw = error.read(1024)
        if raw:
            body = raw.decode('utf-8', errors='replace').strip()
    except Exception:
        pass
    headers = {}
    if getattr(error, 'headers', None) is not None:
        headers = {
            k: v for k, v in error.headers.items()
            if k.lower() not in ('authorization', 'set-cookie', 'cookie', 'x-amz-security-token')
        }
    parts = [
        f'HTTP {error.code} {getattr(error, "reason", "")}'.strip(),
        f'url={url}',
    ]
    if headers:
        parts.append(f'headers={headers}')
    if body:
        parts.append(f'body={body!r}')
    return '\n  '.join(parts)


class DownloadError(ValueError):
    pass


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class DownloadTile:
    name: str
    locator: str
    size: int | None = None
    title: str = ''
    bounds: tuple[float, float, float, float] | None = None
    alternate_keys: tuple[str, ...] = ()


FREE_PROVIDER = 'usgs-public'
PAID_PROVIDER = 'usgs-requester-pays'


def download_method():
    try:
        with (config_directory() / 'download-options.json').open(encoding='utf-8') as file:
            method = json.load(file)['method']
        if method in PROVIDERS:
            return method
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return FREE_PROVIDER


def save_download_method(method):
    save_preference(config_directory() / 'download-options.json', {'method': method})


def paid_ledger():
    return UsageLedger(config_directory() / 'aws-usage.sqlite3')


def paid_estimate(tiles):
    settings = paid_ledger().settings()
    head = UsageLedger.estimate('HEAD', 0, settings)
    return sum(head * (1 + len(tile.get('alternate_keys', ())))
               + UsageLedger.estimate('GET', tile['size'], settings) for tile in tiles) / NANO


def search_bounds(lon, lat, distance_km):
    """Return WGS 84 boxes for a small square about a point, splitting at ±180°."""
    dy = math.degrees(distance_km / 6371.0088)
    south, north = max(-90., lat - dy), min(90., lat + dy)
    dx = min(180., dy / max(math.cos(math.radians(max(abs(south), abs(north)))), 1e-12))
    if dx == 180:
        return [(-180., south, 180., north)]
    west, east = lon - dx, lon + dx
    if west < -180:
        return [(west + 360, south, 180., north), (-180., south, east, north)]
    if east > 180:
        return [(west, south, 180., north), (-180., south, east - 360, north)]
    return [(west, south, east, north)]


def contains_wgs84(bounds, lon, lat):
    west, south, east, north = bounds
    inside_lon = west <= lon <= east if west <= east else lon >= west or lon <= east
    return inside_lon and south <= lat <= north


def covering_tiles(tiles, position, query, open_names, ignored):
    """List unopened matches for the current position, with confirmed bounds first."""
    candidates = [tile for tile in tiles if tile['name'] not in open_names and tile['locator'] not in ignored]
    matches = [tile for tile in candidates
               if tile['bounds'] is not None and contains_wgs84(tile['bounds'], *position)]
    if any(contains_wgs84(box, *position) for box in query):
        matches.extend(tile for tile in candidates if tile['bounds'] is None)
    return matches


def public_url(url):
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ''
        official = host.endswith(('.usgs.gov', '.nationalmap.gov'))
        staged = re.fullmatch(r'prd-tnm\.s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com', host)
        path_style = (re.fullmatch(r's3(?:[.-][a-z0-9-]+)?\.amazonaws\.com', host)
                      and parsed.path.startswith('/prd-tnm/'))
        if (parsed.scheme == 'https' and (official or staged or path_style)
                and parsed.username is None and parsed.port in (None, 443)):
            return parsed
    except ValueError:
        pass
    raise DownloadError('USGS returned an unsupported download address.')


class PublicRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class USGSPublic:
    """Lidar Point Cloud products from The National Map and their public HTTPS links."""
    label = 'USGS National Map (free)'
    products = 'https://tnmaccess.nationalmap.gov/api/v1/products'
    page_size = 100
    result_limit = 300

    def __init__(self, opener=None):
        self.opener = opener if opener is not None else build_opener(PublicRedirects())
        self.claimed_paths = {}

    def open(self, url):
        public_url(url)
        request = Request(url, headers={'User-Agent': 'Terrain LiDAR viewer', 'Accept-Encoding': 'identity'})
        try:
            return self.opener.open(request, timeout=25)
        except HTTPError as error:
            log_verbose(_format_http_error(url, error))
            error.close()
            raise DownloadError(f'USGS returned HTTP {error.code}. Try again later.') from None
        except (URLError, TimeoutError, HTTPException) as error:
            reason = getattr(error, 'reason', None)
            details = f'{type(error).__name__}: {error!r}'
            if reason is not None:
                details += f' | reason={type(reason).__name__}: {reason!r}'
            log_verbose(f'Request failed for url={url}\n  {details}\n{traceback.format_exc().rstrip()}')
            raise DownloadError('Could not reach the USGS public service. Try again later.') from None

    def search(self, bounds):
        files = {}
        scanned = 0
        for index, (west, south, east, north) in enumerate(bounds):
            offset = 0
            while scanned < self.result_limit:
                limit = min(self.page_size, self.result_limit - scanned)
                params = urlencode({
                    'bbox': ','.join(f'{value:.9f}' for value in (west, south, east, north)),
                    'datasets': 'Lidar Point Cloud (LPC)', 'prodFormats': 'LAS,LAZ',
                    'max': limit, 'offset': offset, 'outputFormat': 'JSON',
                })
                with self.open(f'{self.products}?{params}') as response:
                    raw = response.read(8 * 1024**2 + 1)
                try:
                    page = json.loads(raw) if len(raw) <= 8 * 1024**2 else None
                except (ValueError, UnicodeError):
                    page = None
                if not isinstance(page, dict) or not isinstance(page.get('items'), list):
                    snippet = raw[:500].decode('utf-8', errors='replace')
                    log_verbose(f'Unreadable USGS search response for url={self.products}?{params}\n'
                                f'  bytes={len(raw)} snippet={snippet!r}')
                    raise DownloadError('USGS returned an unreadable search result. Try again later.')
                items = page['items']
                if not items:
                    break
                for item in items[:limit]:
                    tile = self.parse_tile(item)
                    if tile is not None:
                        files.setdefault(tile.locator, tile)
                offset += len(items)
                scanned += min(len(items), limit)
                total = byte_count(page.get('total'))
                if scanned >= self.result_limit:
                    more = index + 1 < len(bounds) or total is None or offset < total or len(items) > limit
                    return list(files.values()), more
                if total is not None and offset >= total:
                    break
                if total is None and len(items) < limit:
                    break
        return list(files.values()), False

    @staticmethod
    def parse_tile(item):
        if not isinstance(item, dict) or not isinstance(item.get('downloadURL'), str):
            return None
        try:
            url = item['downloadURL'].replace(' ', '%20')
            if url.startswith('http://'):
                url = 'https://' + url.removeprefix('http://')
            filename = unquote(public_url(url).path.rsplit('/', 1)[-1])
        except DownloadError:
            return None
        if ('/' in filename or '\\' in filename or any(ord(char) < 32 for char in filename)
                or len(filename.encode('utf-8')) > 220 or Path(filename).suffix.lower() not in {'.las', '.laz'}):
            return None
        box = item.get('boundingBox')
        bounds = None
        if isinstance(box, dict):
            try:
                west, south, east, north = (float(box[key]) for key in ('minX', 'minY', 'maxX', 'maxY'))
                if -180 <= west <= 180 and -180 <= east <= 180 and -90 <= south < north <= 90 and west != east:
                    bounds = west, south, east, north
            except (KeyError, TypeError, ValueError):
                pass
        return DownloadTile(filename, url, byte_count(item.get('sizeInBytes')) or None,
                            str(item.get('title') or ''), bounds)

    def download(self, tile, directory, progress):
        canonical = self.parse_tile({'downloadURL': tile.locator})
        if canonical is None or (tile.name, tile.locator) != (canonical.name, canonical.locator):
            raise DownloadError('Invalid USGS tile metadata.')
        destination = directory / tile.name
        if os.path.lexists(destination):
            if self.claimed_paths.get(destination, tile.locator) == tile.locator and valid_file(destination, tile.size):
                self.claimed_paths[destination] = tile.locator
                return destination
            suffix = hashlib.sha256(tile.locator.encode()).hexdigest()[:12]
            destination = destination.with_name(f'{destination.stem}-{suffix}{destination.suffix}')
            if os.path.lexists(destination):
                if valid_file(destination, tile.size):
                    self.claimed_paths[destination] = tile.locator
                    return destination
                raise DownloadError(f'An existing file conflicts with {destination.name}.')

        temporary = None
        try:
            with self.open(tile.locator) as response:
                if response.status != 200:
                    log_verbose(f'Unexpected HTTP {response.status} for url={tile.locator} dest={destination}')
                    raise DownloadError(f'USGS returned HTTP {response.status}.')
                length = byte_count(response.headers.get('Content-Length'))
                if length is not None and tile.size is not None and length != tile.size:
                    log_verbose(f'Size mismatch for url={tile.locator}: Content-Length={length} catalog={tile.size}')
                    raise DownloadError('The file size differs from the USGS catalog. Search again to refresh it.')
                total = length if length is not None else tile.size
                received, last_update = 0, monotonic()
                progress(0, total)
                with tempfile.NamedTemporaryFile(dir=directory, prefix='.terrain-', suffix='.part',
                                                 delete=False) as output:
                    temporary = Path(output.name)
                    while chunk := response.read(256 * 1024):
                        received += len(chunk)
                        if total is not None and received > total:
                            log_verbose(f'Oversized transfer for url={tile.locator}: received={received} declared={total}')
                            raise DownloadError('USGS sent more data than the declared file size.')
                        output.write(chunk)
                        if monotonic() - last_update >= .2:
                            progress(received, total)
                            last_update = monotonic()
            if not valid_file(temporary, total):
                actual_size = temporary.stat().st_size if temporary.exists() else None
                log_verbose(f'Invalid LAS/LAZ file for url={tile.locator}: actual_size={actual_size} expected={total}')
                raise DownloadError('The received file is incomplete or has an invalid LAS/LAZ header.')
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if not valid_file(destination, total):
                    raise DownloadError(f'An existing file conflicts with {destination.name}.') from None
            progress(received, total)
            self.claimed_paths[destination] = tile.locator
            return destination
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def byte_count(value):
    try:
        count = int(str(value))
        return count if count >= 0 else None
    except ValueError:
        return None


def valid_file(path, size):
    try:
        if path.is_symlink() or not path.is_file():
            return False
        info = header(path)
        with path.open('rb') as source:
            source.seek(96)
            data_start = int.from_bytes(source.read(4), 'little')
        return (info['count'] > 0 and 227 <= data_start < info['bytes']
                and (size is None or info['bytes'] == size))
    except (OSError, ValueError):
        return False


def requester_pays_key(value):
    if value.startswith('s3://'):
        parsed = urlsplit(value)
        if parsed.netloc != BUCKET or parsed.query or parsed.fragment:
            raise DownloadError('Use an object key or an s3://usgs-lidar/ URL.')
        value = unquote(parsed.path.lstrip('/'))
    if (not value.startswith('Projects/') or not value.lower().endswith('.laz') or
            len(value.encode()) > 1024 or len(value.split('/')) < 3 or
            any(part in ('', '.', '..') for part in value.split('/')) or
            any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise DownloadError('Enter a LAZ object key in Projects/ or its s3://usgs-lidar/ URL.')
    return value


class USGSRequesterPays:
    label = 'USGS S3 (Requester Pays)'

    def __init__(self, catalog=None, client_factory=LidarS3, credentials=resolve_credentials):
        self.catalog = catalog if catalog is not None else USGSPublic()
        self.client_factory = client_factory
        self.credentials = credentials
        self.client = None

    def search(self, bounds):
        products, truncated = self.catalog.search(bounds)
        tiles = {}
        for product in products:
            if product.size is None:
                continue
            path = unquote(urlsplit(product.locator).path)
            # Preserve the catalog's full project path, including LAZ/laz.
            # Some older objects also use shorter keys in Requester Pays.
            parts = path.split('/')
            try:
                index = next(i for i, part in enumerate(parts) if part.lower() == 'projects')
                relative = parts[index + 1:]
                key = requester_pays_key('/'.join(['Projects', *relative]))
                without_laz = relative
                if len(relative) >= 3 and relative[-2].lower() == 'laz':
                    without_laz = relative[:-2] + relative[-1:]
                candidates = (without_laz[-2:], without_laz)
                alternates = tuple(dict.fromkeys(
                    '/'.join(['Projects', *segments]) for segments in candidates
                    if segments != relative
                ))
            except (StopIteration, DownloadError):
                continue
            tiles.setdefault(key, DownloadTile(product.name, key, product.size, product.title,
                                               product.bounds, alternate_keys=alternates))
        return list(tiles.values()), truncated

    def download(self, tile, directory, progress):
        keys = [requester_pays_key(tile.locator)]
        for candidate in tile.alternate_keys[:2]:
            alternate = requester_pays_key(candidate)
            if alternate not in keys and alternate.rsplit('/', 1)[-1] == keys[0].rsplit('/', 1)[-1]:
                keys.append(alternate)
        if type(tile.size) is not int or tile.size <= 0:
            raise DownloadError('An approved size limit is required for an AWS download.')
        if self.client is None:
            self.client = self.client_factory(directory, config_directory())
        client = self.client
        for key in keys:
            cached = client.ledger.cached(key, directory)
            if cached:
                return directory / cached['filename']
        client.connect(self.credentials().values)
        for key in keys:
            try:
                offer = client.quote(key)
                break
            except S3ResponseError as error:
                if error.status != 404:
                    raise
        else:
            raise DownloadError(f'S3 could not find the tile (HTTP 404). Checked {", ".join(keys)}. '
                                'Try the free method or enter the exact S3 key.')
        if offer['cached']:
            return directory / offer['filename']
        if offer['size'] > tile.size:
            raise DownloadError(f'S3 reports {offer["size"] / 1024**2:,.2f} MiB, above the approved size. '
                                'Use the exact S3 object key with a higher limit.')
        transfer = client.download(offer['quote_id'])
        if transfer['cached']:
            return directory / transfer['filename']
        job_id = transfer['job_id']
        try:
            while True:
                job = client.job_status(job_id)
                progress(job['received'], job['size'])
                if job['status'] == 'complete':
                    return directory / job['filename']
                if job['status'] in ('failed', 'cancelled'):
                    raise DownloadError(job['message'])
                sleep(.2)
        except Cancelled:
            client.cancel(job_id)
            while client.job_status(job_id)['status'] in ('queued', 'downloading'):
                sleep(.1)
            raise


# Providers expose a label, search(bounds) -> (tiles, truncated), and
# download(tile, directory, progress) -> Path. Credentials and transport are provider-specific.
PROVIDERS = {FREE_PROVIDER: USGSPublic, PAID_PROVIDER: USGSRequesterPays}


def send(**message):
    print(json.dumps(message), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('provider', choices=PROVIDERS)
    parser.add_argument('operation', choices=('search', 'download'))
    parser.add_argument('values', nargs='+')
    args = parser.parse_args()

    def stop(signum, frame):
        raise Cancelled()

    signal.signal(signal.SIGTERM, stop)
    paths, errors, completed = [], [], {}
    try:
        provider = PROVIDERS[args.provider]()
        if args.operation == 'search':
            tiles, truncated = provider.search(json.loads(args.values[0]))
            send(tiles=[asdict(tile) for tile in tiles], truncated=truncated)
        else:
            directory = Path(args.values[0]).expanduser().resolve()
            directory.mkdir(parents=True, exist_ok=True)
            for value in args.values[1:]:
                tile = DownloadTile(**json.loads(value))
                def progress(received, total):
                    send(stage=f'Downloading {tile.name} (bytes)', count=received, total=total or 0)

                try:
                    path = str(provider.download(tile, directory, progress))
                    paths.append(path)
                    completed[path] = tile.locator
                except (ValueError, OSError, HTTPException, sqlite3.Error) as error:
                    log_verbose(f'Download failed ({args.provider}, tile={tile.name}, locator={tile.locator}): '
                                f'{type(error).__name__}: {error}\n{traceback.format_exc().rstrip()}')
                    errors.append(f'{tile.name}: {error}')
            send(paths=paths, errors=errors, completed=completed)
        return 0
    except Cancelled:
        send(cancelled=True, paths=paths, errors=errors, completed=completed)
        return 0
    except (ValueError, OSError, HTTPException, sqlite3.Error) as error:
        log_verbose(f'Worker failed ({args.provider} {args.operation}): '
                    f'{type(error).__name__}: {error}\n{traceback.format_exc().rstrip()}')
        send(error=str(error))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
