"""Fast USGS 3DEP Lidar Point Cloud discovery via 3DEPElevationIndex and cached VPCs.

Uses the ArcGIS 3DEPElevationIndex MapServer (layer 8) to locate intersecting
workunits, caches each workunit's STAC Virtual Point Cloud (.vpc) tile index
locally, and falls back to Hobu's GitHub-hosted resources.geojson project
footprint index when the USGS MapServer is unreachable.
"""
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from yale.debug import debug_log


MAPSERVER_URL = 'https://index.nationalmap.gov/arcgis/rest/services/3DEPElevationIndex/MapServer/8/query'
HOBU_RESOURCES_URL = 'https://raw.githubusercontent.com/hobu/usgs-lidar/master/boundaries/resources.geojson'
ROCKYWEB_STAGED_PREFIX = 'https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/'
PRD_TNM_STAGED_PREFIX = 'https://prd-tnm.s3.amazonaws.com/StagedProducts/'
ROCKYWEB_PROJECTS = f'{ROCKYWEB_STAGED_PREFIX}Elevation/LPC/Projects'
CACHE_DIR_NAME = 'lidar_viewer'
USER_AGENT = 'YALE (Yet Another Lidar Explorer)'
MAX_VPC_BYTES = 64 * 1024 * 1024
MAX_HOBU_BYTES = 32 * 1024 * 1024
MAX_MAPSERVER_BYTES = 8 * 1024 * 1024
HOBU_TTL_SECONDS = 24 * 3600


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class WorkunitRef:
    project: str
    workunit: str
    lpc_link: str
    horiz_crs: str = ''
    vert_crs: str = ''


@dataclass(frozen=True)
class CatalogTile:
    name: str
    url: str
    size: int | None
    title: str
    bounds: tuple[float, float, float, float] | None


def _log(message):
    print(f'[YALE catalog] {message}', file=sys.stderr, flush=True)


def cache_directory():
    base = Path(os.environ.get('XDG_CACHE_HOME', '')).expanduser()
    if not base.is_absolute():
        base = Path.home() / '.cache'
    return base / CACHE_DIR_NAME / 'catalog'


def _allowed_usgs_url(url):
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ''
        official = host.endswith(('.usgs.gov', '.nationalmap.gov'))
        staged = re.fullmatch(r'prd-tnm\.s3(?:[.-][a-z0-9-]+)?\.amazonaws\.com', host)
        if parsed.scheme == 'https' and (official or staged) and parsed.username is None and parsed.port in (None, 443):
            return parsed
    except ValueError:
        pass
    raise CatalogError(f'Unsupported catalog address: {url}')


def _allowed_catalog_url(url):
    try:
        parsed = urlsplit(url)
        if (parsed.scheme == 'https' and parsed.hostname == 'raw.githubusercontent.com'
                and parsed.path.startswith('/hobu/usgs-lidar/')
                and parsed.username is None and parsed.port in (None, 443)):
            return parsed
    except ValueError:
        pass
    return _allowed_usgs_url(url)


class _CatalogRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _allowed_catalog_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _prd_tnm_mirror(url):
    """Map a rockyweb staged URL to its fast prd-tnm.s3.amazonaws.com mirror, or None."""
    if url.startswith(ROCKYWEB_STAGED_PREFIX):
        return PRD_TNM_STAGED_PREFIX + url.removeprefix(ROCKYWEB_STAGED_PREFIX)
    return None


def _normalize_lpc_link(url):
    if not isinstance(url, str):
        return None
    cleaned = url.strip().rstrip('/')
    if cleaned.startswith('http://'):
        cleaned = 'https://' + cleaned.removeprefix('http://')
    try:
        _allowed_usgs_url(cleaned)
    except CatalogError:
        return None
    return cleaned


def _bbox_intersects(a, b):
    aw, as_, ae, an = a
    bw, bs, be, bn = b
    return aw <= be and ae >= bw and as_ <= bn and an >= bs


def _extract_geojson_bbox(geometry):
    if not isinstance(geometry, dict):
        return None
    coords = geometry.get('coordinates')
    if not coords:
        return None
    west = float('inf')
    south = float('inf')
    east = float('-inf')
    north = float('-inf')
    found = False

    def walk(node):
        nonlocal west, south, east, north, found
        if isinstance(node, (list, tuple)) and len(node) >= 2 and isinstance(node[0], (int, float)) and isinstance(node[1], (int, float)):
            x, y = float(node[0]), float(node[1])
            if x < west:
                west = x
            if x > east:
                east = x
            if y < south:
                south = y
            if y > north:
                north = y
            found = True
        elif isinstance(node, (list, tuple)):
            for child in node:
                walk(child)

    walk(coords)
    if not found:
        return None
    return west, south, east, north


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.yale-cat-', suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
            output.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _byte_count(value):
    try:
        count = int(str(value))
        return count if count >= 0 else None
    except ValueError:
        return None


class ElevationIndexCatalog:
    """Discover USGS LPC tiles via 3DEPElevationIndex MapServer + cached .vpc files."""

    def __init__(self, opener=None, cache_dir=None, hobu_ttl_seconds=HOBU_TTL_SECONDS):
        self.opener = opener if opener is not None else build_opener(_CatalogRedirects())
        self.cache_dir = Path(cache_dir) if cache_dir is not None else cache_directory()
        self.hobu_ttl_seconds = hobu_ttl_seconds

    def _open(self, url, method='GET', timeout=25):
        _allowed_catalog_url(url)
        request = Request(url, method=method, headers={'User-Agent': USER_AGENT, 'Accept-Encoding': 'identity'})
        debug_log('catalog', f'HTTP {method} start url={url} timeout={timeout}s')
        t0 = time.perf_counter()
        try:
            response = self.opener.open(request, timeout=timeout)
            elapsed = time.perf_counter() - t0
            headers = getattr(response, 'headers', None) or {}
            status = getattr(response, 'status', None)
            content_len = headers.get('Content-Length')
            content_type = headers.get('Content-Type')
            debug_log(
                'catalog',
                f'HTTP {method} headers status={status} ttfb={elapsed:.3f}s '
                f'content_length={content_len} content_type={content_type!r} url={url}',
            )
            return response
        except HTTPError as error:
            elapsed = time.perf_counter() - t0
            status = error.code
            debug_log('catalog', f'HTTP {method} error status={status} elapsed={elapsed:.3f}s url={url}')
            error.close()
            raise CatalogError(f'Catalog returned HTTP {status} for {urlsplit(url).hostname}.') from None
        except (URLError, TimeoutError, HTTPException, OSError) as error:
            elapsed = time.perf_counter() - t0
            debug_log('catalog', f'HTTP {method} failed after {elapsed:.3f}s: {type(error).__name__}: {error} url={url}')
            raise CatalogError(f'Could not reach {urlsplit(url).hostname}: {error}') from None

    def _read_limited(self, url, max_bytes, timeout=25):
        t0 = time.perf_counter()
        with self._open(url, timeout=timeout) as response:
            chunks = []
            received = 0
            last_log = t0
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > max_bytes:
                    debug_log('catalog', f'HTTP read aborted: exceeded max_bytes={max_bytes} url={url}')
                    raise CatalogError(f'Catalog response exceeded {max_bytes} bytes.')
                chunks.append(chunk)
                now = time.perf_counter()
                if now - last_log >= 2.0:
                    debug_log('catalog', f'HTTP read progress bytes={received} elapsed={now - t0:.1f}s url={url}')
                    last_log = now
        raw = b''.join(chunks)
        debug_log('catalog', f'HTTP read complete bytes={len(raw)} elapsed={time.perf_counter() - t0:.3f}s url={url}')
        return raw

    def head_size(self, url):
        """Return Content-Length from a free HTTP HEAD request, or None if unavailable."""
        _allowed_usgs_url(url)
        try:
            with self._open(url, method='HEAD', timeout=15) as response:
                size = _byte_count(response.headers.get('Content-Length'))
                debug_log('catalog', f'HEAD size={size} url={url}')
                return size
        except CatalogError as error:
            _log(f'HEAD size check failed for {url}: {error}')
            debug_log('catalog', f'HEAD size failed: {error} url={url}')
            return None

    def find_workunits(self, bounds):
        """Return matching WorkunitRef objects using MapServer/8, falling back to Hobu GeoJSON."""
        debug_log('catalog', f'find_workunits bounds={bounds!r}')
        try:
            workunits = self._find_workunits_mapserver(bounds)
            debug_log('catalog', f'MapServer/8 returned {len(workunits)} workunit(s): {[w.workunit for w in workunits]}')
            return workunits
        except CatalogError as error:
            _log(f'3DEPElevationIndex MapServer unavailable ({error}); falling back to Hobu resources.geojson')
            debug_log('catalog', f'MapServer/8 failed ({error}); falling back to Hobu resources.geojson')
            workunits = self._find_workunits_hobu(bounds)
            debug_log('catalog', f'Hobu fallback returned {len(workunits)} workunit(s): {[w.workunit for w in workunits]}')
            return workunits

    def _find_workunits_mapserver(self, bounds):
        workunits = {}
        for box in bounds:
            params = urlencode({
                'where': '1=1',
                'geometry': ','.join(f'{value:.9f}' for value in box),
                'geometryType': 'esriGeometryEnvelope',
                'inSR': '4326',
                'spatialRel': 'esriSpatialRelIntersects',
                'outFields': 'project,workunit,lpc_link,horiz_crs,vert_crs',
                'returnGeometry': 'false',
                'f': 'json',
            })
            raw = self._read_limited(f'{MAPSERVER_URL}?{params}', MAX_MAPSERVER_BYTES, timeout=15)
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeError):
                raise CatalogError('3DEPElevationIndex returned unreadable JSON.') from None
            if not isinstance(data, dict) or 'error' in data or not isinstance(data.get('features'), list):
                raise CatalogError('3DEPElevationIndex returned an unexpected response.')
            for feature in data['features']:
                attrs = feature.get('attributes') if isinstance(feature, dict) else None
                if not isinstance(attrs, dict):
                    continue
                link = _normalize_lpc_link(attrs.get('lpc_link'))
                workunit = str(attrs.get('workunit') or '').strip()
                project = str(attrs.get('project') or workunit).strip()
                if not link or not workunit:
                    continue
                workunits.setdefault(link, WorkunitRef(
                    project=project,
                    workunit=workunit,
                    lpc_link=link,
                    horiz_crs=str(attrs.get('horiz_crs') or ''),
                    vert_crs=str(attrs.get('vert_crs') or ''),
                ))
        return list(workunits.values())

    def _hobu_cache_path(self):
        return self.cache_dir / 'hobu-resources.geojson'

    def _load_hobu_geojson(self):
        path = self._hobu_cache_path()
        if path.is_file():
            age = time.time() - path.stat().st_mtime
            if age < self.hobu_ttl_seconds:
                debug_log('catalog', f'Hobu cache hit age={age:.0f}s path={path}')
                try:
                    return json.loads(path.read_bytes())
                except (OSError, ValueError, UnicodeError):
                    debug_log('catalog', f'Hobu cache corrupt; refetching path={path}')
                    pass
        try:
            debug_log('catalog', f'Hobu cache miss; downloading {HOBU_RESOURCES_URL}')
            raw = self._read_limited(HOBU_RESOURCES_URL, MAX_HOBU_BYTES, timeout=20)
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get('features'), list):
                _write_atomic(path, raw)
                debug_log('catalog', f'Hobu cached {len(data["features"])} features at {path}')
                return data
            raise CatalogError('Hobu resources.geojson had an unexpected format.')
        except (CatalogError, ValueError, UnicodeError) as error:
            if path.is_file():
                _log(f'Hobu refresh failed ({error}); using stale cache')
                debug_log('catalog', f'Hobu refresh failed ({error}); using stale cache {path}')
                try:
                    return json.loads(path.read_bytes())
                except (OSError, ValueError, UnicodeError):
                    pass
            raise CatalogError(f'Could not load Hobu resources.geojson: {error}') from None

    def _find_workunits_hobu(self, bounds):
        data = self._load_hobu_geojson()
        workunits = {}
        for feature in data.get('features', []):
            if not isinstance(feature, dict):
                continue
            props = feature.get('properties') or {}
            name = str(props.get('name') or '').strip()
            if not name or '/' in name or '\\' in name or '..' in name:
                continue
            geom_bbox = _extract_geojson_bbox(feature.get('geometry'))
            if geom_bbox is None:
                continue
            if any(_bbox_intersects(geom_bbox, box) for box in bounds):
                link = f'{ROCKYWEB_PROJECTS}/{quote(name)}'
                workunits.setdefault(link, WorkunitRef(project=name, workunit=name, lpc_link=link))
        return list(workunits.values())

    def _vpc_cache_path(self, vpc_url):
        digest = hashlib.sha256(vpc_url.encode('utf-8')).hexdigest()[:24]
        return self.cache_dir / 'vpc' / f'{digest}.vpc'

    def _load_vpc(self, ref):
        vpc_url = f'{ref.lpc_link}/{quote(ref.workunit)}.vpc'
        path = self._vpc_cache_path(vpc_url)
        if path.is_file():
            debug_log('catalog', f'VPC cache hit workunit={ref.workunit} path={path}')
            t0 = time.perf_counter()
            try:
                data = json.loads(path.read_bytes())
                debug_log('catalog', f'VPC parsed from cache features={len(data.get("features", []))} elapsed={time.perf_counter() - t0:.3f}s')
                return data
            except (OSError, ValueError, UnicodeError):
                debug_log('catalog', f'VPC cache corrupt; refetching workunit={ref.workunit}')
                pass
        candidates = []
        mirror = _prd_tnm_mirror(vpc_url)
        if mirror is not None:
            candidates.append(mirror)
        candidates.append(vpc_url)
        last_error = None
        for candidate in candidates:
            debug_log('catalog', f'VPC cache miss workunit={ref.workunit}; downloading {candidate}')
            try:
                raw = self._read_limited(candidate, MAX_VPC_BYTES, timeout=45)
                t0 = time.perf_counter()
                data = json.loads(raw)
            except (CatalogError, ValueError, UnicodeError) as error:
                last_error = error if isinstance(error, CatalogError) else CatalogError(
                    f'Workunit VPC {ref.workunit}.vpc was unreadable.'
                )
                debug_log('catalog', f'VPC download failed from {candidate}: {last_error}')
                continue
            if not isinstance(data, dict) or not isinstance(data.get('features'), list):
                last_error = CatalogError(f'Workunit VPC {ref.workunit}.vpc had an unexpected format.')
                debug_log('catalog', f'VPC format unexpected from {candidate}')
                continue
            _write_atomic(path, raw)
            debug_log('catalog', f'VPC cached features={len(data["features"])} parse={time.perf_counter() - t0:.3f}s path={path}')
            return data
        raise last_error or CatalogError(f'Could not load workunit VPC {ref.workunit}.vpc.')

    def _parse_vpc_feature(self, feature, ref):
        if not isinstance(feature, dict):
            return None
        raw_bbox = feature.get('bbox')
        tile_bounds = None
        if isinstance(raw_bbox, list) and len(raw_bbox) >= 4:
            try:
                if len(raw_bbox) >= 6:
                    west, south, east, north = (float(raw_bbox[0]), float(raw_bbox[1]),
                                                float(raw_bbox[3]), float(raw_bbox[4]))
                else:
                    west, south, east, north = (float(raw_bbox[0]), float(raw_bbox[1]),
                                                float(raw_bbox[2]), float(raw_bbox[3]))
                if -180 <= west <= 180 and -180 <= east <= 180 and -90 <= south < north <= 90 and west != east:
                    tile_bounds = (west, south, east, north)
            except (TypeError, ValueError):
                pass
        assets = feature.get('assets')
        if not isinstance(assets, dict):
            return None
        asset = assets.get('data') or next(iter(assets.values()), None)
        if not isinstance(asset, dict) or not isinstance(asset.get('href'), str):
            return None
        href = asset['href'].strip()
        if href.startswith('http://'):
            href = 'https://' + href.removeprefix('http://')
        url = urljoin(ref.lpc_link + '/', href).replace(' ', '%20')
        try:
            parsed = _allowed_usgs_url(url)
        except CatalogError:
            return None
        filename = unquote(parsed.path.rsplit('/', 1)[-1])
        if ('/' in filename or '\\' in filename or any(ord(char) < 32 for char in filename)
                or len(filename.encode('utf-8')) > 220 or Path(filename).suffix.lower() not in {'.las', '.laz'}):
            return None
        title = ref.workunit or ref.project
        return CatalogTile(filename, url, None, title, tile_bounds)

    def search(self, bounds, max_results=300):
        """Return (tiles, truncated) matching WGS 84 bounds using MapServer/8 + cached VPCs."""
        t0 = time.perf_counter()
        workunits = self.find_workunits(bounds)
        if not workunits:
            debug_log('catalog', f'search finished: 0 workunits in {time.perf_counter() - t0:.3f}s')
            return [], False
        tiles = {}
        truncated = False
        loaded_any = False
        last_error = None
        for ref in workunits:
            try:
                vpc = self._load_vpc(ref)
                loaded_any = True
            except CatalogError as error:
                _log(f'Could not load VPC for {ref.workunit}: {error}')
                debug_log('catalog', f'VPC load failed workunit={ref.workunit}: {error}')
                last_error = error
                continue
            before = len(tiles)
            for feature in vpc.get('features', []):
                tile = self._parse_vpc_feature(feature, ref)
                if tile is None:
                    continue
                if tile.bounds is not None and not any(_bbox_intersects(tile.bounds, box) for box in bounds):
                    continue
                if tile.url in tiles:
                    continue
                if len(tiles) >= max_results:
                    truncated = True
                    debug_log('catalog', f'search truncated at {max_results} tiles in {time.perf_counter() - t0:.3f}s')
                    return list(tiles.values()), truncated
                tiles[tile.url] = tile
            debug_log('catalog', f'VPC matched {len(tiles) - before} tile(s) from workunit={ref.workunit}')
        if not loaded_any and last_error is not None:
            raise last_error
        debug_log('catalog', f'search finished: {len(tiles)} tile(s) truncated={truncated} elapsed={time.perf_counter() - t0:.3f}s')
        return list(tiles.values()), truncated
