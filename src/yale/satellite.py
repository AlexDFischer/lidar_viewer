"""Plan and fetch transient Google satellite textures for existing LiDAR meshes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import http.client
from io import BytesIO
import json
import math
import os
from pathlib import Path
import ssl
import sys
from threading import Event, Lock
from time import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import numpy as np

from yale.aws_credentials import config_directory, save_preference
from yale.coordinates import TileCoordinates

GOOGLE_TILE_KEY = 'GOOGLE_MAPS_TILE_API_KEY'
SATELLITE_OPTIONS_FILE = 'satellite-options.json'
GOOGLE_XYZ = 'https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}'
SATELLITE_PROVIDERS = {
    'xyz': 'Google Maps XYZ (free, no key)',
    'tile_api': 'Google Map Tiles API (paid, API key)',
}
TILE_SIZE = 256
MAX_ATLAS_TILES = 16
MAX_ZOOM = 21
DEFAULT_FETCH_WORKERS = 8
MAX_RESPONSE_BYTES = 2 * 1024**2
EARTH_CIRCUMFERENCE_M = 40_075_016.68557849
HORIZONTAL_UNIT_METERS = {
    'meter': 1.0,
    'metre': 1.0,
    'foot': 0.3048,
    'US survey foot': 1200.0 / 3937.0,
}


class TileNotFoundError(ValueError):
    """Raised when a satellite tile is unavailable at the requested zoom."""


def satellite_options_file(config_dir=None):
    path = Path(SATELLITE_OPTIONS_FILE).expanduser()
    if config_dir is not None:
        return config_dir / (path.name if path.is_absolute() else path)
    return path if path.is_absolute() else config_directory() / path


def satellite_options(config_dir=None, *, method_override=None):
    saved_method = None
    saved_key = ''
    try:
        with satellite_options_file(config_dir).open(encoding='utf-8') as file:
            data = json.load(file)
        if isinstance(data, dict):
            if data.get('method') in SATELLITE_PROVIDERS:
                saved_method = data['method']
            if isinstance(data.get('api_key'), str):
                saved_key = data['api_key'].strip()
    except (OSError, ValueError, TypeError):
        pass
    env_key = os.environ.get(GOOGLE_TILE_KEY, '').strip()
    if method_override is not None:
        if method_override not in SATELLITE_PROVIDERS:
            raise ValueError(f'Unknown satellite provider {method_override!r}.')
        method = method_override
    else:
        method = saved_method if saved_method is not None else ('tile_api' if env_key else 'xyz')
    return {
        'method': method,
        'api_key': env_key or saved_key,
        'saved_key': saved_key,
        'env_key': bool(env_key),
    }


def save_satellite_options(method, api_key='', config_dir=None):
    if method not in SATELLITE_PROVIDERS:
        raise ValueError(f'Unknown satellite provider {method!r}.')
    if not isinstance(api_key, str) or any(ord(char) < 32 or ord(char) == 127 for char in api_key):
        raise ValueError('Enter a valid Google Maps API key.')
    key = api_key.strip()
    save_preference(satellite_options_file(config_dir), {'method': method, 'api_key': key})


def parse_cache_headers(headers, default_expires, now=None):
    """Parse HTTP Cache-Control, Age, Expires, and Pragma headers into (expires, cacheable)."""
    if now is None:
        now = time()
    if isinstance(headers, str):
        normalized = {'cache-control': headers}
    else:
        normalized = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    cache_control = normalized.get('cache-control', '')
    directives = {}
    for raw in cache_control.split(','):
        part = raw.strip()
        if not part:
            continue
        name, sep, value = part.partition('=')
        name = name.strip().lower()
        value = value.strip().strip('"') if sep else ''
        directives[name] = value

    cacheable = True
    expires = float(default_expires)
    if 'no-store' in directives or 'no-cache' in directives:
        cacheable = False

    age = 0
    raw_age = normalized.get('age', '').strip()
    if raw_age.isdecimal():
        age = int(raw_age)

    if 'max-age' in directives:
        raw_max_age = directives['max-age']
        if raw_max_age.isdecimal():
            fresh = max(0, int(raw_max_age) - age)
            expires = min(expires, now + fresh)
            if fresh <= 0:
                cacheable = False
        else:
            cacheable = False
            expires = min(expires, now)
    elif 'expires' in normalized and normalized['expires'].strip():
        try:
            parsed = parsedate_to_datetime(normalized['expires'].strip())
            if parsed is None:
                raise ValueError('invalid expires')
            expires = min(expires, parsed.timestamp())
        except (TypeError, ValueError, OverflowError):
            expires = min(expires, now)
            cacheable = False
    elif not cache_control and 'no-cache' in normalized.get('pragma', '').lower():
        cacheable = False

    if expires <= now:
        cacheable = False
    return expires, cacheable


def zoom_for_distance(distance_m, viewport_width_px, lat_deg, max_zoom=MAX_ZOOM):
    """Choose the Web Mercator zoom matching screen-space ground resolution at 90 deg FOV."""
    if distance_m is None or not math.isfinite(distance_m):
        return max_zoom
    ground_pixel_m = 2.0 * max(distance_m, 0.5) / max(viewport_width_px, 1)
    cos_lat = max(math.cos(math.radians(lat_deg)), 1e-4)
    ideal = math.ceil(math.log2(EARTH_CIRCUMFERENCE_M * cos_lat / (TILE_SIZE * ground_pixel_m)))
    return max(0, min(max_zoom, ideal))


class SatelliteCache:
    """Thread-safe in-memory cache of 256x256 satellite tiles evicted by expiry or tile-edge distance."""

    def __init__(self, max_tile_distances):
        self.max_tile_distances = max_tile_distances
        self.entries = {}
        self.lock = Lock()

    def within_distance(self, center_xy, edge_m, meters_per_unit, camera_xy):
        if camera_xy is None:
            return True
        delta = (np.asarray(camera_xy[:2], dtype=float) - center_xy) * meters_per_unit
        limit_m = self.max_tile_distances * edge_m
        return float(delta @ delta) <= limit_m * limit_m

    def prune(self, camera_xy=None, now=None):
        with self.lock:
            self._prune_locked(camera_xy, now)

    def _prune_locked(self, camera_xy=None, now=None):
        if not self.entries:
            return
        if now is None:
            now = time()
        for key, (center_xy, edge_m, meters_per_unit, _, expires, _) in tuple(self.entries.items()):
            if expires <= now or not self.within_distance(center_xy, edge_m, meters_per_unit, camera_xy):
                del self.entries[key]

    def get(self, key, camera_xy=None, now=None):
        with self.lock:
            self._prune_locked(camera_xy, now)
            entry = self.entries.get(key)
            if entry is None:
                return None
            return entry[3], entry[4], entry[5]

    def put(self, key, center_xy, edge_m, horizontal_unit, pixels, expires, attribution='',
            camera_xy=None, now=None):
        meters_per_unit = HORIZONTAL_UNIT_METERS.get(horizontal_unit, 1.0)
        with self.lock:
            self.entries[key] = (
                np.array(center_xy[:2], dtype=float), float(edge_m), meters_per_unit,
                pixels, float(expires), attribution,
            )
            self._prune_locked(camera_xy, now)

    def has_all(self, plan, camera_xy=None, now=None):
        with self.lock:
            self._prune_locked(camera_xy, now)
            return all((plan.zoom, plan.x + col, plan.y + row) in self.entries
                       for row in range(plan.rows) for col in range(plan.columns))

    def clear(self):
        with self.lock:
            self.entries.clear()

    def assemble_cached(self, plan, camera_xy=None, now=None):
        with self.lock:
            self._prune_locked(camera_xy, now)
            pixels = np.empty((plan.rows * TILE_SIZE, plan.columns * TILE_SIZE, 4), dtype=np.uint8)
            expires = float('inf')
            attribution = 'Satellite imagery'
            for row in range(plan.rows):
                for column in range(plan.columns):
                    entry = self.entries.get((plan.zoom, plan.x + column, plan.y + row))
                    if entry is None:
                        return None
                    y, x = row * TILE_SIZE, column * TILE_SIZE
                    pixels[y:y + TILE_SIZE, x:x + TILE_SIZE] = entry[3]
                    expires = min(expires, entry[4])
                    if entry[5]:
                        attribution = entry[5]
            return SatelliteTexture(pixels, plan.uv, attribution, expires, zoom=plan.zoom)


@dataclass(frozen=True)
class AtlasPlan:
    zoom: int
    x: int
    y: int
    columns: int
    rows: int
    bounds: dict
    uv: tuple


@dataclass(eq=False)
class SatelliteTexture:
    pixels: np.ndarray
    uv: tuple
    attribution: str
    expires: float
    zoom: int = 0
    max_zoom: int | None = None
    plan: AtlasPlan | None = None


def _fit_world(lower, upper, lonlat):
    samples = [(x, y) for x in np.linspace(lower[0], upper[0], 5)
               for y in np.linspace(lower[1], upper[1], 5)]
    geographic = [lonlat(np.asarray(point)) for point in samples]
    if any(point is None for point in geographic):
        raise ValueError('Satellite imagery needs a usable tile CRS.')
    lon, lat = np.asarray(geographic).T
    if (not np.all(np.isfinite([lon, lat])) or np.ptp(lon) >= 180
            or np.any(np.abs(lat) >= 85.05112878) or np.any(np.abs(lon) >= 180)):
        raise ValueError('Satellite imagery is outside the supported Web Mercator extent.')
    world = np.column_stack((0.5 + lon / 360,
                             0.5 - np.arcsinh(np.tan(np.deg2rad(lat))) / (2 * np.pi)))
    xy1 = np.column_stack((samples, np.ones(len(samples))))
    # Center projected values before fitting to retain sub-pixel precision.
    world_center = world[12]
    relative_world = world - world_center
    coefficients = np.linalg.lstsq(xy1, relative_world, rcond=None)[0]
    error = float(np.max(np.abs(xy1 @ coefficients - relative_world)))
    bounds = dict(north=float(lat.max()), south=float(lat.min()),
                  east=float(lon.max()), west=float(lon.min()))
    return world, world_center, coefficients, error, bounds


def _atlas_uv(coefficients, world_center, scale, lo, columns, rows):
    fitted = coefficients * scale
    fitted[2] += world_center * scale - lo
    return tuple(tuple(row) for row in (fitted / (columns, rows)).T)


def plan_atlas(info, lonlat, max_zoom=17, focus_xy=None, target_zoom=None):
    """Fit tile-local XY to a small XYZ atlas and check the fit on a 5×5 grid."""
    lower = np.subtract(info['bounds'][:2], info['origin'][:2])
    upper = np.subtract(info['bounds'][3:5], info['origin'][:2])
    if np.any(upper <= lower):
        raise ValueError('Satellite imagery needs a tile with horizontal extent.')
    world, world_center, coefficients, error, bounds = _fit_world(lower, upper, lonlat)
    start_zoom = max_zoom if target_zoom is None else min(max_zoom, target_zoom)
    side = int(math.isqrt(MAX_ATLAS_TILES))
    for zoom in range(start_zoom, -1, -1):
        scale = 2**zoom
        # Include a texel margin for filtering at atlas boundaries.
        lo = np.maximum(0, np.floor(world.min(axis=0) * scale - 1 / TILE_SIZE).astype(int))
        hi = np.minimum(scale - 1, np.floor(world.max(axis=0) * scale + 1 / TILE_SIZE).astype(int))
        columns, rows = hi - lo + 1
        if columns * rows <= MAX_ATLAS_TILES:
            if error * scale * TILE_SIZE > 0.75:
                continue
            uv = _atlas_uv(coefficients, world_center, scale, lo, columns, rows)
            return AtlasPlan(zoom, int(lo[0]), int(lo[1]), int(columns), int(rows), bounds, uv)
        if focus_xy is not None:
            focus_world = world_center + np.array([focus_xy[0], focus_xy[1], 1.0]) @ coefficients
            focus_tile = np.floor(focus_world * scale).astype(int)
            span = np.minimum(side, hi - lo + 1)
            win_lo = np.array([
                max(lo[i], min(hi[i] - span[i] + 1, focus_tile[i] - span[i] // 2))
                for i in (0, 1)
            ], dtype=int)
            win_hi = win_lo + span - 1
            sub_cols, sub_rows = win_hi - win_lo + 1
            if sub_cols * sub_rows > MAX_ATLAS_TILES:
                continue
            try:
                inv = np.linalg.inv(coefficients[:2])
            except np.linalg.LinAlgError:
                continue
            corners_world = np.array([
                [win_lo[0], win_lo[1]], [win_hi[0] + 1, win_lo[1]],
                [win_lo[0], win_hi[1] + 1], [win_hi[0] + 1, win_hi[1] + 1],
            ], dtype=float) / scale
            corners_xy = (corners_world - world_center - coefficients[2]) @ inv
            sub_lo = np.maximum(lower, corners_xy.min(axis=0))
            sub_hi = np.minimum(upper, corners_xy.max(axis=0))
            if np.any(sub_hi <= sub_lo):
                continue
            _, sub_center, sub_coeff, sub_error, sub_bounds = _fit_world(sub_lo, sub_hi, lonlat)
            if sub_error * scale * TILE_SIZE > 0.75:
                continue
            uv = _atlas_uv(sub_coeff, sub_center, scale, win_lo, sub_cols, sub_rows)
            return AtlasPlan(zoom, int(win_lo[0]), int(win_lo[1]), int(sub_cols), int(sub_rows), sub_bounds, uv)
    raise ValueError('Tile bounds are too distorted for a satellite overlay.')


def plan_for_tile(info, srs, max_zoom=17, focus_xy=None, target_zoom=None):
    coordinates = TileCoordinates(info, srs)
    try:
        return plan_atlas(info, coordinates.lonlat, max_zoom, focus_xy=focus_xy, target_zoom=target_zoom)
    finally:
        coordinates.close()


def _redact_url(url):
    parts = urlsplit(url)
    if not parts.query:
        return url
    redacted = [(k, 'REDACTED' if k.lower() in ('key', 'session') else v)
                for k, v in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(redacted), parts.fragment))


class _BufferedResponse:
    def __init__(self, data, headers):
        self._data = data
        self.headers = headers

    def read(self, size=-1):
        if size is None or size < 0:
            return self._data
        return self._data[:size]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class _HTTPSPool:
    """Thread-safe keep-alive HTTP/HTTPS connection pool using the standard library."""

    def __init__(self, max_connections=DEFAULT_FETCH_WORKERS):
        self.max_connections = max(1, int(max_connections))
        self._ssl_context = ssl.create_default_context()
        self._lock = Lock()
        self._idle = {}
        self._closed = False

    def _checkout(self, key, timeout):
        with self._lock:
            bucket = self._idle.get(key)
            if bucket:
                conn = bucket.pop()
                conn.timeout = timeout
                if conn.sock is not None:
                    conn.sock.settimeout(timeout)
                return conn, True
        scheme, host, port = key
        if scheme == 'https':
            return http.client.HTTPSConnection(host, port, timeout=timeout, context=self._ssl_context), False
        return http.client.HTTPConnection(host, port, timeout=timeout), False

    def _checkin(self, key, conn):
        with self._lock:
            if self._closed:
                conn.close()
                return
            bucket = self._idle.setdefault(key, deque())
            if len(bucket) < self.max_connections:
                bucket.append(conn)
                return
        conn.close()

    def close(self):
        with self._lock:
            self._closed = True
            buckets = list(self._idle.values())
            self._idle.clear()
        for bucket in buckets:
            while bucket:
                try:
                    bucket.pop().close()
                except OSError:
                    pass

    def __call__(self, request, timeout=8):
        parts = urlsplit(request.full_url)
        scheme = parts.scheme.lower()
        if scheme not in ('http', 'https') or not parts.hostname:
            return urlopen(request, timeout=timeout)
        key = (scheme, parts.hostname, parts.port)
        target = (parts.path or '/') + (f'?{parts.query}' if parts.query else '')
        method = request.get_method()
        headers = {k: v for k, v in request.header_items()}
        headers.setdefault('Connection', 'keep-alive')
        body = request.data

        for attempt in range(2):
            conn, reused = self._checkout(key, timeout)
            try:
                conn.request(method, target, body=body, headers=headers)
                response = conn.getresponse()
                data = response.read(MAX_RESPONSE_BYTES + 1)
                status = response.status
                reason = response.reason
                resp_headers = response.headers
                keep = (not response.will_close and len(data) <= MAX_RESPONSE_BYTES and status < 400)
            except (http.client.HTTPException, OSError) as error:
                try:
                    conn.close()
                except OSError:
                    pass
                if reused and attempt == 0:
                    continue
                if isinstance(error, http.client.HTTPException):
                    raise URLError(error) from None
                raise
            if keep:
                self._checkin(key, conn)
            else:
                try:
                    conn.close()
                except OSError:
                    pass
            if status >= 400:
                raise HTTPError(request.full_url, status, reason, resp_headers, BytesIO(data[:1024]))
            return _BufferedResponse(data, resp_headers)
        raise URLError('Connection pool retry exhausted')


def request_image_data(opener, request, cancel, service):
    if cancel.is_set():
        return None
    try:
        with opener(request, timeout=8) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
            if len(data) > MAX_RESPONSE_BYTES:
                raise ValueError('Google Maps returned an oversized response.')
            headers = {
                name: response.headers.get(name, '')
                for name in ('Cache-Control', 'Expires', 'Age', 'Pragma')
                if response.headers.get(name) is not None
            }
            return data, headers
    except HTTPError as error:
        body = ''
        try:
            raw = error.read(1024)
            if raw:
                body = raw.decode('utf-8', errors='replace').strip()
        except Exception:
            pass
        print(f'[YALE satellite] {service} HTTP {error.code} {getattr(error, "reason", "")} '
              f'url={_redact_url(request.full_url)}' + (f'\n  body={body!r}' if body else ''),
              file=sys.stderr, flush=True)
        if error.code == 404:
            raise TileNotFoundError(f'{service} returned HTTP 404.') from None
        raise ValueError(f'{service} returned HTTP {error.code}.') from None
    except (URLError, TimeoutError, OSError) as error:
        reason = getattr(error, 'reason', None)
        details = f'{type(error).__name__}: {error!r}'
        if reason is not None:
            details += f' | reason={type(reason).__name__}: {reason!r}'
        print(f'[YALE satellite] {service} request failed url={_redact_url(request.full_url)}\n  {details}',
              file=sys.stderr, flush=True)
        raise ValueError(f'Could not reach {service}.') from None


def _subtile_centers_xy(plan, tile_shift_xy):
    linear = np.asarray(plan.uv)[:, :2]
    offset = np.asarray(plan.uv)[:, 2]
    shift = np.zeros(2) if tile_shift_xy is None else np.asarray(tile_shift_xy[:2], dtype=float)
    centers = {}
    for row in range(plan.rows):
        for column in range(plan.columns):
            uv_center = np.array([(column + 0.5) / plan.columns, (row + 0.5) / plan.rows])
            centers[(column, row)] = np.linalg.solve(linear, uv_center - offset) + shift
    lat_rad = math.radians(0.5 * (plan.bounds['north'] + plan.bounds['south']))
    edge_m = EARTH_CIRCUMFERENCE_M * math.cos(lat_rad) / (2**plan.zoom)
    return centers, edge_m


def assemble_atlas(plan, fetch, decode, attribution, expires, tile_cache=None, tile_shift_xy=None,
                   horizontal_unit=None, camera_xy=None, max_workers=1, executor=None, max_zoom=None):
    pixels = np.empty((plan.rows * TILE_SIZE, plan.columns * TILE_SIZE, 4), dtype=np.uint8)
    centers, edge_m = _subtile_centers_xy(plan, tile_shift_xy) if tile_cache is not None else (None, 0.0)
    missing = []
    for row in range(plan.rows):
        for column in range(plan.columns):
            tile_x, tile_y = plan.x + column, plan.y + row
            key = (plan.zoom, tile_x, tile_y)
            cached = None if tile_cache is None else tile_cache.get(key, camera_xy)
            y, x = row * TILE_SIZE, column * TILE_SIZE
            if cached is not None:
                tile_pixels, tile_expires, _ = cached
                expires = min(expires, tile_expires)
                pixels[y:y + TILE_SIZE, x:x + TILE_SIZE] = tile_pixels
            else:
                missing.append((row, column, tile_x, tile_y))

    if not missing:
        return SatelliteTexture(pixels, plan.uv, attribution, expires, zoom=plan.zoom,
                                max_zoom=max_zoom, plan=plan)

    if max_workers <= 1 or len(missing) == 1:
        for row, column, tile_x, tile_y in missing:
            response = fetch(tile_x, tile_y, plan.zoom)
            if response is None:
                return None
            data, headers = response
            now = time()
            # Keep only live textures. Shorter server freshness limits win.
            tile_expires, tile_cacheable = parse_cache_headers(headers, expires, now=now)
            expires = min(expires, tile_expires)
            tile_pixels = decode(data)
            y, x = row * TILE_SIZE, column * TILE_SIZE
            pixels[y:y + TILE_SIZE, x:x + TILE_SIZE] = tile_pixels
            if tile_cache is not None and tile_cacheable and tile_expires > now:
                tile_cache.put((plan.zoom, tile_x, tile_y), centers[(column, row)], edge_m, horizontal_unit,
                               tile_pixels, tile_expires, attribution, camera_xy, now=now)
        return SatelliteTexture(pixels, plan.uv, attribution, expires, zoom=plan.zoom,
                                max_zoom=max_zoom, plan=plan)

    abort = Event()

    def fetch_and_decode(item):
        row, column, tile_x, tile_y = item
        if abort.is_set():
            return None
        response = fetch(tile_x, tile_y, plan.zoom)
        if response is None:
            abort.set()
            return None
        data, headers = response
        now = time()
        tile_expires, tile_cacheable = parse_cache_headers(headers, expires, now=now)
        tile_pixels = decode(data)
        return row, column, tile_x, tile_y, tile_pixels, tile_expires, tile_cacheable, now

    own_executor = executor is None
    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(missing))) if own_executor else executor
    try:
        futures = [pool.submit(fetch_and_decode, item) for item in missing]
        results = []
        first_error = None
        cancelled = False
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as error:
                abort.set()
                if first_error is None or (isinstance(error, TileNotFoundError)
                                           and not isinstance(first_error, TileNotFoundError)):
                    first_error = error
            else:
                if result is None:
                    cancelled = True
                else:
                    results.append(result)
        if first_error is not None:
            raise first_error
        if cancelled:
            return None
        for row, column, tile_x, tile_y, tile_pixels, tile_expires, tile_cacheable, now in results:
            expires = min(expires, tile_expires)
            y, x = row * TILE_SIZE, column * TILE_SIZE
            pixels[y:y + TILE_SIZE, x:x + TILE_SIZE] = tile_pixels
            if tile_cache is not None and tile_cacheable and tile_expires > now:
                tile_cache.put((plan.zoom, tile_x, tile_y), centers[(column, row)], edge_m, horizontal_unit,
                               tile_pixels, tile_expires, attribution, camera_xy, now=now)
    finally:
        if own_executor:
            pool.shutdown(wait=True, cancel_futures=True)
    return SatelliteTexture(pixels, plan.uv, attribution, expires, zoom=plan.zoom,
                            max_zoom=max_zoom, plan=plan)


class GoogleXYZ:
    def __init__(self, decode, opener=None, max_workers=None):
        self.decode = decode
        self._pool = _HTTPSPool() if opener is None else None
        self.opener = self._pool if opener is None else opener
        if max_workers is None:
            self.max_workers = DEFAULT_FETCH_WORKERS if opener is None else 1
        else:
            self.max_workers = max(1, int(max_workers))
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers) if self.max_workers > 1 else None

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        if self._pool is not None:
            self._pool.close()

    def texture(self, info, srs, cancel, plan=None, tile_cache=None, tile_shift_xy=None,
                camera_xy=None, max_zoom=17, focus_xy=None, target_zoom=None):
        horizontal_unit = srs.get('units', {}).get('horizontal')
        if plan is None:
            plan = plan_for_tile(info, srs, max_zoom=max_zoom, focus_xy=focus_xy, target_zoom=target_zoom)

        def fetch(x, y, z):
            url = GOOGLE_XYZ.format(x=x, y=y, z=z)
            return request_image_data(self.opener, Request(url), cancel, 'Google Maps XYZ')

        # This endpoint supplies image bytes without a viewport attribution response.
        for _ in range(5):
            try:
                return assemble_atlas(
                    plan, fetch, self.decode, 'Satellite imagery', float('inf'),
                    tile_cache=tile_cache, tile_shift_xy=tile_shift_xy,
                    horizontal_unit=horizontal_unit, camera_xy=camera_xy,
                    max_workers=self.max_workers, executor=self._executor,
                )
            except TileNotFoundError:
                if plan.zoom <= 0:
                    raise
                plan = plan_for_tile(info, srs, max_zoom=plan.zoom - 1, focus_xy=focus_xy)
        return assemble_atlas(
            plan, fetch, self.decode, 'Satellite imagery', float('inf'),
            tile_cache=tile_cache, tile_shift_xy=tile_shift_xy,
            horizontal_unit=horizontal_unit, camera_xy=camera_xy,
            max_workers=self.max_workers, executor=self._executor,
        )


class GoogleSatellite:
    def __init__(self, key, decode, opener=None, max_workers=None):
        self.key = key
        self.decode = decode
        self._pool = _HTTPSPool() if opener is None else None
        self.opener = self._pool if opener is None else opener
        if max_workers is None:
            self.max_workers = DEFAULT_FETCH_WORKERS if opener is None else 1
        else:
            self.max_workers = max(1, int(max_workers))
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers) if self.max_workers > 1 else None
        self.session = ''
        self.session_expiry = 0
        self._viewport_cache = {}

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        if self._pool is not None:
            self._pool.close()
        self._viewport_cache.clear()

    def request(self, endpoint, query, cancel, body=None):
        if cancel.is_set():
            return None
        url = f'https://tile.googleapis.com/{endpoint}?{urlencode(dict(query, key=self.key))}'
        request = Request(url, data=None if body is None else json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'} if body is not None else {})
        return request_image_data(self.opener, request, cancel, 'Google Maps Tile API')

    def _viewport(self, query, plan, cancel):
        bounds = plan.bounds
        cache_key = (
            self.session,
            plan.zoom,
            round(bounds['north'], 5),
            round(bounds['south'], 5),
            round(bounds['east'], 5),
            round(bounds['west'], 5),
        )
        now = time()
        cached = self._viewport_cache.get(cache_key)
        if cached is not None:
            attribution, viewport_expires, reported_max_zoom = cached
            if viewport_expires > now:
                return attribution, viewport_expires, reported_max_zoom
            del self._viewport_cache[cache_key]
        response = self.request('tile/v1/viewport', dict(query, zoom=plan.zoom, **bounds), cancel)
        if response is None:
            return None
        now = time()
        viewport_expires, viewport_cacheable = parse_cache_headers(response[1], self.session_expiry, now=now)
        metadata = json.loads(response[0])
        attribution = metadata['copyright']
        zooms = [region['maxZoom'] for region in metadata.get('maxZoomRects', [])]
        reported_max_zoom = max(zooms) if zooms else None
        if viewport_cacheable and viewport_expires > now and isinstance(attribution, str) and attribution.strip():
            self._viewport_cache[cache_key] = (attribution, viewport_expires, reported_max_zoom)
        return attribution, viewport_expires, reported_max_zoom

    def texture(self, info, srs, cancel, plan=None, tile_cache=None, tile_shift_xy=None,
                camera_xy=None, max_zoom=17, focus_xy=None, target_zoom=None):
        horizontal_unit = srs.get('units', {}).get('horizontal')
        if plan is None:
            plan = plan_for_tile(info, srs, max_zoom=max_zoom, focus_xy=focus_xy, target_zoom=target_zoom)
        if not self.session or self.session_expiry <= time() + 10:
            response = self.request('v1/createSession', {}, cancel,
                                    dict(mapType='satellite', language='en-US', region='US'))
            if response is None:
                return None
            session = json.loads(response[0])
            if (session['tileWidth'], session['tileHeight']) != (TILE_SIZE, TILE_SIZE):
                raise ValueError('Google Maps returned an unexpected tile size.')
            self.session_expiry = int(session['expiry'])
            self.session = session['session']
            self._viewport_cache.clear()
        query = {'session': self.session}
        viewport = self._viewport(query, plan, cancel)
        if viewport is None:
            return None
        attribution, viewport_expires, reported_max_zoom = viewport
        # The viewport may report several overlapping availability rectangles.
        # If all intersecting rectangles are coarser, request the coarser atlas.
        if reported_max_zoom is not None and reported_max_zoom < plan.zoom:
            plan = plan_for_tile(info, srs, max_zoom=reported_max_zoom, focus_xy=focus_xy)
            viewport = self._viewport(query, plan, cancel)
            if viewport is None:
                return None
            attribution, viewport_expires, next_max_zoom = viewport
            if next_max_zoom is not None:
                reported_max_zoom = min(reported_max_zoom, next_max_zoom)
        if not isinstance(attribution, str) or not attribution.strip():
            raise ValueError('Google Maps returned no imagery attribution.')

        def fetch(x, y, z):
            return self.request(f'v1/2dtiles/{z}/{x}/{y}', query, cancel)

        base_expires = min(self.session_expiry, viewport_expires)
        for _ in range(5):
            try:
                return assemble_atlas(
                    plan, fetch, self.decode, attribution, base_expires,
                    tile_cache=tile_cache, tile_shift_xy=tile_shift_xy,
                    horizontal_unit=horizontal_unit, camera_xy=camera_xy,
                    max_workers=self.max_workers, executor=self._executor,
                    max_zoom=reported_max_zoom,
                )
            except TileNotFoundError:
                if plan.zoom <= 0:
                    raise
                plan = plan_for_tile(info, srs, max_zoom=plan.zoom - 1, focus_xy=focus_xy)
        return assemble_atlas(
            plan, fetch, self.decode, attribution, base_expires,
            tile_cache=tile_cache, tile_shift_xy=tile_shift_xy,
            horizontal_unit=horizontal_unit, camera_xy=camera_xy,
            max_workers=self.max_workers, executor=self._executor,
            max_zoom=reported_max_zoom,
        )
