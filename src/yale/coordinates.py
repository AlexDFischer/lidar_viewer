"""Pick a displayed LiDAR return and read georeferenced camera coordinates."""
import ctypes as C
from ctypes.util import find_library
import math
from pathlib import Path
import sys

import numpy as np

from yale.full_resolution import VERTEX


def parse_wgs84(text):
    parts = text.split(',') if ',' in text else text.split()
    try:
        lat, lon = (float(part.strip().removesuffix('°')) for part in parts)
    except ValueError:
        raise ValueError('Enter a WGS 84 coordinate as latitude, longitude.') from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('Latitude must be within ±90° and longitude within ±180°.')
    return lon, lat


class ProjCoordinate(C.Structure):
    _fields_ = [('x', C.c_double), ('y', C.c_double),
                ('z', C.c_double), ('time', C.c_double)]


class TileCoordinates:
    def __init__(self, info, srs):
        self.origin = np.array(info['origin'], dtype=float)
        self.transform = None
        self.context = None
        self.error = None
        self.vertical = 'source Z'
        try:
            horizontal = srs.get('horizontal')
            if not horizontal:
                self.error = 'Tile has no horizontal CRS'
                return
            units = srs.get('units', {})
            unit = units.get('vertical') or (units.get('horizontal') if not srs.get('isgeographic') else '')
            unit = {'meter': 'm', 'metre': 'm', 'foot': 'ft', 'US survey foot': 'US ft'}.get(unit, unit)
            vertical_wkt = srs.get('vertical', '')
            datum = 'NAVD88' if 'NAVD88' in vertical_wkt else 'source Z'
            self.vertical = ' '.join(value for value in (unit, datum) if value)
            ext = '.dylib' if sys.platform == 'darwin' else '.so'
            bundled = Path(sys.prefix) / f'lib/libproj{ext}'
            library = str(bundled) if bundled.is_file() else find_library('proj')
            if not library:
                self.error = 'PROJ library unavailable'
                return
            self.proj = C.CDLL(library)
            for name, result, args in [
                ('proj_context_create', C.c_void_p, []),
                ('proj_context_destroy', None, [C.c_void_p]),
                ('proj_context_set_database_path', C.c_int, [C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p]),
                ('proj_context_set_search_paths', None, [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)]),
                ('proj_create_crs_to_crs', C.c_void_p, [C.c_void_p, C.c_char_p, C.c_char_p, C.c_void_p]),
                ('proj_normalize_for_visualization', C.c_void_p, [C.c_void_p, C.c_void_p]),
                ('proj_trans', ProjCoordinate, [C.c_void_p, C.c_int, ProjCoordinate]),
                ('proj_destroy', None, [C.c_void_p]),
            ]:
                function = getattr(self.proj, name)
                function.restype, function.argtypes = result, args
            self.context = self.proj.proj_context_create()
            # Keep the packaged library and its database together. The system
            # library otherwise uses its own configured search paths.
            share = Path(sys.prefix) / 'share' if bundled.is_file() else Path('/usr/share')
            database = share / 'proj/proj.db'
            if database.is_file():
                paths = (C.c_char_p * 1)(bytes(database.parent))
                self.proj.proj_context_set_search_paths(self.context, 1, paths)
                self.proj.proj_context_set_database_path(self.context, bytes(database), None, None)
            raw = self.proj.proj_create_crs_to_crs(self.context, horizontal.encode(), b'EPSG:4326', None)
            if raw:
                try:
                    self.transform = self.proj.proj_normalize_for_visualization(self.context, raw)
                finally:
                    self.proj.proj_destroy(raw)
            if not self.transform:
                self.error = 'Could not transform tile CRS'
        except (KeyError, AttributeError, OSError, RuntimeError, TypeError):
            self.error = 'Tile CRS could not be read'

    def close(self):
        if self.transform:
            self.proj.proj_destroy(self.transform)
            self.transform = None
        if self.context:
            self.proj.proj_context_destroy(self.context)
            self.context = None

    def lonlat(self, xyz):
        if not self.transform:
            return None
        x, y = xyz[:2] + self.origin[:2]
        result = self.proj.proj_trans(self.transform, 1, ProjCoordinate(x, y, 0, 0))
        if math.isfinite(result.x) and math.isfinite(result.y):
            return result.x, result.y
        return None

    def local_xy(self, lon, lat):
        if self.transform:
            result = self.proj.proj_trans(self.transform, -1, ProjCoordinate(lon, lat, 0, 0))
            if math.isfinite(result.x) and math.isfinite(result.y):
                return np.array([result.x, result.y]) - self.origin[:2]
        return None

    def location(self, xyz):
        lonlat = self.lonlat(xyz)
        if lonlat is None:
            return self.error or 'Outside CRS coverage'
        lon, lat = lonlat
        return f'{lat:.7f}°, {lon:.7f}°'

    def elevation(self, xyz):
        return f'{xyz[2] + self.origin[2]:,.2f} {self.vertical}'

    def azimuth(self, eye, forward, step):
        start = self.lonlat(eye)
        end = self.lonlat(eye + forward * step)
        if start is None or end is None:
            angle = round(math.degrees(math.atan2(forward[0], forward[1])), 1) % 360
            return f'{angle:05.1f}° grid'
        lon1, lat1 = map(math.radians, start)
        lon2, lat2 = map(math.radians, end)
        delta = lon2 - lon1
        angle = math.degrees(math.atan2(
            math.sin(delta) * math.cos(lat2),
            math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(delta),
        )) % 360
        return f'{round(angle, 1) % 360:05.1f}° true'


class PointPicker:
    def __init__(self, packed, info, blocks, classes, *, center_scan=None):
        self.points = np.memmap(packed, mode='r', dtype=VERTEX, shape=(info['count'],))
        self.blocks = blocks
        self.classes = frozenset(classes)
        self.center_scan = center_scan

    def nearest_xy(self, xy):
        best_distance = np.inf
        nearest = None
        for limit, start, count in self.blocks.nearest_xy_ranges(xy):
            if limit > best_distance:
                break
            for offset in range(start, start + count, 250_000):
                xyz = self.points['xyz'][offset:min(offset + 250_000, start + count)]
                dx, dy = (xyz[:, :2] - xy).T
                distances = dx**2 + dy**2
                best = distances.argmin()
                if distances[best] < best_distance:
                    best_distance = distances[best]
                    nearest = xyz[best].astype(float)
        return nearest

    def pick(self, matrix, size, pixel, hidden, point_size, center=False, *, limit=None):
        if self.classes <= hidden:
            return None
        width, height = size
        x, y = pixel
        clip_x, clip_y = 2 * x / width - 1, 1 - 2 * y / height
        hidden_mask = np.zeros(256, dtype=bool)
        if hidden:
            hidden_mask[list(hidden)] = True

        # Hover keeps the frontmost return when the cursor hits a point sprite.
        if not center:
            radius = max(0.5, point_size / 2)
            narrowed = matrix.copy()
            narrowed[:, :2] -= matrix[:, 3:4] * (clip_x, clip_y)
            narrowed[:, :2] *= (width/(2*radius), height/(2*radius))
            ranges = ((0, start, count) for start, count in self.blocks.visible_ranges(narrowed, limit))
            hit = self.pick_ranges(matrix, size, pixel, hidden_mask, ranges, radius, ground_limit=limit)
            if hit is not None:
                return hit

        ranges = self.blocks.nearest_screen_ranges(matrix, size, pixel, limit)
        return self.pick_ranges(matrix, size, pixel, hidden_mask, ranges, ground_limit=limit)

    def select(self, matrix, size, pixel, hidden, radius, *, limit=None):
        if self.classes <= hidden:
            return None
        hidden_mask = np.zeros(256, dtype=bool)
        hidden_mask[list(hidden)] = True
        ranges = self.blocks.nearest_screen_ranges(matrix, size, pixel, limit)
        return self.pick_ranges(matrix, size, pixel, hidden_mask, ranges, circle_radius=radius, ground_limit=limit)

    def pick_center(self, matrix, size, hidden, eye, radius, *, limit=None):
        if self.classes <= hidden:
            return None
        width, height = size
        pixel = width / 2, height / 2
        hidden_mask = np.zeros(256, dtype=bool)
        hidden_mask[list(hidden)] = True
        narrowed = matrix.copy()
        box_radius = max(.5, radius)
        narrowed[:, :2] *= (width / (2 * box_radius), height / (2 * box_radius))
        nearby = ((0, start, count) for start, count in self.blocks.visible_ranges(narrowed, limit))
        point = self.pick_ranges(matrix, size, pixel, hidden_mask, nearby, circle_radius=radius, eye=eye,
                                 ground_limit=limit)
        if point is not None:
            return point
        ranges = self.blocks.nearest_screen_ranges(matrix, size, pixel, limit)
        return self.pick_ranges(matrix, size, pixel, hidden_mask, ranges, ground_limit=limit)

    def pick_ranges(self, matrix, size, pixel, hidden_mask, ranges, radius=None, *,
                    circle_radius=None, eye=None, ground_limit=None):
        circle_limit = None if circle_radius is None else circle_radius**2
        # Only the navigation center path ranks by world distance. Keep screen
        # and depth ranked picks on NumPy to preserve closely spaced ties.
        native = (self.center_scan(self.points, matrix, size, pixel, hidden_mask,
                                    circle_limit, eye, ground_limit)
                  if self.center_scan is not None and eye is not None and circle_limit is not None
                  and radius is None else None)
        best = None
        for limit, start, count in ranges:
            if circle_limit is not None and limit > circle_limit:
                break
            if radius is None and eye is None and best is not None and limit > best[0][0]:
                break
            if native is not None and 0 <= start <= start + count <= len(self.points):
                hit = native.scan(start, count)
            else:
                hit = self._scan_numpy_range(matrix, size, pixel, hidden_mask, start, count,
                                             radius, circle_limit, eye, ground_limit)
            if hit is not None and (best is None or hit[0] < best[0]):
                best = hit
        if best is None:
            return None
        index = best[1]
        return index if circle_radius is not None and eye is None else self.points['xyz'][index].astype(float)

    def _scan_numpy_range(self, matrix, size, pixel, hidden_mask, start, count,
                          radius, circle_limit, eye, ground_limit):
        width, height = size
        x, y = pixel
        best = None
        for offset in range(start, start + count, 250_000):
            records = self.points[offset:min(offset + 250_000, start + count)]
            xyz = records['xyz']
            w = xyz @ matrix[:3, 3] + matrix[3, 3]
            divisor = np.where(w > 0, w, 1)
            px = ((xyz @ matrix[:3, 0] + matrix[3, 0]) / divisor + 1) * (width / 2)
            py = (1 - (xyz @ matrix[:3, 1] + matrix[3, 1]) / divisor) * (height / 2)
            keep = ((w > 0) & (px >= 0) & (px <= width) & (py >= 0) & (py <= height)
                    & ~hidden_mask[records['classification']])
            dx, dy = px - x, py - y
            if radius is not None:
                keep &= dx**2 + dy**2 <= radius**2
            if circle_limit is not None:
                keep &= dx**2 + dy**2 <= circle_limit
            if ground_limit is not None and keep.any():
                rows = np.flatnonzero(keep)
                origin, maximum = ground_limit
                xy = xyz[rows, :2] - origin
                keep[rows] = np.sum(xy**2, axis=1) <= maximum**2
            selected = xyz[keep]
            if not len(selected):
                continue
            depth = (selected @ matrix[:3, 2] + matrix[3, 2]) / w[keep]
            distance = dx[keep]**2 + dy[keep]**2
            if eye is not None:
                primary, secondary = np.sum((selected - eye)**2, axis=1), distance
            else:
                primary, secondary = (distance, depth) if radius is None else (depth, distance)
            primary[np.abs(depth) > 1] = np.inf
            nearest = primary.min()
            if not np.isfinite(nearest):
                continue
            ties = np.flatnonzero(primary == nearest)
            index = ties[np.argmin(secondary[ties])]
            rank = primary[index], secondary[index]
            if best is None or rank < best[0]:
                best = rank, offset + int(np.flatnonzero(keep)[index])
        return best
