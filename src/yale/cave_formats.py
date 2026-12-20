"""Load additional cave survey formats: KML/KMZ, GeoJSON, Survex .3d, Therion .lox, and Walls .wpj/.srv."""
from __future__ import annotations

import datetime
import json
import math
from pathlib import Path
import re
import shutil
import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from yale.compass import (
    CAVE_LINE_VERTEX,
    CompassProject,
    CompassShot,
    CompassSurveyMeta,
    FEET_TO_METERS,
    SolvedCaveSurvey,
    _average_azimuth,
    _average_inclination,
    _normalize_crs_string,
    _resolve_case_insensitive,
    _vertical_scale_from_meters,
    build_passage_vertices,
    compass_crs_string,
    copy_survey_to_folder as _copy_compass_to_folder,
    elevation_color_rgba,
    load_compass_survey,
    mak_referenced_files,
    project_cave_dir,
    remove_survey_from_folder as _remove_compass_from_folder,
    solve_compass_project,
    transform_xy,
)

ALL_CAVE_EXTENSIONS = frozenset({
    '.mak', '.dat', '.plt',
    '.kml', '.kmz', '.geojson', '.json',
    '.3d', '.lox',
    '.wpj', '.srv',
})

OVERLAY_CAVE_EXTENSIONS = frozenset({
    '.mak', '.plt',
    '.kml', '.kmz', '.geojson',
    '.3d', '.lox',
    '.wpj',
})

CAVE_FILE_DIALOG_FILTER = (
    'Cave surveys (*.mak *.MAK *.plt *.PLT *.3d *.3D *.lox *.LOX *.wpj *.WPJ '
    '*.kml *.KML *.kmz *.KMZ *.geojson *.GEOJSON);;'
    'COMPASS (*.mak *.MAK *.plt *.PLT);;'
    'Survex / Therion (*.3d *.3D *.lox *.LOX);;'
    'Walls (*.wpj *.WPJ);;'
    'KML / KMZ / GeoJSON (*.kml *.KML *.kmz *.KMZ *.geojson *.GEOJSON)'
)


def is_any_cave_survey_path(path: str | Path) -> bool:
    suffix = Path(path).suffix.lower()
    return suffix in (ALL_CAVE_EXTENSIONS - {'.json'})


# ---------------------------------------------------------------------------
# 1. KML / KMZ and GeoJSON
# ---------------------------------------------------------------------------

def _haversine_3d_m(lon1: float, lat1: float, z1: float, lon2: float, lat2: float, z2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    horiz = 2.0 * r * math.asin(min(1.0, math.sqrt(a)))
    return math.hypot(horiz, z2 - z1)


def _strip_ns(tag: str) -> str:
    return tag.rsplit('}', 1)[-1] if '}' in tag else tag


def _parse_kml_coords(text: str) -> list[tuple[float, float, float]]:
    pts: list[tuple[float, float, float]] = []
    for token in text.strip().split():
        parts = token.split(',')
        if len(parts) < 2:
            continue
        try:
            lon = float(parts[0])
            lat = float(parts[1])
            z = float(parts[2]) if len(parts) >= 3 and parts[2] else 0.0
        except ValueError:
            continue
        pts.append((lon, lat, z))
    return pts


def _build_geographic_survey(
    path: Path,
    name: str,
    named_points: list[tuple[str, tuple[float, float, float], int]],
    polylines: list[tuple[list[tuple[float, float, float]], int]],
    surveys: list[CompassSurveyMeta],
) -> SolvedCaveSurvey:
    # If all polyline Z values are 0.0 (2D plan export like Therion KML) and there is a
    # 3D reference/entrance point, lift the 2D plan to the reference elevation so it sits
    # near the cave instead of at sea level.
    warnings: list[str] = []
    poly_zs = [pt[2] for line, _ in polylines for pt in line]
    if poly_zs and all(abs(z) < 1e-6 for z in poly_zs):
        nonzero_pts = [pt[2] for _, pt, _ in named_points if abs(pt[2]) > 1e-6]
        if nonzero_pts:
            fallback_z = float(np.mean(nonzero_pts))
            polylines = [([(x, y, fallback_z) for x, y, _ in line], s_idx) for line, s_idx in polylines]
            warnings.append(f'2D plan coordinates elevated to reference Z ({fallback_z:.1f} m)')
        else:
            warnings.append('2D coordinates only (Z = 0 m)')

    station_names: list[str] = []
    station_xyz: list[tuple[float, float, float]] = []
    station_survey: list[int] = []
    station_fixed: list[bool] = []
    coord_to_idx: dict[tuple[int, int, int], int] = {}

    def intern_point(pt: tuple[float, float, float], s_idx: int, label: str | None = None, fixed: bool = False) -> int:
        key = (round(pt[0] * 1e7), round(pt[1] * 1e7), round(pt[2] * 100))
        existing = coord_to_idx.get(key)
        if existing is not None:
            if label and station_names[existing].startswith('P'):
                station_names[existing] = label
            if fixed:
                station_fixed[existing] = True
            return existing
        idx = len(station_names)
        coord_to_idx[key] = idx
        station_names.append(label or f'P{idx + 1}')
        station_xyz.append(pt)
        station_survey.append(s_idx)
        station_fixed.append(fixed)
        return idx

    for label, pt, s_idx in named_points:
        intern_point(pt, s_idx, label=label, fixed=True)

    segments: list[tuple[int, int]] = []
    seg_surveys: list[int] = []
    total_len = 0.0
    for line, s_idx in polylines:
        if len(line) < 2:
            continue
        prev = intern_point(line[0], s_idx, fixed=True)
        for pt in line[1:]:
            curr = intern_point(pt, s_idx, fixed=True)
            if curr != prev:
                p0 = station_xyz[prev]
                p1 = station_xyz[curr]
                total_len += _haversine_3d_m(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2])
                segments.append((prev, curr))
                seg_surveys.append(s_idx)
            prev = curr

    if not station_names:
        raise ValueError(f'No coordinates found in {path.name}.')

    seg_arr = np.array(segments, dtype=np.int32).reshape(-1, 2)
    return SolvedCaveSurvey(
        source_path=path,
        name=name,
        crs_proj='EPSG:4326',
        datum='WGS 1984',
        utm_zone=None,
        station_names=tuple(station_names),
        station_xyz_m=np.array(station_xyz, dtype=np.float64),
        station_survey=np.array(station_survey, dtype=np.int32),
        station_fixed=np.array(station_fixed, dtype=bool),
        segment_indices=seg_arr,
        segment_survey=np.array(seg_surveys, dtype=np.int32),
        segment_splay=np.zeros(len(segments), dtype=bool),
        segment_lrud=np.full((len(segments), 4), np.nan, dtype=np.float32),
        segment_lrud_at_to=np.zeros(len(segments), dtype=bool),
        surveys=tuple(surveys),
        total_length_m=total_len,
        loop_count=0,
        rms_residual_m=0.0,
        max_residual_m=0.0,
        warnings=tuple(warnings),
    )


def load_kml_survey(path: str | Path) -> SolvedCaveSurvey:
    """Load a 3D/2D KML or KMZ cave survey/map file (WGS 84)."""
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == '.kmz':
        with zipfile.ZipFile(path, 'r') as zf:
            kml_names = [n for n in zf.namelist() if n.lower().endswith('.kml')]
            if not kml_names:
                raise ValueError(f'No .kml document found inside {path.name}.')
            # Prefer doc.kml if present.
            kml_names.sort(key=lambda n: (n.lower() != 'doc.kml', n.lower()))
            xml_bytes = zf.read(kml_names[0])
    else:
        xml_bytes = path.read_bytes()

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as error:
        raise ValueError(f'Invalid KML XML in {path.name}: {error}') from None

    doc_name = path.stem
    for elem in root.iter():
        if _strip_ns(elem.tag) in ('Document', 'Folder'):
            for child in elem:
                if _strip_ns(child.tag) == 'name' and child.text and child.text.strip():
                    doc_name = child.text.strip()
                    break
            break

    surveys: list[CompassSurveyMeta] = []
    named_points: list[tuple[str, tuple[float, float, float], int]] = []
    polylines: list[tuple[list[tuple[float, float, float]], int]] = []

    for elem in root.iter():
        if _strip_ns(elem.tag) != 'Placemark':
            continue
        pm_name = ''
        for child in elem:
            if _strip_ns(child.tag) == 'name' and child.text:
                pm_name = child.text.strip()
                break
        s_idx = len(surveys)
        surveys.append(CompassSurveyMeta(
            cave=doc_name,
            name=pm_name or f'Placemark {s_idx + 1}',
            date='',
            comment='',
            team='',
            declination=0.0,
            source_file=path.name,
        ))
        for sub in elem.iter():
            tag = _strip_ns(sub.tag)
            if tag == 'Point':
                for c in sub.iter():
                    if _strip_ns(c.tag) == 'coordinates' and c.text:
                        pts = _parse_kml_coords(c.text)
                        if pts:
                            named_points.append((pm_name or f'Pt{len(named_points) + 1}', pts[0], s_idx))
            elif tag in ('LineString', 'LinearRing'):
                for c in sub.iter():
                    if _strip_ns(c.tag) == 'coordinates' and c.text:
                        pts = _parse_kml_coords(c.text)
                        if len(pts) >= 2:
                            polylines.append((pts, s_idx))

    if not surveys:
        surveys.append(CompassSurveyMeta(
            cave=doc_name, name=doc_name, date='', comment='', team='', declination=0.0, source_file=path.name,
        ))
    return _build_geographic_survey(path, doc_name, named_points, polylines, surveys)


def load_geojson_survey(path: str | Path) -> SolvedCaveSurvey:
    """Load a GeoJSON cave survey/linework file (WGS 84)."""
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    doc_name = str(data.get('name') or path.stem)
    features = data.get('features') if data.get('type') == 'FeatureCollection' else [data]

    surveys: list[CompassSurveyMeta] = []
    named_points: list[tuple[str, tuple[float, float, float], int]] = []
    polylines: list[tuple[list[tuple[float, float, float]], int]] = []

    def _to_pt(c) -> tuple[float, float, float]:
        return (float(c[0]), float(c[1]), float(c[2]) if len(c) >= 3 else 0.0)

    def _collect_geom(geom: dict | None, label: str, s_idx: int):
        if not geom:
            return
        gtype = geom.get('type')
        coords = geom.get('coordinates') or []
        if gtype == 'Point' and len(coords) >= 2:
            named_points.append((label or f'Pt{len(named_points) + 1}', _to_pt(coords), s_idx))
        elif gtype == 'MultiPoint':
            for i, c in enumerate(coords):
                if len(c) >= 2:
                    named_points.append((f'{label or "Pt"}_{i + 1}', _to_pt(c), s_idx))
        elif gtype == 'LineString':
            pts = [_to_pt(c) for c in coords if len(c) >= 2]
            if len(pts) >= 2:
                polylines.append((pts, s_idx))
        elif gtype == 'MultiLineString':
            for line in coords:
                pts = [_to_pt(c) for c in line if len(c) >= 2]
                if len(pts) >= 2:
                    polylines.append((pts, s_idx))
        elif gtype == 'Polygon':
            for ring in coords:
                pts = [_to_pt(c) for c in ring if len(c) >= 2]
                if len(pts) >= 2:
                    polylines.append((pts, s_idx))
        elif gtype == 'MultiPolygon':
            for poly in coords:
                for ring in poly:
                    pts = [_to_pt(c) for c in ring if len(c) >= 2]
                    if len(pts) >= 2:
                        polylines.append((pts, s_idx))
        elif gtype == 'GeometryCollection':
            for child in geom.get('geometries', ()):
                _collect_geom(child, label, s_idx)

    for feat in features:
        if not isinstance(feat, dict):
            continue
        if feat.get('type') == 'Feature':
            props = feat.get('properties') or {}
            label = str(props.get('name') or props.get('station') or props.get('id') or '')
            geom = feat.get('geometry')
        else:
            label = ''
            geom = feat
        s_idx = len(surveys)
        surveys.append(CompassSurveyMeta(
            cave=doc_name,
            name=label or f'Feature {s_idx + 1}',
            date='',
            comment='',
            team='',
            declination=0.0,
            source_file=path.name,
        ))
        _collect_geom(geom, label, s_idx)

    return _build_geographic_survey(path, doc_name, named_points, polylines, surveys)


# ---------------------------------------------------------------------------
# 2. Survex .3d (binary img format v8)
# ---------------------------------------------------------------------------

def _read_3d_label_delta(data: bytes, pos: int, buf: bytearray) -> int:
    b = data[pos]
    pos += 1
    if b != 0:
        d = b >> 4
        a = b & 0x0f
    else:
        d = data[pos]
        pos += 1
        if d == 255:
            (d,) = struct.unpack_from('<I', data, pos)
            pos += 4
        a = data[pos]
        pos += 1
        if a == 255:
            (a,) = struct.unpack_from('<I', data, pos)
            pos += 4
    if d > 0:
        del buf[max(0, len(buf) - d):]
    if a > 0:
        buf.extend(data[pos:pos + a])
        pos += a
    return pos


def load_survex_3d(path: str | Path) -> SolvedCaveSurvey:
    """Load a Survex .3d binary file (format version 8)."""
    path = Path(path).expanduser().resolve()
    data = path.read_bytes()
    nl1 = data.find(b'\n')
    if nl1 < 0 or data[:nl1].rstrip(b'\r') != b'Survex 3D Image File':
        raise ValueError(f'{path.name} is not a Survex .3d file.')
    pos = nl1 + 1
    nl2 = data.find(b'\n', pos)
    if nl2 < 0:
        raise ValueError(f'Truncated Survex .3d header in {path.name}.')
    version_str = data[pos:nl2].decode('ascii', errors='replace').strip()
    if not version_str.startswith('v') or int(version_str[1:].split('.')[0]) < 8:
        raise ValueError(f'Unsupported Survex .3d version "{version_str}" (v8+ required).')
    pos = nl2 + 1

    nl3 = data.find(b'\n', pos)
    if nl3 < 0:
        raise ValueError(f'Truncated Survex .3d metadata in {path.name}.')
    meta_parts = data[pos:nl3].split(b'\x00')
    title = meta_parts[0].decode('utf-8', errors='replace') if len(meta_parts) >= 1 and meta_parts[0] else path.stem
    crs_raw = meta_parts[1].decode('utf-8', errors='replace').strip() if len(meta_parts) >= 2 else ''
    crs_proj = _normalize_crs_string(crs_raw) if crs_raw else None
    pos = nl3 + 1

    # Timestamp line (@unix_seconds\n)
    nl4 = data.find(b'\n', pos)
    if nl4 < 0:
        raise ValueError(f'Truncated Survex .3d timestamp in {path.name}.')
    pos = nl4 + 1
    # File-wide flags byte
    if pos >= len(data):
        raise ValueError(f'Truncated Survex .3d flags in {path.name}.')
    pos += 1

    style = -1
    cur_pos: tuple[int, int, int] | None = None
    cur_date = ''
    label_buf = bytearray()

    # Raw records collected in order
    raw_legs: list[tuple[tuple[int, int, int], tuple[int, int, int], int, str, str]] = []
    raw_labels: list[tuple[str, tuple[int, int, int], int]] = []
    xsects: dict[str, tuple[float | None, float | None, float | None, float | None]] = {}
    traverse_errors: list[float] = []
    epoch_1900 = datetime.date(1900, 1, 1)

    n = len(data)
    while pos < n:
        code = data[pos]
        pos += 1
        if code <= 0x04:
            if code == 0x00 and style == 0:
                break  # STOP
            style = code
        elif code == 0x0f:  # MOVE
            cur_pos = struct.unpack_from('<iii', data, pos)
            pos += 12
        elif code == 0x10:  # DATE none
            cur_date = ''
        elif code == 0x11:  # DATE single
            (days,) = struct.unpack_from('<H', data, pos)
            pos += 2
            cur_date = (epoch_1900 + datetime.timedelta(days=days)).isoformat()
        elif code == 0x12:  # DATE span (u16 + u8)
            days, _span = struct.unpack_from('<HB', data, pos)
            pos += 3
            cur_date = (epoch_1900 + datetime.timedelta(days=days)).isoformat()
        elif code == 0x13:  # DATE range (u16 + u16)
            days, _days2 = struct.unpack_from('<HH', data, pos)
            pos += 4
            cur_date = (epoch_1900 + datetime.timedelta(days=days)).isoformat()
        elif code == 0x1f:  # ERROR
            _legs, _length, err_e, _err_h, _err_v = struct.unpack_from('<iiiii', data, pos)
            pos += 20
            traverse_errors.append(err_e * 0.01)
        elif 0x30 <= code <= 0x33:  # XSECT
            pos = _read_3d_label_delta(data, pos, label_buf)
            st_name = label_buf.decode('utf-8', errors='replace')
            if code <= 0x31:
                l, r, u, d = struct.unpack_from('<hhhh', data, pos)
                pos += 8
                omit = -1
            else:
                l, r, u, d = struct.unpack_from('<iiii', data, pos)
                pos += 16
                omit = -1
            xsects[st_name] = tuple(None if v == omit or v < 0 else v * 0.01 for v in (l, u, d, r))
        elif 0x40 <= code <= 0x7f:  # LINE
            flags = code & 0x3f
            if not (flags & 0x20):
                pos = _read_3d_label_delta(data, pos, label_buf)
            survey_name = label_buf.decode('utf-8', errors='replace')
            nxt = struct.unpack_from('<iii', data, pos)
            pos += 12
            if cur_pos is not None:
                raw_legs.append((cur_pos, nxt, flags, survey_name, cur_date))
            cur_pos = nxt
        elif code >= 0x80:  # LABEL
            flags = code & 0x7f
            pos = _read_3d_label_delta(data, pos, label_buf)
            st_name = label_buf.decode('utf-8', errors='replace')
            xyz_cm = struct.unpack_from('<iii', data, pos)
            pos += 12
            raw_labels.append((st_name, xyz_cm, flags))
        else:
            # Unknown reserved opcode — cannot safely advance.
            break

    # Build station table indexed by exact centimeter coordinate.
    station_names: list[str] = []
    station_xyz_list: list[tuple[float, float, float]] = []
    station_survey_list: list[int] = []
    station_fixed_list: list[bool] = []
    coord_to_idx: dict[tuple[int, int, int], int] = {}
    survey_map: dict[str, int] = {}
    surveys: list[CompassSurveyMeta] = []

    def intern_survey(sname: str, sdate: str = '') -> int:
        key = sname or title
        idx = survey_map.get(key)
        if idx is None:
            idx = len(surveys)
            survey_map[key] = idx
            surveys.append(CompassSurveyMeta(
                cave=title, name=key, date=sdate, comment='', team='', declination=0.0, source_file=path.name,
            ))
        return idx

    for st_name, xyz_cm, flags in raw_labels:
        existing = coord_to_idx.get(xyz_cm)
        is_fixed = bool(flags & 0x10) or bool(crs_proj)
        if existing is not None:
            if (flags & 0x10):
                station_fixed_list[existing] = True
            continue
        idx = len(station_names)
        coord_to_idx[xyz_cm] = idx
        station_names.append(st_name or f'S{idx + 1}')
        station_xyz_list.append((xyz_cm[0] * 0.01, xyz_cm[1] * 0.01, xyz_cm[2] * 0.01))
        parent_survey = st_name.rsplit('.', 1)[0] if '.' in st_name else title
        station_survey_list.append(intern_survey(parent_survey))
        station_fixed_list.append(is_fixed)

    def intern_coord(xyz_cm: tuple[int, int, int], s_idx: int) -> int:
        existing = coord_to_idx.get(xyz_cm)
        if existing is not None:
            return existing
        idx = len(station_names)
        coord_to_idx[xyz_cm] = idx
        station_names.append(f'anon_{idx + 1}')
        station_xyz_list.append((xyz_cm[0] * 0.01, xyz_cm[1] * 0.01, xyz_cm[2] * 0.01))
        station_survey_list.append(s_idx)
        station_fixed_list.append(bool(crs_proj))
        return idx

    segments: list[tuple[int, int]] = []
    seg_surveys: list[int] = []
    seg_splays: list[bool] = []
    seg_lruds: list[tuple[float, float, float, float]] = []
    total_len = 0.0
    for p0, p1, flags, sname, sdate in raw_legs:
        is_surface = bool(flags & 0x01)
        is_dup = bool(flags & 0x02)
        is_splay = bool(flags & 0x04)
        if is_surface:
            continue
        s_idx = intern_survey(sname, sdate)
        u = intern_coord(p0, s_idx)
        v = intern_coord(p1, s_idx)
        if u == v:
            continue
        dx = (p1[0] - p0[0]) * 0.01
        dy = (p1[1] - p0[1]) * 0.01
        dz = (p1[2] - p0[2]) * 0.01
        if not is_dup and not is_splay:
            total_len += math.sqrt(dx * dx + dy * dy + dz * dz)
        segments.append((u, v))
        seg_surveys.append(s_idx)
        seg_splays.append(is_splay)
        xs = xsects.get(station_names[u])
        if xs is not None:
            seg_lruds.append(tuple(np.nan if val is None else val for val in xs))
        else:
            seg_lruds.append((np.nan, np.nan, np.nan, np.nan))

    if not station_names:
        raise ValueError(f'No survey data found in {path.name}.')

    rms = math.sqrt(sum(e * e for e in traverse_errors) / len(traverse_errors)) if traverse_errors else 0.0
    max_err = max(traverse_errors) if traverse_errors else 0.0
    return SolvedCaveSurvey(
        source_path=path,
        name=title,
        crs_proj=crs_proj,
        datum=None,
        utm_zone=None,
        station_names=tuple(station_names),
        station_xyz_m=np.array(station_xyz_list, dtype=np.float64),
        station_survey=np.array(station_survey_list, dtype=np.int32),
        station_fixed=np.array(station_fixed_list, dtype=bool),
        segment_indices=np.array(segments, dtype=np.int32).reshape(-1, 2),
        segment_survey=np.array(seg_surveys, dtype=np.int32),
        segment_splay=np.array(seg_splays, dtype=bool),
        segment_lrud=np.array(seg_lruds, dtype=np.float32).reshape(-1, 4),
        segment_lrud_at_to=np.zeros(len(segments), dtype=bool),
        surveys=tuple(surveys),
        total_length_m=total_len,
        loop_count=len(traverse_errors),
        rms_residual_m=rms,
        max_residual_m=max_err,
    )


# ---------------------------------------------------------------------------
# 3. Therion .lox (binary Loch 3D model format)
# ---------------------------------------------------------------------------

def _find_sibling_3d_crs(lox_path: Path) -> str | None:
    """If a sibling .3d file exists in the same folder, borrow its CRS string."""
    if not lox_path.parent.is_dir():
        return None
    candidates = [lox_path.with_suffix('.3d')]
    for entry in sorted(lox_path.parent.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() == '.3d' and entry not in candidates:
            candidates.append(entry)
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            raw = cand.read_bytes()[:512]
            lines = raw.split(b'\n')
            if len(lines) >= 3 and lines[0].rstrip(b'\r') == b'Survex 3D Image File':
                meta = lines[2].split(b'\x00')
                if len(meta) >= 2 and meta[1].strip():
                    return _normalize_crs_string(meta[1].decode('utf-8', errors='replace'))
        except OSError:
            continue
    return None


def load_therion_lox(path: str | Path) -> SolvedCaveSurvey:
    """Load a Therion .lox binary 3D model (stations, shots, LRUDs, and 3D scrap meshes)."""
    path = Path(path).expanduser().resolve()
    data = path.read_bytes()
    off = 0
    n = len(data)

    survey_records: dict[int, tuple[str, str]] = {}  # id -> (name, title)
    station_id_to_idx: dict[int, int] = {}
    station_names: list[str] = []
    station_xyz: list[tuple[float, float, float]] = []
    station_survey_id: list[int] = []
    raw_shots: list[tuple[int, int, tuple[float, float, float, float], int, int]] = []
    scrap_tris: list[np.ndarray] = []

    while off + 16 <= n:
        chunk_type, rec_size, rec_count, data_size = struct.unpack_from('<IIII', data, off)
        rec_start = off + 16
        dat_start = rec_start + rec_size
        next_off = dat_start + data_size
        if next_off > n:
            break

        if chunk_type == 1 and rec_count > 0:  # SURVEY
            stride = rec_size // rec_count
            for i in range(rec_count):
                if stride < 24:
                    break
                sid, npos, nsize, _parent, tpos, tsize = struct.unpack_from('<6I', data, rec_start + i * stride)
                sname = data[dat_start + npos:dat_start + npos + nsize].split(b'\x00', 1)[0].decode('utf-8', errors='replace')
                stitle = data[dat_start + tpos:dat_start + tpos + tsize].split(b'\x00', 1)[0].decode('utf-8', errors='replace')
                survey_records[sid] = (sname, stitle)

        elif chunk_type == 2 and rec_count > 0:  # STATION
            stride = rec_size // rec_count
            for i in range(rec_count):
                if stride < 52:
                    break
                stid, sid, npos, nsize, _cpos, _csize, _flags, x, y, z = struct.unpack_from(
                    '<7I3d', data, rec_start + i * stride
                )
                sname = data[dat_start + npos:dat_start + npos + nsize].split(b'\x00', 1)[0].decode('utf-8', errors='replace')
                idx = len(station_names)
                station_id_to_idx[stid] = idx
                station_names.append(sname or f'S{stid}')
                station_xyz.append((x, y, z))
                station_survey_id.append(sid)

        elif chunk_type == 3 and rec_count > 0:  # SHOT
            stride = rec_size // rec_count
            for i in range(rec_count):
                if stride < 92:
                    break
                u_id, v_id = struct.unpack_from('<II', data, rec_start + i * stride)
                fl, fr, fu, fd, _tl, _tr, _tu, _td = struct.unpack_from('<8d', data, rec_start + i * stride + 8)
                flags, _sec_type, sid = struct.unpack_from('<3I', data, rec_start + i * stride + 72)
                raw_shots.append((u_id, v_id, (fl, fu, fd, fr), flags, sid))

        elif chunk_type == 4 and rec_count > 0:  # SCRAP (3D wall mesh)
            stride = rec_size // rec_count
            for i in range(rec_count):
                if stride < 32:
                    break
                _id, _sid, npts, ppos, psize, nfaces, fpos, fsize = struct.unpack_from(
                    '<8I', data, rec_start + i * stride
                )
                if npts > 0 and nfaces > 0 and psize >= npts * 24 and fsize >= nfaces * 12:
                    pts = np.frombuffer(data, dtype='<f8', count=npts * 3, offset=dat_start + ppos).reshape(npts, 3)
                    faces = np.frombuffer(data, dtype='<u4', count=nfaces * 3, offset=dat_start + fpos).reshape(nfaces, 3)
                    valid = np.all(faces < npts, axis=1)
                    if np.any(valid):
                        scrap_tris.append(pts[faces[valid]].reshape(-1, 3))

        off = next_off

    if not station_names:
        raise ValueError(f'No stations found in Therion .lox file {path.name}.')

    # Determine cave title from survey records.
    cave_title = path.stem
    for _sid, (sname, stitle) in survey_records.items():
        if stitle:
            cave_title = stitle
            break
        if sname:
            cave_title = sname

    survey_id_to_idx: dict[int, int] = {}
    surveys: list[CompassSurveyMeta] = []
    for sid, (sname, stitle) in sorted(survey_records.items()):
        survey_id_to_idx[sid] = len(surveys)
        surveys.append(CompassSurveyMeta(
            cave=cave_title, name=stitle or sname or f'Survey {sid}', date='', comment='', team='',
            declination=0.0, source_file=path.name,
        ))
    if not surveys:
        surveys.append(CompassSurveyMeta(
            cave=cave_title, name=cave_title, date='', comment='', team='', declination=0.0, source_file=path.name,
        ))

    segments: list[tuple[int, int]] = []
    seg_surveys: list[int] = []
    seg_splays: list[bool] = []
    seg_lrud: list[tuple[float, float, float, float]] = []
    total_len = 0.0
    for u_id, v_id, (fl, fu, fd, fr), flags, sid in raw_shots:
        u = station_id_to_idx.get(u_id)
        v = station_id_to_idx.get(v_id)
        if u is None or v is None or u == v:
            continue
        is_surface = bool(flags & 1)
        is_dup = bool(flags & 2)
        is_splay = bool(flags & 24)  # Therion uses bit 3 (8) or bit 4 (16) for splay/no-LRUD shots
        if is_surface:
            continue
        p0, p1 = station_xyz[u], station_xyz[v]
        if not is_dup and not is_splay:
            total_len += math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
        segments.append((u, v))
        seg_surveys.append(survey_id_to_idx.get(sid, 0))
        seg_splays.append(is_splay)
        seg_lrud.append(tuple(np.nan if val < 0 else val for val in (fl, fu, fd, fr)))

    crs_proj = _find_sibling_3d_crs(path)
    warnings: list[str] = []
    assumed_scene = False
    if crs_proj is None:
        assumed_scene = True
        warnings.append('No CRS stored in .lox; assuming active scene CRS (meters)')

    passage_mesh = np.concatenate(scrap_tris, axis=0) if scrap_tris else None
    return SolvedCaveSurvey(
        source_path=path,
        name=cave_title,
        crs_proj=crs_proj,
        datum=None,
        utm_zone=None,
        station_names=tuple(station_names),
        station_xyz_m=np.array(station_xyz, dtype=np.float64),
        station_survey=np.array([survey_id_to_idx.get(sid, 0) for sid in station_survey_id], dtype=np.int32),
        station_fixed=np.ones(len(station_names), dtype=bool),
        segment_indices=np.array(segments, dtype=np.int32).reshape(-1, 2),
        segment_survey=np.array(seg_surveys, dtype=np.int32),
        segment_splay=np.array(seg_splays, dtype=bool),
        segment_lrud=np.array(seg_lrud, dtype=np.float32).reshape(-1, 4),
        segment_lrud_at_to=np.zeros(len(segments), dtype=bool),
        surveys=tuple(surveys),
        total_length_m=total_len,
        loop_count=0,
        rms_residual_m=0.0,
        max_residual_m=0.0,
        warnings=tuple(warnings),
        passage_triangles_m=passage_mesh,
        assumed_scene_crs=assumed_scene,
    )


# ---------------------------------------------------------------------------
# 4. Walls (.wpj + .srv)
# ---------------------------------------------------------------------------

_WALLS_DATUMS = {
    'nad27 conus': 'North American 1927',
    'nad27': 'North American 1927',
    'nad83': 'North American 1983',
    'wgs 1984': 'WGS 1984',
    'wgs84': 'WGS 1984',
    'wgs 84': 'WGS 1984',
}

_WALLS_FEET_INCHES_RE = re.compile(r'^([+-]?)(\d*(?:\.\d+)?)i(\d+(?:\.\d+)?)$', re.IGNORECASE)
_WALLS_LRUD_RE = re.compile(r'<([^>]*)>')


def _parse_walls_length(token: str, default_feet: bool) -> float | None:
    tok = token.strip()
    if not tok or tok in ('-', '--', '*'):
        return None
    m = _WALLS_FEET_INCHES_RE.match(tok)
    if m:
        sign = -1.0 if m.group(1) == '-' else 1.0
        feet = float(m.group(2)) if m.group(2) else 0.0
        inches = float(m.group(3))
        return sign * (feet + inches / 12.0) * FEET_TO_METERS
    unit_scale = FEET_TO_METERS if default_feet else 1.0
    if tok[-1].lower() == 'f':
        unit_scale = FEET_TO_METERS
        tok = tok[:-1]
    elif tok[-1].lower() == 'm':
        unit_scale = 1.0
        tok = tok[:-1]
    try:
        return float(tok) * unit_scale
    except ValueError:
        return None


def _parse_walls_angle_pair(token: str, *, is_azimuth: bool, corr_f: float, corr_b: float,
                            corrected_backsight: bool) -> float | None:
    tok = token.strip()
    if not tok or tok in ('-', '--'):
        return None
    parts = tok.split('/', 1)
    front = None
    back = None
    if parts[0] and parts[0] not in ('-', '--'):
        try:
            front = float(parts[0]) + corr_f
        except ValueError:
            pass
    if len(parts) == 2 and parts[1] and parts[1] not in ('-', '--'):
        try:
            val = float(parts[1]) + corr_b
            if corrected_backsight:
                # Walls typeAB=C / typeVB=C: backsight already recorded in forward direction.
                back = (val + 180.0) % 360.0 if is_azimuth else -val
            else:
                back = val
        except ValueError:
            pass
    return _average_azimuth(front, back) if is_azimuth else _average_inclination(front, back)


def _apply_walls_prefix(station: str, prefix: str) -> str:
    if ':' in station:
        return station.lstrip(':')
    return f'{prefix}:{station}' if prefix else station


def _parse_walls_units(args: str, state: dict):
    for tok in args.split():
        low = tok.lower()
        if low in ('feet', 'f'):
            state['feet'] = True
        elif low in ('meters', 'm'):
            state['feet'] = False
        elif low.startswith('d=') or low.startswith('decl='):
            try:
                state['decl'] = float(tok.split('=', 1)[1].rstrip('dD'))
            except ValueError:
                pass
        elif low.startswith('inca='):
            try:
                state['inc_a'] = float(tok.split('=', 1)[1].rstrip('dD'))
            except ValueError:
                pass
        elif low.startswith('incv='):
            try:
                state['inc_v'] = float(tok.split('=', 1)[1].rstrip('dD'))
            except ValueError:
                pass
        elif low.startswith('incab='):
            try:
                state['inc_ab'] = float(tok.split('=', 1)[1].rstrip('dD'))
            except ValueError:
                pass
        elif low.startswith('incvb='):
            try:
                state['inc_vb'] = float(tok.split('=', 1)[1].rstrip('dD'))
            except ValueError:
                pass
        elif low.startswith('prefix='):
            state['prefix'] = tok.split('=', 1)[1]
        elif low.startswith('typeab='):
            state['type_ab_c'] = tok.split('=', 1)[1].lower().startswith('c')
        elif low.startswith('typevb='):
            state['type_vb_c'] = tok.split('=', 1)[1].lower().startswith('c')
        elif low == 'rect':
            state['rect'] = True
        elif low == 'ct=d':
            state['rect'] = False


def _parse_walls_srv(
    srv_path: Path,
    project: CompassProject,
    *,
    base_ref_xyz: tuple[float, float, float] | None,
    inherited_options: str = '',
    title: str = '',
):
    text = srv_path.read_text(encoding='latin-1')
    state = {
        'feet': False,
        'decl': 0.0,
        'inc_a': 0.0,
        'inc_v': 0.0,
        'inc_ab': 0.0,
        'inc_vb': 0.0,
        'prefix': '',
        'type_ab_c': False,
        'type_vb_c': False,
        'rect': False,
    }
    if inherited_options:
        _parse_walls_units(inherited_options, state)

    survey_date = ''
    survey_index = len(project.surveys)
    project.surveys.append(CompassSurveyMeta(
        cave=project.name,
        name=title or srv_path.stem,
        date='',
        comment='',
        team='',
        declination=state['decl'],
        source_file=srv_path.name,
    ))

    for raw_line in text.splitlines():
        line = raw_line.split(';', 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith('#units') or low.startswith('#u '):
            _parse_walls_units(line.split(None, 1)[1] if ' ' in line or '\t' in line else '', state)
            continue
        if low.startswith('#date'):
            parts = line.split(None, 1)
            if len(parts) == 2:
                survey_date = parts[1].strip()
                meta = project.surveys[survey_index]
                project.surveys[survey_index] = CompassSurveyMeta(
                    cave=meta.cave, name=meta.name, date=survey_date, comment=meta.comment,
                    team=meta.team, declination=state['decl'], source_file=meta.source_file,
                )
            continue
        if low.startswith('#prefix'):
            parts = line.split(None, 1)
            state['prefix'] = parts[1].strip() if len(parts) == 2 else ''
            continue
        if low.startswith('#fix'):
            tokens = line.split()
            if len(tokens) >= 5:
                st = _apply_walls_prefix(tokens[1], state['prefix'])
                e = _parse_walls_length(tokens[2], state['feet'])
                n_val = _parse_walls_length(tokens[3], state['feet'])
                z = _parse_walls_length(tokens[4], state['feet'])
                if e is not None and n_val is not None and z is not None:
                    # Walls entrance-relative #fix coordinates are offsets from .REF UTM when small.
                    if base_ref_xyz is not None and abs(e) < 50000.0 and abs(n_val) < 50000.0:
                        e += base_ref_xyz[0]
                        n_val += base_ref_xyz[1]
                        z += base_ref_xyz[2]
                    project.fixed_stations[st] = (e, n_val, z)
            continue
        if line.startswith('#'):
            continue

        # Strip optional inline #seg / #flag directives and extract <L,R,U,D>
        lrud = [None, None, None, None]  # L, U, D, R
        m_lrud = _WALLS_LRUD_RE.search(line)
        if m_lrud:
            vals = [v.strip() for v in m_lrud.group(1).replace(',', ' ').split()]
            if len(vals) >= 4:
                l_v = _parse_walls_length(vals[0], state['feet'])
                r_v = _parse_walls_length(vals[1], state['feet'])
                u_v = _parse_walls_length(vals[2], state['feet'])
                d_v = _parse_walls_length(vals[3], state['feet'])
                lrud = [l_v, u_v, d_v, r_v]
            line = (line[:m_lrud.start()] + ' ' + line[m_lrud.end():]).strip()

        hash_pos = line.find('#')
        if hash_pos >= 0:
            line = line[:hash_pos].strip()

        tokens = line.split()
        if len(tokens) < 4:
            continue
        from_st = _apply_walls_prefix(tokens[0], state['prefix'])
        to_st = _apply_walls_prefix(tokens[1], state['prefix'])
        if from_st in ('-', '--') or to_st in ('-', '--'):
            continue

        dist_m = _parse_walls_length(tokens[2], state['feet'])
        if dist_m is None or dist_m < 0:
            continue
        az = _parse_walls_angle_pair(
            tokens[3], is_azimuth=True, corr_f=state['inc_a'], corr_b=state['inc_ab'],
            corrected_backsight=state['type_ab_c'],
        )
        inc = 0.0
        if len(tokens) >= 5:
            parsed_inc = _parse_walls_angle_pair(
                tokens[4], is_azimuth=False, corr_f=state['inc_v'], corr_b=state['inc_vb'],
                corrected_backsight=state['type_vb_c'],
            )
            if parsed_inc is not None:
                inc = parsed_inc
        if az is None:
            az = 0.0
        grid_az = (az + state['decl'] - project.convergence_deg) % 360.0

        project.shots.append(CompassShot(
            from_station=from_st,
            to_station=to_st,
            length_m=dist_m,
            azimuth_deg=grid_az,
            inclination_deg=inc,
            left_m=lrud[0],
            up_m=lrud[1],
            down_m=lrud[2],
            right_m=lrud[3],
            flags='',
            comment='',
            survey_index=survey_index,
        ))


def wpj_referenced_files(wpj_path: str | Path) -> list[Path]:
    """Return resolved paths of active .srv files referenced by a Walls .wpj project."""
    wpj_path = Path(wpj_path).expanduser().resolve()
    text = wpj_path.read_text(encoding='latin-1')
    found: list[Path] = []
    seen: set[Path] = set()
    cur_kind = None
    cur_name = None
    cur_status = 0

    def flush():
        if cur_kind == 'SURVEY' and cur_name and not (cur_status & 2):
            cand = cur_name if cur_name.lower().endswith('.srv') else f'{cur_name}.srv'
            resolved = _resolve_case_insensitive(wpj_path.parent, cand)
            if resolved is not None and resolved not in seen:
                seen.add(resolved)
                found.append(resolved)

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(';'):
            continue
        parts = line.split(None, 1)
        cmd = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else ''
        if cmd in ('.BOOK', '.SURVEY', '.ENDBOOK'):
            flush()
            cur_kind = cmd[1:]
            cur_name = None
            cur_status = 0
        elif cmd == '.NAME':
            cur_name = arg
        elif cmd == '.STATUS':
            try:
                cur_status = int(arg)
            except ValueError:
                pass
    flush()
    return found


def load_walls_survey(path: str | Path) -> SolvedCaveSurvey:
    """Load and solve a Walls .wpj project or standalone .srv survey file."""
    path = Path(path).expanduser().resolve()
    project = CompassProject(source_path=path, name=path.stem)

    if path.suffix.lower() == '.srv':
        _parse_walls_srv(path, project, base_ref_xyz=None)
        return solve_compass_project(project)

    text = path.read_text(encoding='latin-1')
    base_ref_xyz: tuple[float, float, float] | None = None
    options_stack: list[str] = []
    items: list[tuple[str, str, int, str]] = []  # (title, name, status, options)
    cur_kind = None
    cur_title = ''
    cur_name = ''
    cur_status = 0
    cur_opts = ''

    def flush_item():
        if cur_kind == 'SURVEY' and cur_name:
            merged_opts = ' '.join(o for o in (*options_stack, cur_opts) if o)
            items.append((cur_title, cur_name, cur_status, merged_opts))
        elif cur_kind == 'BOOK':
            options_stack.append(cur_opts)

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(';'):
            continue
        parts = line.split(None, 1)
        cmd = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else ''
        if cmd == '.BOOK':
            flush_item()
            if not project.name or project.name == path.stem:
                project.name = arg or path.stem
            cur_kind = 'BOOK'
            cur_title = arg
            cur_name = ''
            cur_status = 0
            cur_opts = ''
        elif cmd == '.SURVEY':
            flush_item()
            cur_kind = 'SURVEY'
            cur_title = arg
            cur_name = ''
            cur_status = 0
            cur_opts = ''
        elif cmd == '.ENDBOOK':
            flush_item()
            cur_kind = None
            if options_stack:
                options_stack.pop()
        elif cmd == '.NAME':
            cur_name = arg
        elif cmd == '.STATUS':
            try:
                cur_status = int(arg)
            except ValueError:
                pass
        elif cmd == '.OPTIONS':
            cur_opts = f'{cur_opts} {arg}'.strip()
        elif cmd == '.REF':
            # .REF Northing Easting Zone Convergence Elev Flags ... "Datum"
            m_quote = re.search(r'"([^"]+)"', arg)
            datum_raw = m_quote.group(1).strip().lower() if m_quote else ''
            project.datum = _WALLS_DATUMS.get(datum_raw, m_quote.group(1) if m_quote else 'WGS 1984')
            nums = arg[:m_quote.start()].split() if m_quote else arg.split()
            if len(nums) >= 5:
                try:
                    northing = float(nums[0])
                    easting = float(nums[1])
                    zone = int(float(nums[2]))
                    conv = float(nums[3])
                    elev = float(nums[4])
                    project.utm_zone = zone
                    project.convergence_deg = conv
                    base_ref_xyz = (easting, northing, elev)
                except ValueError:
                    pass
    flush_item()

    for title, name, status, opts in items:
        if status & 2:  # Detached / excluded in Walls project tree
            continue
        cand = name if name.lower().endswith('.srv') else f'{name}.srv'
        if not cand.lower().endswith('.srv'):
            continue
        srv_path = _resolve_case_insensitive(path.parent, cand)
        if srv_path is None:
            continue
        _parse_walls_srv(srv_path, project, base_ref_xyz=base_ref_xyz, inherited_options=opts, title=title)

    return solve_compass_project(project)


# ---------------------------------------------------------------------------
# Unified loader, passage-mesh builder, and project-folder persistence
# ---------------------------------------------------------------------------

def load_cave_survey(path: str | Path) -> SolvedCaveSurvey:
    """Load any supported cave survey format (.mak, .dat, .plt, .3d, .lox, .wpj, .srv, .kml, .kmz, .geojson)."""
    path = Path(path).expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix in ('.mak', '.dat', '.plt'):
        return load_compass_survey(path)
    if suffix in ('.kml', '.kmz'):
        return load_kml_survey(path)
    if suffix == '.geojson':
        return load_geojson_survey(path)
    if suffix == '.3d':
        return load_survex_3d(path)
    if suffix == '.lox':
        return load_therion_lox(path)
    if suffix in ('.wpj', '.srv'):
        return load_walls_survey(path)
    raise ValueError(f'Unsupported cave survey format: {path.suffix}')


def build_cave_passage_vertices(
    survey: SolvedCaveSurvey,
    scene_xyz: np.ndarray,
    *,
    scene_origin: np.ndarray | None = None,
    scene_srs: dict | None = None,
    unit_scale: float = 1.0,
) -> np.ndarray:
    """Build 3D passage wall triangles from pre-built .lox scraps or LRUD dimensions."""
    if survey.passage_triangles_m is not None and len(survey.passage_triangles_m) >= 3:
        tris_m = survey.passage_triangles_m
        # Transform triangle vertices into scene coordinates using the same CRS/origin as stations.
        if scene_origin is None or scene_srs is None:
            center = 0.5 * (survey.station_xyz_m.min(axis=0) + survey.station_xyz_m.max(axis=0))
            pts_scene = (tris_m - center).astype(np.float32)
        else:
            origin = np.asarray(scene_origin, dtype=np.float64)
            z_scale = _vertical_scale_from_meters(scene_srs)
            src_crs = _normalize_crs_string(survey.crs_proj)
            target_horizontal = scene_srs.get('horizontal')
            if src_crs and target_horizontal and not survey.assumed_scene_crs:
                # Apply local offset from exact station projection so large scrap meshes transform instantly.
                proj_st = transform_xy(survey.station_xyz_m[:1, :2], src_crs, target_horizontal)
                if proj_st is not None:
                    delta_xy = proj_st[0] - survey.station_xyz_m[0, :2] * z_scale
                    pts_scene = np.empty_like(tris_m, dtype=np.float32)
                    pts_scene[:, :2] = (tris_m[:, :2] * z_scale + delta_xy - origin[:2]).astype(np.float32)
                    pts_scene[:, 2] = (tris_m[:, 2] * z_scale - origin[2]).astype(np.float32)
                else:
                    pts_scene = ((tris_m * z_scale) - origin).astype(np.float32)
            else:
                pts_scene = np.empty_like(tris_m, dtype=np.float32)
                pts_scene[:, :2] = (tris_m[:, :2] * z_scale - origin[:2]).astype(np.float32)
                pts_scene[:, 2] = (tris_m[:, 2] * z_scale - origin[2]).astype(np.float32)
        rgba = elevation_color_rgba(pts_scene[:, 2])
        rgba[:, 3] = 200
        verts = np.empty(len(pts_scene), dtype=CAVE_LINE_VERTEX)
        verts['xyz'] = pts_scene
        verts['color'] = rgba
        return verts
    return build_passage_vertices(survey, scene_xyz, unit_scale=unit_scale)


def copy_cave_survey_to_folder(source_path: str | Path, project_folder: str | Path) -> Path:
    """Copy any supported cave survey (and referenced files for .mak / .wpj) into project_folder/cave_surveys."""
    source = Path(source_path).expanduser().resolve()
    suffix = source.suffix.lower()
    if suffix in ('.mak', '.dat', '.plt'):
        return _copy_compass_to_folder(source, project_folder)

    cave_dir = project_cave_dir(project_folder)
    cave_dir.mkdir(parents=True, exist_ok=True)
    if source.parent == cave_dir:
        return source
    dest = cave_dir / source.name
    shutil.copy2(source, dest)
    if suffix == '.wpj':
        for ref in wpj_referenced_files(source):
            ref_dest = cave_dir / ref.name
            if ref != ref_dest:
                shutil.copy2(ref, ref_dest)
    return dest


def discover_all_project_surveys(project_folder: str | Path) -> list[Path]:
    """Discover all supported cave surveys in project_folder/cave_surveys."""
    cave_dir = project_cave_dir(project_folder)
    if not cave_dir.is_dir():
        return []
    files = sorted(
        (entry.resolve() for entry in cave_dir.iterdir()
         if entry.is_file() and entry.suffix.lower() in (ALL_CAVE_EXTENSIONS - {'.json'})),
        key=lambda p: p.name.lower(),
    )
    project_files = [p for p in files if p.suffix.lower() in ('.mak', '.wpj')]
    referenced: set[Path] = set()
    for proj in project_files:
        try:
            if proj.suffix.lower() == '.mak':
                referenced.update(mak_referenced_files(proj))
            elif proj.suffix.lower() == '.wpj':
                referenced.update(wpj_referenced_files(proj))
        except OSError:
            continue
    others = [p for p in files if p.suffix.lower() not in ('.mak', '.wpj') and p not in referenced]
    return project_files + others


def remove_cave_survey_from_folder(survey_path: str | Path, project_folder: str | Path) -> list[Path]:
    """Delete a cave survey (and orphaned .dat/.srv files) if inside project_folder/cave_surveys."""
    target = Path(survey_path).expanduser().resolve()
    if target.suffix.lower() in ('.mak', '.dat', '.plt'):
        return _remove_compass_from_folder(target, project_folder)

    cave_dir = project_cave_dir(project_folder)
    if target.parent != cave_dir or not target.exists():
        return []
    to_delete: list[Path] = [target]
    if target.suffix.lower() == '.wpj':
        try:
            my_refs = set(wpj_referenced_files(target))
        except OSError:
            my_refs = set()
        other_refs: set[Path] = set()
        for entry in cave_dir.iterdir():
            resolved = entry.resolve()
            if resolved != target and resolved.is_file() and resolved.suffix.lower() == '.wpj':
                try:
                    other_refs.update(wpj_referenced_files(resolved))
                except OSError:
                    continue
        for orphan in sorted(my_refs - other_refs):
            if orphan.parent == cave_dir and orphan.is_file():
                to_delete.append(orphan)
    deleted: list[Path] = []
    for p in to_delete:
        try:
            p.unlink()
            deleted.append(p)
        except OSError:
            continue
    return deleted
