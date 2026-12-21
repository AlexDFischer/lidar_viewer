"""Parse COMPASS cave survey files (.mak, .dat, .plt), close loops, and project to YALE scenes."""
from __future__ import annotations

import ctypes as C
from ctypes.util import find_library
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

FEET_TO_METERS = 0.3048
US_SURVEY_FOOT_TO_METERS = 1200.0 / 3937.0
MISSING_SHOT_THRESHOLD = -900.0

CAVE_EXTENSIONS = frozenset({'.mak', '.dat', '.plt'})
CAVE_SURVEYS_DIRNAME = 'cave_surveys'

CAVE_LINE_VERTEX = np.dtype([
    ('xyz', np.float32, 3),
    ('color', np.uint8, 4),
])

# Datum names commonly emitted by COMPASS mapped to PROJ datum/ellipsoid tokens.
_COMPASS_DATUMS = {
    'north american 1983': ('NAD83', 26900),
    'nad83': ('NAD83', 26900),
    'nad 83': ('NAD83', 26900),
    'wgs 1984': ('WGS84', 32600),
    'wgs84': ('WGS84', 32600),
    'wgs 84': ('WGS84', 32600),
    'north american 1927': ('NAD27', 26700),
    'nad27': ('NAD27', 26700),
    'nad 27': ('NAD27', 26700),
    'european 1950': ('ED50', None),
    'european 1979': ('ED50', None),
    'geodetic 1949': ('NZGD49', 27200),
}

_SURVEY_DATE_RE = re.compile(
    r'SURVEY\s+DATE:\s*(\d+)\s+(\d+)\s+(\d+)(?:\s+COMMENT:(.*))?',
    re.IGNORECASE,
)
_DECLINATION_RE = re.compile(r'DECLINATION:\s*([+-]?\d+(?:\.\d+)?)', re.IGNORECASE)
_FORMAT_RE = re.compile(r'FORMAT:\s*([A-Za-z]+)', re.IGNORECASE)
_CORR1_RE = re.compile(
    r'CORRECTIONS:\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_CORR2_RE = re.compile(
    r'CORRECTIONS2:\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_FLAG_RE = re.compile(r'#\|([^#]*)#')
_FIXED_STATION_RE = re.compile(
    r'^\s*([^\[\],;]+?)\s*\[\s*([mfMF])[\s,]+([+-]?\d+(?:\.\d+)?)[\s,]+([+-]?\d+(?:\.\d+)?)[\s,]+([+-]?\d+(?:\.\d+)?)\s*\]\s*$'
)


@dataclass(frozen=True)
class CompassShot:
    from_station: str
    to_station: str
    length_m: float
    azimuth_deg: float  # Grid/true azimuth after declination & convergence
    inclination_deg: float
    left_m: float | None
    up_m: float | None
    down_m: float | None
    right_m: float | None
    flags: str
    comment: str
    survey_index: int
    lrud_at_to: bool = False

    @property
    def excluded(self) -> bool:
        return 'X' in self.flags

    @property
    def excluded_from_plot(self) -> bool:
        return 'X' in self.flags or 'P' in self.flags

    @property
    def excluded_from_length(self) -> bool:
        return 'X' in self.flags or 'L' in self.flags

    @property
    def fixed_in_closure(self) -> bool:
        return 'C' in self.flags

    @property
    def is_splay(self) -> bool:
        return 'S' in self.flags

    def vector_m(self) -> tuple[float, float, float]:
        az = math.radians(self.azimuth_deg)
        inc = math.radians(self.inclination_deg)
        horiz = self.length_m * math.cos(inc)
        return (
            horiz * math.sin(az),
            horiz * math.cos(az),
            self.length_m * math.sin(inc),
        )


@dataclass(frozen=True)
class CompassSurveyMeta:
    cave: str
    name: str
    date: str
    comment: str
    team: str
    declination: float
    source_file: str


@dataclass
class CompassProject:
    source_path: Path
    name: str
    datum: str | None = None
    utm_zone: int | None = None
    convergence_deg: float = 0.0
    fixed_stations: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    surveys: list[CompassSurveyMeta] = field(default_factory=list)
    shots: list[CompassShot] = field(default_factory=list)
    # Pre-solved station positions (used by .plt files)
    presolved_stations: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SolvedCaveSurvey:
    """Solved cave survey in its native projected coordinates (meters, East/North/Elev)."""
    source_path: Path
    name: str
    crs_proj: str | None
    datum: str | None
    utm_zone: int | None
    station_names: tuple[str, ...]
    station_xyz_m: np.ndarray  # (N, 3) float64 in native CRS meters (East, North, Elev)
    station_survey: np.ndarray  # (N,) int32 index into surveys
    station_fixed: np.ndarray  # (N,) bool
    segment_indices: np.ndarray  # (M, 2) int32 pairs into station_names
    segment_survey: np.ndarray  # (M,) int32 index into surveys
    segment_splay: np.ndarray  # (M,) bool
    segment_lrud: np.ndarray  # (M, 4) float32 (L, U, D, R in meters; NaN if missing)
    segment_lrud_at_to: np.ndarray  # (M,) bool
    surveys: tuple[CompassSurveyMeta, ...]
    total_length_m: float
    loop_count: int
    rms_residual_m: float
    max_residual_m: float
    warnings: tuple[str, ...] = ()
    passage_triangles_m: np.ndarray | None = None  # Optional (K, 3) float64 pre-built 3D wall mesh vertices
    assumed_scene_crs: bool = False  # True for formats like .lox that store projected meters without CRS metadata

    @property
    def georeferenced(self) -> bool:
        return (self.crs_proj is not None and bool(np.any(self.station_fixed))) or self.assumed_scene_crs


def is_cave_survey_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in CAVE_EXTENSIONS


def compass_crs_string(datum: str | None, utm_zone: int | None) -> str | None:
    """Return a PROJ/EPSG CRS string for a COMPASS datum and UTM zone."""
    if utm_zone is None or utm_zone == 0:
        return None
    south = utm_zone < 0
    zone = abs(int(utm_zone))
    if not (1 <= zone <= 60):
        return None
    key = (datum or 'WGS 1984').strip().lower()
    proj_datum, epsg_base = _COMPASS_DATUMS.get(key, ('WGS84', 32600))
    if epsg_base is not None:
        if proj_datum == 'WGS84':
            return f'EPSG:{(32700 if south else 32600) + zone}'
        if proj_datum == 'NZGD49':
            return f'EPSG:{epsg_base + zone}'
        if not south:
            return f'EPSG:{epsg_base + zone}'
    south_flag = ' +south' if south else ''
    return f'+proj=utm +zone={zone}{south_flag} +datum={proj_datum} +units=m +no_defs'


def _average_azimuth(front_deg: float | None, back_deg: float | None) -> float | None:
    if front_deg is None and back_deg is None:
        return None
    if front_deg is None:
        return (back_deg + 180.0) % 360.0
    if back_deg is None:
        return front_deg % 360.0
    f_rad = math.radians(front_deg)
    b_rad = math.radians(back_deg + 180.0)
    x = math.sin(f_rad) + math.sin(b_rad)
    y = math.cos(f_rad) + math.cos(b_rad)
    if x == 0.0 and y == 0.0:
        return front_deg % 360.0
    return math.degrees(math.atan2(x, y)) % 360.0


def _average_inclination(front_deg: float | None, back_deg: float | None) -> float | None:
    if front_deg is None and back_deg is None:
        return None
    if front_deg is None:
        return -back_deg
    if back_deg is None:
        return front_deg
    return 0.5 * (front_deg - back_deg)


def _parse_lrud(value: float) -> float | None:
    return None if value < 0.0 else value * FEET_TO_METERS


def _valid_angle(value: float) -> float | None:
    return None if value <= MISSING_SHOT_THRESHOLD else value


def _format_flags(fmt: str, header_line: str) -> tuple[bool, bool]:
    """Return (has_backsights, lrud_at_to) from a COMPASS FORMAT string and column header."""
    upper = fmt.upper()
    hdr = header_line.upper()
    has_backsights = any(tok in hdr for tok in ('AZM2', 'INC2', 'BACKBEARING', 'BACKINC'))
    lrud_at_to = False
    if len(upper) >= 15:
        has_backsights = has_backsights or upper[13] in ('B', 'C')
        lrud_at_to = upper[14] == 'T'
    elif len(upper) >= 12:
        if upper[11] in ('B', 'C'):
            has_backsights = True
        if len(upper) >= 13 and upper[12] == 'T':
            lrud_at_to = True
    return has_backsights, lrud_at_to


def parse_dat_text(
    text: str,
    source_name: str,
    *,
    convergence_deg: float = 0.0,
    survey_offset: int = 0,
) -> tuple[list[CompassSurveyMeta], list[CompassShot]]:
    """Parse the text of a COMPASS .dat file into survey metadata and shots."""
    surveys: list[CompassSurveyMeta] = []
    shots: list[CompassShot] = []

    blocks = text.split('\x0c')
    for block in blocks:
        raw_lines = [line.rstrip('\r\n') for line in block.splitlines()]
        # Trim leading/trailing blank lines.
        while raw_lines and not raw_lines[0].strip():
            raw_lines.pop(0)
        while raw_lines and not raw_lines[-1].strip():
            raw_lines.pop()
        if len(raw_lines) < 5:
            continue

        cave = raw_lines[0].strip()
        survey_name = ''
        survey_date = ''
        survey_comment = ''
        survey_team = ''
        declination = 0.0
        fmt = ''
        corr1 = (0.0, 0.0, 0.0)  # bearing, inc, length (ft)
        corr2 = (0.0, 0.0)  # azm2, inc2
        has_corr2 = False
        header_line = ''
        data_start = None

        i = 1
        while i < len(raw_lines):
            line = raw_lines[i]
            stripped = line.strip()
            upper = stripped.upper()
            if upper.startswith('SURVEY NAME:'):
                survey_name = stripped.split(':', 1)[1].strip()
            elif upper.startswith('SURVEY DATE:'):
                match = _SURVEY_DATE_RE.match(stripped)
                if match:
                    m, d, y = match.group(1), match.group(2), match.group(3)
                    survey_date = f'{y}-{int(m):02d}-{int(d):02d}'
                    survey_comment = (match.group(4) or '').strip()
            elif upper.startswith('SURVEY TEAM:'):
                if i + 1 < len(raw_lines):
                    nxt = raw_lines[i + 1].strip()
                    if not nxt.upper().startswith(('DECLINATION:', 'SURVEY ')):
                        survey_team = nxt
                        i += 1
            elif upper.startswith('DECLINATION:'):
                m_decl = _DECLINATION_RE.search(stripped)
                if m_decl:
                    declination = float(m_decl.group(1))
                m_fmt = _FORMAT_RE.search(stripped)
                if m_fmt:
                    fmt = m_fmt.group(1)
                m_c1 = _CORR1_RE.search(stripped)
                if m_c1:
                    corr1 = tuple(float(m_c1.group(k)) for k in (1, 2, 3))
                m_c2 = _CORR2_RE.search(stripped)
                if m_c2:
                    corr2 = tuple(float(m_c2.group(k)) for k in (1, 2))
                    has_corr2 = True
            elif 'FROM' in upper and 'LENGTH' in upper and ('BEARING' in upper or 'AZM' in upper):
                header_line = stripped
                data_start = i + 1
                break
            i += 1

        if data_start is None:
            continue

        survey_index = survey_offset + len(surveys)
        surveys.append(CompassSurveyMeta(
            cave=cave,
            name=survey_name or f'Survey {survey_index + 1}',
            date=survey_date,
            comment=survey_comment,
            team=survey_team,
            declination=declination,
            source_file=source_name,
        ))
        has_backsights, lrud_at_to = _format_flags(fmt, header_line)
        min_numeric = 9 if has_backsights else 7

        for line in raw_lines[data_start:]:
            stripped = line.strip()
            if not stripped:
                continue
            flags = ''
            comment = ''
            flag_match = _FLAG_RE.search(stripped)
            if flag_match:
                flags = flag_match.group(1).strip().upper()
                comment = stripped[flag_match.end():].strip()
                numeric_part = stripped[:flag_match.start()].strip()
            else:
                numeric_part = stripped

            tokens = numeric_part.split()
            if len(tokens) < 2 + min_numeric:
                continue
            from_st, to_st = tokens[0], tokens[1]
            try:
                values = [float(tok) for tok in tokens[2:2 + min_numeric]]
            except ValueError:
                continue
            if not flag_match and len(tokens) > 2 + min_numeric:
                comment = ' '.join(tokens[2 + min_numeric:])

            length_ft = values[0]
            if length_ft <= MISSING_SHOT_THRESHOLD:
                continue
            length_m = max(0.0, (length_ft + corr1[2]) * FEET_TO_METERS)

            front_az = _valid_angle(values[1])
            front_inc = _valid_angle(values[2])
            if front_az is not None:
                front_az += corr1[0]
            if front_inc is not None:
                front_inc += corr1[1]

            back_az = None
            back_inc = None
            if has_backsights:
                back_az = _valid_angle(values[7])
                back_inc = _valid_angle(values[8])
                back_corr = corr2 if has_corr2 else (corr1[0], corr1[1])
                if back_az is not None:
                    back_az += back_corr[0]
                if back_inc is not None:
                    back_inc += back_corr[1]

            az = _average_azimuth(front_az, back_az)
            inc = _average_inclination(front_inc, back_inc)
            if az is None:
                az = 0.0
            if inc is None:
                inc = 0.0
            grid_az = (az + declination - convergence_deg) % 360.0

            shots.append(CompassShot(
                from_station=from_st,
                to_station=to_st,
                length_m=length_m,
                azimuth_deg=grid_az,
                inclination_deg=inc,
                left_m=_parse_lrud(values[3]),
                up_m=_parse_lrud(values[4]),
                down_m=_parse_lrud(values[5]),
                right_m=_parse_lrud(values[6]),
                flags=flags,
                comment=comment,
                survey_index=survey_index,
                lrud_at_to=lrud_at_to,
            ))

    return surveys, shots


def _resolve_case_insensitive(directory: Path, filename: str) -> Path | None:
    """Resolve a relative filename in directory, returning the actual on-disk casing."""
    clean = filename.replace('\\', '/').strip()
    direct = directory / clean
    parent = direct.parent
    target_name = direct.name
    target_lower = target_name.lower()
    if parent.is_dir():
        fallback = None
        for entry in parent.iterdir():
            if entry.name == target_name and entry.is_file():
                return entry
            if fallback is None and entry.name.lower() == target_lower and entry.is_file():
                fallback = entry
        return fallback
    return None


def mak_referenced_files(mak_path: str | Path) -> list[Path]:
    """Return resolved paths of existing .dat files referenced by a COMPASS .mak file."""
    mak_path = Path(mak_path).expanduser().resolve()
    text = mak_path.read_text(encoding='latin-1')
    cleaned_lines = [
        line.strip() for line in text.splitlines()
        if line.strip() and not line.strip().startswith('/')
    ]
    body = '\n'.join(cleaned_lines)
    found: list[Path] = []
    seen: set[Path] = set()
    for raw_stmt in body.split(';'):
        stmt = raw_stmt.strip()
        if not stmt or stmt[0] != '#':
            continue
        entries = _split_mak_file_statement(stmt[1:].strip())
        if not entries:
            continue
        resolved = _resolve_case_insensitive(mak_path.parent, entries[0].strip())
        if resolved is not None and resolved not in seen:
            seen.add(resolved)
            found.append(resolved)
    return found


def find_referencing_mak(dat_path: str | Path) -> Path | None:
    """Return a .mak file in the same directory that references `dat_path`, if any."""
    target = Path(dat_path).expanduser().resolve()
    if target.suffix.lower() != '.dat' or not target.parent.is_dir():
        return None
    for entry in sorted(target.parent.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() == '.mak':
            try:
                if target in mak_referenced_files(entry):
                    return entry.resolve()
            except OSError:
                continue
    return None


def project_cave_dir(project_folder: str | Path) -> Path:
    return Path(project_folder).expanduser().resolve() / CAVE_SURVEYS_DIRNAME


def copy_survey_to_folder(source_path: str | Path, project_folder: str | Path) -> Path:
    """Copy a COMPASS survey (and any .dat files referenced by a .mak) into project_folder/cave_surveys."""
    source = Path(source_path).expanduser().resolve()
    cave_dir = project_cave_dir(project_folder)
    cave_dir.mkdir(parents=True, exist_ok=True)

    # Already stored in this project's cave_surveys folder?
    if source.parent == cave_dir:
        return source

    dest = cave_dir / source.name
    shutil.copy2(source, dest)
    if source.suffix.lower() == '.mak':
        for ref in mak_referenced_files(source):
            ref_dest = cave_dir / ref.name
            if ref != ref_dest:
                shutil.copy2(ref, ref_dest)
    return dest


def discover_project_surveys(project_folder: str | Path) -> list[Path]:
    """Discover COMPASS surveys stored in project_folder/cave_surveys.

    Prefers .mak files over .dat files referenced by them, and includes standalone .dat/.plt files.
    """
    cave_dir = project_cave_dir(project_folder)
    if not cave_dir.is_dir():
        return []
    files = sorted(
        (entry.resolve() for entry in cave_dir.iterdir()
         if entry.is_file() and entry.suffix.lower() in CAVE_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )
    mak_files = [p for p in files if p.suffix.lower() == '.mak']
    referenced: set[Path] = set()
    for mak in mak_files:
        try:
            referenced.update(mak_referenced_files(mak))
        except OSError:
            continue
    others = [p for p in files if p.suffix.lower() != '.mak' and p not in referenced]
    return mak_files + others


def remove_survey_from_folder(survey_path: str | Path, project_folder: str | Path) -> list[Path]:
    """Delete a survey (and orphaned .dat files of a .mak) if it lives inside project_folder/cave_surveys."""
    target = Path(survey_path).expanduser().resolve()
    cave_dir = project_cave_dir(project_folder)
    if target.parent != cave_dir or not target.exists():
        return []

    to_delete: list[Path] = [target]
    if target.suffix.lower() == '.mak':
        try:
            my_refs = set(mak_referenced_files(target))
        except OSError:
            my_refs = set()
        other_refs: set[Path] = set()
        for entry in cave_dir.iterdir():
            resolved = entry.resolve()
            if resolved != target and resolved.is_file() and resolved.suffix.lower() == '.mak':
                try:
                    other_refs.update(mak_referenced_files(resolved))
                except OSError:
                    continue
        for orphan in sorted(my_refs - other_refs):
            if orphan.parent == cave_dir and orphan.is_file():
                to_delete.append(orphan)

    deleted: list[Path] = []
    for path in to_delete:
        try:
            path.unlink()
            deleted.append(path)
        except OSError:
            continue
    return deleted


def parse_mak_file(path: Path) -> CompassProject:
    """Parse a COMPASS .mak project file and all referenced .dat files."""
    path = Path(path)
    text = path.read_text(encoding='latin-1')
    project = CompassProject(source_path=path, name=path.stem)

    # Strip comment lines starting with '/' and join statements terminated by ';'.
    cleaned_lines = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith('/'):
            continue
        cleaned_lines.append(stripped)
    body = '\n'.join(cleaned_lines)

    for raw_stmt in body.split(';'):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        prefix = stmt[0]
        payload = stmt[1:].strip()
        if prefix == '@':
            parts = [p.strip() for p in payload.split(',')]
            if len(parts) >= 4:
                try:
                    zone = int(float(parts[3]))
                    if zone != 0:
                        project.utm_zone = zone
                except ValueError:
                    pass
            if len(parts) >= 5:
                try:
                    project.convergence_deg = float(parts[4])
                except ValueError:
                    pass
        elif prefix == '&':
            if payload:
                project.datum = payload
        elif prefix == '$':
            try:
                project.utm_zone = int(float(payload))
            except ValueError:
                pass
        elif prefix == '*':
            try:
                project.convergence_deg = float(payload)
            except ValueError:
                pass
        elif prefix in ('!', '[', ']'):
            # Project flags (e.g., !GEvotScxpl;) and folder grouping ([folder; / ];).
            continue
        elif prefix == '#':
            # File entry: #filename.dat, ST1[m,E,N,Z], ST2[f,E,N,Z]
            # Split carefully because brackets contain commas.
            entries = _split_mak_file_statement(payload)
            if not entries:
                continue
            dat_name = entries[0].strip()
            for st_entry in entries[1:]:
                match = _FIXED_STATION_RE.match(st_entry)
                if not match:
                    continue
                st_name = match.group(1).strip()
                unit = match.group(2).lower()
                scale = FEET_TO_METERS if unit == 'f' else 1.0
                easting = float(match.group(3)) * scale
                northing = float(match.group(4)) * scale
                elev = float(match.group(5)) * scale
                project.fixed_stations[st_name] = (easting, northing, elev)

            dat_path = _resolve_case_insensitive(path.parent, dat_name)
            if dat_path is None:
                project.warnings.append(f'Referenced data file not found: {dat_name}')
                continue
            dat_text = dat_path.read_text(encoding='latin-1')
            new_surveys, new_shots = parse_dat_text(
                dat_text,
                dat_path.name,
                convergence_deg=project.convergence_deg,
                survey_offset=len(project.surveys),
            )
            project.surveys.extend(new_surveys)
            project.shots.extend(new_shots)

    if project.surveys and project.surveys[0].cave:
        project.name = project.surveys[0].cave
    return project


def _split_mak_file_statement(payload: str) -> list[str]:
    """Split a #file.dat, ST[m,x,y,z], ... statement on commas outside brackets."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in payload:
        if ch == '[':
            depth += 1
            current.append(ch)
        elif ch == ']':
            depth = max(0, depth - 1)
            current.append(ch)
        elif ch == ',' and depth == 0:
            item = ''.join(current).strip()
            if item:
                parts.append(item)
            current = []
        elif ch in ('\n', '\r'):
            continue
        else:
            current.append(ch)
    item = ''.join(current).strip()
    if item:
        parts.append(item)
    return parts


def parse_dat_file(path: Path) -> CompassProject:
    """Parse a standalone COMPASS .dat file (un-georeferenced unless paired with a .mak)."""
    path = Path(path)
    text = path.read_text(encoding='latin-1')
    surveys, shots = parse_dat_text(text, path.name)
    name = surveys[0].cave if surveys and surveys[0].cave else path.stem
    return CompassProject(
        source_path=path,
        name=name,
        surveys=surveys,
        shots=shots,
    )


def parse_plt_file(path: Path) -> CompassProject:
    """Parse a COMPASS .plt plot file with pre-solved 3D coordinates."""
    path = Path(path)
    text = path.read_text(encoding='latin-1')
    project = CompassProject(source_path=path, name=path.stem)
    current_survey = -1
    prev_station: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        code = line[0]
        rest = line[1:].strip()
        if code == 'O':
            project.datum = rest
        elif code == 'G':
            try:
                project.utm_zone = int(float(rest))
            except ValueError:
                pass
        elif code == 'N':
            # N<survey_name> [D <m> <d> <y>] [C <comment>]
            survey_name = rest.split()[0] if rest else f'Survey {len(project.surveys) + 1}'
            current_survey = len(project.surveys)
            project.surveys.append(CompassSurveyMeta(
                cave=project.name,
                name=survey_name,
                date='',
                comment='',
                team='',
                declination=0.0,
                source_file=path.name,
            ))
            prev_station = None
        elif code in ('M', 'D'):
            # M/D <North_ft> <East_ft> <Elev_ft> S<station> P <L> <R> <U> <D> ...
            tokens = rest.split()
            if len(tokens) < 4:
                continue
            try:
                north_m = float(tokens[0]) * FEET_TO_METERS
                east_m = float(tokens[1]) * FEET_TO_METERS
                elev_m = float(tokens[2]) * FEET_TO_METERS
            except ValueError:
                continue
            station = None
            lrud = [None, None, None, None]  # L, U, D, R
            idx = 3
            while idx < len(tokens):
                tok = tokens[idx]
                if tok.startswith('S'):
                    station = tok[1:] or (tokens[idx + 1] if idx + 1 < len(tokens) else None)
                    if tok == 'S':
                        idx += 1
                elif tok == 'P' and idx + 4 < len(tokens):
                    try:
                        # .plt P order is L, R, U, D in feet
                        l_v = _parse_lrud(float(tokens[idx + 1]))
                        r_v = _parse_lrud(float(tokens[idx + 2]))
                        u_v = _parse_lrud(float(tokens[idx + 3]))
                        d_v = _parse_lrud(float(tokens[idx + 4]))
                        lrud = [l_v, u_v, d_v, r_v]
                    except ValueError:
                        pass
                    idx += 4
                idx += 1
            if not station:
                continue
            if station in ('.', '-'):
                station = f'splay_{len(project.presolved_stations) + 1}'
            if current_survey < 0:
                current_survey = 0
                project.surveys.append(CompassSurveyMeta(
                    cave=project.name, name='Plot', date='', comment='', team='',
                    declination=0.0, source_file=path.name,
                ))
            project.presolved_stations[station] = (east_m, north_m, elev_m)
            project.fixed_stations[station] = (east_m, north_m, elev_m)
            if code == 'D' and prev_station is not None and prev_station in project.presolved_stations:
                p0 = project.presolved_stations[prev_station]
                dx, dy, dz = east_m - p0[0], north_m - p0[1], elev_m - p0[2]
                length_m = math.sqrt(dx * dx + dy * dy + dz * dz)
                horiz = math.hypot(dx, dy)
                az = math.degrees(math.atan2(dx, dy)) % 360.0 if horiz > 1e-9 else 0.0
                inc = math.degrees(math.atan2(dz, horiz)) if length_m > 1e-9 else 0.0
                project.shots.append(CompassShot(
                    from_station=prev_station,
                    to_station=station,
                    length_m=length_m,
                    azimuth_deg=az,
                    inclination_deg=inc,
                    left_m=lrud[0],
                    up_m=lrud[1],
                    down_m=lrud[2],
                    right_m=lrud[3],
                    flags='',
                    comment='',
                    survey_index=current_survey,
                ))
            prev_station = station

    return project


def solve_compass_project(project: CompassProject) -> SolvedCaveSurvey:
    """Solve station 3D coordinates with weighted least-squares loop closure."""
    active_shots = [shot for shot in project.shots if not shot.excluded]
    if not active_shots and not project.presolved_stations:
        raise ValueError(f'No survey shots found in {project.source_path.name}.')

    station_to_idx: dict[str, int] = {}
    station_names: list[str] = []
    station_survey_list: list[int] = []

    def intern(name: str, survey_idx: int) -> int:
        idx = station_to_idx.get(name)
        if idx is None:
            idx = len(station_names)
            station_to_idx[name] = idx
            station_names.append(name)
            station_survey_list.append(survey_idx)
        return idx

    for st_name in project.presolved_stations:
        intern(st_name, 0)

    edges: list[tuple[int, int, tuple[float, float, float], float, CompassShot]] = []
    for shot in active_shots:
        u = intern(shot.from_station, shot.survey_index)
        v = intern(shot.to_station, shot.survey_index)
        if u == v:
            continue
        vec = shot.vector_m()
        base_len = max(shot.length_m, 0.5)
        weight = (100.0 if shot.fixed_in_closure else 1.0) / base_len
        edges.append((u, v, vec, weight, shot))

    n_stations = len(station_names)
    coords = np.zeros((n_stations, 3), dtype=np.float64)
    is_fixed = np.zeros(n_stations, dtype=bool)

    for st_name, xyz in project.fixed_stations.items():
        idx = station_to_idx.get(st_name)
        if idx is not None:
            coords[idx] = xyz
            is_fixed[idx] = True

    if project.presolved_stations:
        for st_name, xyz in project.presolved_stations.items():
            idx = station_to_idx[st_name]
            coords[idx] = xyz
        loop_count = 0
        rms_residual = 0.0
        max_residual = 0.0
    else:
        # Find connected components via adjacency list.
        adj: list[list[int]] = [[] for _ in range(n_stations)]
        for edge_idx, (u, v, _, _, _) in enumerate(edges):
            adj[u].append(edge_idx)
            adj[v].append(edge_idx)

        visited = np.zeros(n_stations, dtype=bool)
        components: list[tuple[list[int], list[int]]] = []
        for start in range(n_stations):
            if visited[start]:
                continue
            comp_nodes: list[int] = []
            comp_edges_set: set[int] = set()
            stack = [start]
            visited[start] = True
            while stack:
                node = stack.pop()
                comp_nodes.append(node)
                for edge_idx in adj[node]:
                    comp_edges_set.add(edge_idx)
                    u, v = edges[edge_idx][0], edges[edge_idx][1]
                    nxt = v if u == node else u
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            components.append((comp_nodes, sorted(comp_edges_set)))

        loop_count = 0
        for comp_nodes, comp_edge_ids in components:
            fixed_in_comp = [n for n in comp_nodes if is_fixed[n]]
            if not fixed_in_comp:
                # Pin the first station in an un-anchored component at the origin.
                anchor = comp_nodes[0]
                coords[anchor] = (0.0, 0.0, 0.0)
                pinned = {anchor}
            else:
                pinned = set(fixed_in_comp)

            free_nodes = [n for n in comp_nodes if n not in pinned]
            loop_count += max(0, len(comp_edge_ids) - len(comp_nodes) + 1)
            if not free_nodes:
                continue

            local_index = {node: idx for idx, node in enumerate(free_nodes)}
            m = len(free_nodes)
            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []
            rhs = np.zeros((m, 3), dtype=np.float64)

            for edge_idx in comp_edge_ids:
                u, v, vec, w, _ = edges[edge_idx]
                vec_arr = np.asarray(vec, dtype=np.float64)
                iu = local_index.get(u)
                iv = local_index.get(v)
                if iu is not None and iv is not None:
                    rows.extend((iu, iv, iu, iv))
                    cols.extend((iu, iv, iv, iu))
                    vals.extend((w, w, -w, -w))
                    rhs[iu] -= w * vec_arr
                    rhs[iv] += w * vec_arr
                elif iu is not None:
                    # v is pinned
                    rows.append(iu)
                    cols.append(iu)
                    vals.append(w)
                    rhs[iu] += w * (coords[v] - vec_arr)
                elif iv is not None:
                    # u is pinned
                    rows.append(iv)
                    cols.append(iv)
                    vals.append(w)
                    rhs[iv] += w * (coords[u] + vec_arr)

            mat = sparse.csc_matrix((vals, (rows, cols)), shape=(m, m))
            solved = spsolve(mat, rhs)
            if m == 1:
                solved = np.asarray(solved, dtype=np.float64).reshape(1, 3)
            for idx, node in enumerate(free_nodes):
                coords[node] = solved[idx]

        # Compute closure residuals on all active shots.
        residuals_sq: list[float] = []
        max_residual = 0.0
        for u, v, vec, _, _ in edges:
            err = coords[v] - coords[u] - np.asarray(vec, dtype=np.float64)
            dist_sq = float(err @ err)
            residuals_sq.append(dist_sq)
            dist = math.sqrt(dist_sq)
            if dist > max_residual:
                max_residual = dist
        rms_residual = math.sqrt(sum(residuals_sq) / len(residuals_sq)) if residuals_sq else 0.0

    # Filter plotted segments and compute total surveyed length.
    total_length_m = sum(shot.length_m for shot in active_shots if not shot.excluded_from_length)
    plotted = [
        (u, v, shot) for u, v, _, _, shot in edges
        if not shot.excluded_from_plot
    ]
    seg_indices = np.array([(u, v) for u, v, _ in plotted], dtype=np.int32).reshape(-1, 2)
    seg_survey = np.array([shot.survey_index for _, _, shot in plotted], dtype=np.int32)
    seg_splay = np.array([shot.is_splay for _, _, shot in plotted], dtype=bool)
    seg_lrud = np.full((len(plotted), 4), np.nan, dtype=np.float32)
    seg_lrud_at_to = np.array([shot.lrud_at_to for _, _, shot in plotted], dtype=bool)
    for idx, (_, _, shot) in enumerate(plotted):
        for col, val in enumerate((shot.left_m, shot.up_m, shot.down_m, shot.right_m)):
            if val is not None:
                seg_lrud[idx, col] = val

    return SolvedCaveSurvey(
        source_path=project.source_path,
        name=project.name,
        crs_proj=compass_crs_string(project.datum, project.utm_zone),
        datum=project.datum,
        utm_zone=project.utm_zone,
        station_names=tuple(station_names),
        station_xyz_m=coords,
        station_survey=np.array(station_survey_list, dtype=np.int32),
        station_fixed=is_fixed,
        segment_indices=seg_indices,
        segment_survey=seg_survey,
        segment_splay=seg_splay,
        segment_lrud=seg_lrud,
        segment_lrud_at_to=seg_lrud_at_to,
        surveys=tuple(project.surveys),
        total_length_m=total_length_m,
        loop_count=loop_count,
        rms_residual_m=rms_residual,
        max_residual_m=max_residual,
        warnings=tuple(project.warnings),
    )


def load_compass_survey(path: str | Path) -> SolvedCaveSurvey:
    """Load and solve a COMPASS .mak, .dat, or .plt file."""
    path = Path(path).expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix == '.mak':
        project = parse_mak_file(path)
    elif suffix == '.dat':
        project = parse_dat_file(path)
    elif suffix == '.plt':
        project = parse_plt_file(path)
    else:
        raise ValueError(f'Unsupported cave survey format: {path.suffix}')
    return solve_compass_project(project)


class _ProjCoordinate(C.Structure):
    _fields_ = [('x', C.c_double), ('y', C.c_double),
                ('z', C.c_double), ('time', C.c_double)]


def _load_proj():
    ext = '.dylib' if sys.platform == 'darwin' else '.so'
    bundled = Path(sys.prefix) / f'lib/libproj{ext}'
    library = str(bundled) if bundled.is_file() else find_library('proj')
    if not library:
        raise RuntimeError('PROJ library unavailable')
    proj = C.CDLL(library)
    for name, result, args in [
        ('proj_context_create', C.c_void_p, []),
        ('proj_context_destroy', None, [C.c_void_p]),
        ('proj_context_set_database_path', C.c_int, [C.c_void_p, C.c_char_p, C.c_void_p, C.c_void_p]),
        ('proj_context_set_search_paths', None, [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)]),
        ('proj_create_crs_to_crs', C.c_void_p, [C.c_void_p, C.c_char_p, C.c_char_p, C.c_void_p]),
        ('proj_normalize_for_visualization', C.c_void_p, [C.c_void_p, C.c_void_p]),
        ('proj_trans', _ProjCoordinate, [C.c_void_p, C.c_int, _ProjCoordinate]),
        ('proj_destroy', None, [C.c_void_p]),
    ]:
        fn = getattr(proj, name)
        fn.restype, fn.argtypes = result, args
    context = proj.proj_context_create()
    share = Path(sys.prefix) / 'share' if bundled.is_file() else Path('/usr/share')
    database = share / 'proj/proj.db'
    if database.is_file():
        paths = (C.c_char_p * 1)(bytes(database.parent))
        proj.proj_context_set_search_paths(context, 1, paths)
        proj.proj_context_set_database_path(context, bytes(database), None, None)
    return proj, context


def _vertical_scale_from_meters(srs: dict | None) -> float:
    if not srs:
        return 1.0
    units = srs.get('units') or {}
    unit = (units.get('vertical') or (units.get('horizontal') if not srs.get('isgeographic') else '') or '').lower()
    if 'survey foot' in unit or 'us_ft' in unit:
        return 1.0 / US_SURVEY_FOOT_TO_METERS
    if 'foot' in unit or 'feet' in unit or unit == 'ft':
        return 1.0 / FEET_TO_METERS
    return 1.0


def _normalize_crs_string(crs: str | None) -> str | None:
    if not crs:
        return None
    s = crs.strip()
    m = re.match(r'^\+init=(epsg|esri):(\d+)$', s, re.IGNORECASE)
    if m:
        return f'{m.group(1).upper()}:{m.group(2)}'
    return s


def _auto_utm_crs(lon: float, lat: float) -> str:
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    return f'EPSG:{(32600 if lat >= 0 else 32700) + zone}'


def project_survey_to_scene(
    survey: SolvedCaveSurvey,
    scene_origin: np.ndarray | None = None,
    scene_srs: dict | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Project solved cave stations into YALE scene-local coordinates.

    Returns (scene_xyz, wgs84_lonlat_or_None).
    - When `scene_srs` has a horizontal CRS and `survey` is georeferenced, stations are
      reprojected from `survey.crs_proj` into `scene_srs['horizontal']` and converted
      into the scene's vertical units, then shifted by `-scene_origin`.
    - When no LiDAR scene is open (`scene_origin is None`), returns centered coordinates
      in meters (auto-projecting EPSG:4326 lon/lat to local UTM meters).
    """
    xyz_m = survey.station_xyz_m
    src_crs = _normalize_crs_string(survey.crs_proj)
    if scene_origin is None or scene_srs is None:
        if src_crs and src_crs.upper() == 'EPSG:4326':
            wgs84 = xyz_m[:, :2].copy()
            mean_lon = float(np.mean(wgs84[:, 0]))
            mean_lat = float(np.mean(wgs84[:, 1]))
            utm_crs = _auto_utm_crs(mean_lon, mean_lat)
            proj_xy = transform_xy(wgs84, 'EPSG:4326', utm_crs)
            if proj_xy is not None:
                metric = np.column_stack((proj_xy, xyz_m[:, 2]))
                center = 0.5 * (metric.min(axis=0) + metric.max(axis=0))
                return (metric - center).astype(np.float64), wgs84
            center = 0.5 * (xyz_m.min(axis=0) + xyz_m.max(axis=0))
            return (xyz_m - center).astype(np.float64), wgs84
        center = 0.5 * (xyz_m.min(axis=0) + xyz_m.max(axis=0))
        local = xyz_m - center
        wgs84 = transform_xy(xyz_m[:, :2], src_crs, 'EPSG:4326') if (src_crs and survey.georeferenced) else None
        return local.astype(np.float64), wgs84

    origin = np.asarray(scene_origin, dtype=np.float64)
    target_horizontal = scene_srs.get('horizontal')
    if not survey.georeferenced:
        mak = find_referencing_mak(survey.source_path)
        hint = f'Add {mak.name} instead.' if mak is not None else 'Add a .mak project file (or georeferenced .plt/.3d/.kml/.wpj) instead.'
        raise ValueError(
            f'{survey.source_path.name} has no georeferencing (UTM zone, datum, and fixed stations). {hint}'
        )
    if not target_horizontal:
        raise ValueError('The active LiDAR scene has no horizontal CRS for georeferencing cave surveys.')

    z_scale = _vertical_scale_from_meters(scene_srs)
    if survey.assumed_scene_crs and not src_crs:
        # Format like .lox without embedded CRS: coordinates are already in projected meters;
        # assume they share the active scene's horizontal CRS (scaling XY if scene is in feet).
        local = np.empty_like(xyz_m)
        local[:, :2] = xyz_m[:, :2] * z_scale - origin[:2]
        local[:, 2] = xyz_m[:, 2] * z_scale - origin[2]
        wgs84 = transform_xy(xyz_m[:, :2] * z_scale, target_horizontal, 'EPSG:4326')
        return local, wgs84

    projected_xy = transform_xy(xyz_m[:, :2], src_crs, target_horizontal)
    if projected_xy is None:
        raise RuntimeError(f'Could not project cave survey CRS ({src_crs}) to scene CRS.')
    local = np.empty_like(xyz_m)
    local[:, :2] = projected_xy - origin[:2]
    local[:, 2] = xyz_m[:, 2] * z_scale - origin[2]
    if src_crs and src_crs.upper() == 'EPSG:4326':
        wgs84 = xyz_m[:, :2].copy()
    else:
        wgs84 = transform_xy(xyz_m[:, :2], src_crs, 'EPSG:4326')
    return local, wgs84


def transform_xy(xy: np.ndarray, src_crs: str | None, dst_crs: str | None) -> np.ndarray | None:
    """Transform an (N, 2) array of XY coordinates between two PROJ CRS strings."""
    src_crs = _normalize_crs_string(src_crs)
    dst_crs = _normalize_crs_string(dst_crs)
    if not src_crs or not dst_crs or len(xy) == 0:
        return None
    proj, context = _load_proj()
    transform = None
    try:
        raw = proj.proj_create_crs_to_crs(context, src_crs.encode(), dst_crs.encode(), None)
        if not raw:
            return None
        try:
            transform = proj.proj_normalize_for_visualization(context, raw)
        finally:
            proj.proj_destroy(raw)
        if not transform:
            return None
        out = np.empty((len(xy), 2), dtype=np.float64)
        for i, (x, y) in enumerate(xy):
            res = proj.proj_trans(transform, 1, _ProjCoordinate(float(x), float(y), 0.0, 0.0))
            if not (math.isfinite(res.x) and math.isfinite(res.y)):
                return None
            out[i, 0] = res.x
            out[i, 1] = res.y
        return out
    finally:
        if transform:
            proj.proj_destroy(transform)
        proj.proj_context_destroy(context)


def elevation_color_rgba(z: np.ndarray) -> np.ndarray:
    """Map elevation values to bright cyan -> amber -> magenta RGBA for high contrast on terrain."""
    z = np.asarray(z, dtype=np.float64)
    if len(z) == 0:
        return np.empty((0, 4), dtype=np.uint8)
    z_min = float(np.min(z))
    z_max = float(np.max(z))
    span = max(z_max - z_min, 1e-6)
    t = np.clip((z - z_min) / span, 0.0, 1.0)
    # 3-stop high-contrast ramp: deep cyan (#00d4ff) -> warm yellow (#ffd166) -> coral/magenta (#ff4d8d)
    stops = np.array([
        [0.0, 212.0, 255.0],
        [255.0, 209.0, 102.0],
        [255.0, 77.0, 141.0],
    ], dtype=np.float64)
    rgba = np.empty((len(z), 4), dtype=np.uint8)
    low = t <= 0.5
    f_low = (t[low] * 2.0)[:, None]
    f_high = ((t[~low] - 0.5) * 2.0)[:, None]
    rgba[low, :3] = np.clip(np.rint(stops[0] * (1.0 - f_low) + stops[1] * f_low), 0, 255).astype(np.uint8)
    rgba[~low, :3] = np.clip(np.rint(stops[1] * (1.0 - f_high) + stops[2] * f_high), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255
    return rgba


def build_centerline_vertices(survey: SolvedCaveSurvey, scene_xyz: np.ndarray) -> np.ndarray:
    """Build packed CAVE_LINE_VERTEX array (2 vertices per shot) for GL_LINES rendering."""
    seg = survey.segment_indices
    if len(seg) == 0:
        return np.empty(0, dtype=CAVE_LINE_VERTEX)
    station_rgba = elevation_color_rgba(scene_xyz[:, 2])
    verts = np.empty(len(seg) * 2, dtype=CAVE_LINE_VERTEX)
    verts['xyz'][0::2] = scene_xyz[seg[:, 0]].astype(np.float32)
    verts['xyz'][1::2] = scene_xyz[seg[:, 1]].astype(np.float32)
    verts['color'][0::2] = station_rgba[seg[:, 0]]
    verts['color'][1::2] = station_rgba[seg[:, 1]]
    if np.any(survey.segment_splay):
        splay_color = np.array([150, 175, 195, 255], dtype=np.uint8)
        verts['color'][0::2][survey.segment_splay] = splay_color
        verts['color'][1::2][survey.segment_splay] = splay_color
    return verts


def build_passage_vertices(
    survey: SolvedCaveSurvey,
    scene_xyz: np.ndarray,
    *,
    unit_scale: float = 1.0,
) -> np.ndarray:
    """Build 3D passage wall triangles (4-sided diamond/box cross-section) from LRUD dimensions."""
    seg = survey.segment_indices
    if len(seg) == 0:
        return np.empty(0, dtype=CAVE_LINE_VERTEX)
    station_rgba = elevation_color_rgba(scene_xyz[:, 2])
    lrud = survey.segment_lrud
    # Accumulate per-station LRUD averages so adjacent shots join cleanly.
    n = len(scene_xyz)
    st_lrud = np.zeros((n, 4), dtype=np.float64)
    st_counts = np.zeros((n, 4), dtype=np.int32)
    for i in range(len(seg)):
        st_idx = int(seg[i, 1] if survey.segment_lrud_at_to[i] else seg[i, 0])
        for c in range(4):
            val = float(lrud[i, c])
            if math.isfinite(val):
                st_lrud[st_idx, c] += val * unit_scale
                st_counts[st_idx, c] += 1
    has_any = st_counts > 0
    st_lrud = np.where(has_any, st_lrud / np.maximum(st_counts, 1), np.nan)

    # Build 4-vertex octagonal-like diamond tube (Left, Up, Right, Down) for shots with LRUDs.
    tris: list[np.ndarray] = []
    for i in range(len(seg)):
        if survey.segment_splay[i]:
            continue
        u, v = int(seg[i, 0]), int(seg[i, 1])
        lu = st_lrud[u]
        lv = st_lrud[v]
        if np.all(np.isnan(lu)) and np.all(np.isnan(lv)):
            continue
        lu = np.where(np.isnan(lu), 0.3 * unit_scale, lu)
        lv = np.where(np.isnan(lv), lu, lv)
        p0 = scene_xyz[u]
        p1 = scene_xyz[v]
        d = p1 - p0
        horiz = math.hypot(float(d[0]), float(d[1]))
        if horiz < 1e-4:
            left_dir = np.array([-1.0, 0.0, 0.0])
        else:
            # Left of forward (dx, dy) is (-dy, dx).
            left_dir = np.array([-d[1] / horiz, d[0] / horiz, 0.0])
        up_dir = np.array([0.0, 0.0, 1.0])

        ring0 = np.array([
            p0 + left_dir * lu[0],
            p0 + up_dir * lu[1],
            p0 - left_dir * lu[3],
            p0 - up_dir * lu[2],
        ], dtype=np.float32)
        ring1 = np.array([
            p1 + left_dir * lv[0],
            p1 + up_dir * lv[1],
            p1 - left_dir * lv[3],
            p1 - up_dir * lv[2],
        ], dtype=np.float32)
        c0 = station_rgba[u]
        c1 = station_rgba[v]
        # 4 faces * 2 triangles * 3 vertices = 24 vertices per shot
        seg_verts = np.empty(24, dtype=CAVE_LINE_VERTEX)
        out = 0
        for side in range(4):
            nxt = (side + 1) % 4
            # Slight directional shading by face orientation (ceiling brighter, floor darker)
            shade = (0.95, 0.90, 0.65, 0.72)[side]
            sc0 = np.array([int(c0[0] * shade), int(c0[1] * shade), int(c0[2] * shade), 200], dtype=np.uint8)
            sc1 = np.array([int(c1[0] * shade), int(c1[1] * shade), int(c1[2] * shade), 200], dtype=np.uint8)
            seg_verts['xyz'][out:out + 3] = (ring0[side], ring1[side], ring1[nxt])
            seg_verts['color'][out:out + 3] = (sc0, sc1, sc1)
            seg_verts['xyz'][out + 3:out + 6] = (ring0[side], ring1[nxt], ring0[nxt])
            seg_verts['color'][out + 3:out + 6] = (sc0, sc1, sc0)
            out += 6
        tris.append(seg_verts)

    if not tris:
        return np.empty(0, dtype=CAVE_LINE_VERTEX)
    return np.concatenate(tris)


def pick_station(
    scene_xyz: np.ndarray,
    matrix: np.ndarray,
    size: tuple[int, int],
    pixel: tuple[float, float],
    radius: float = 12.0,
) -> int | None:
    """Return the index of the station closest to `pixel` within `radius` pixels."""
    if len(scene_xyz) == 0:
        return None
    width, height = size
    pts = np.ones((len(scene_xyz), 4), dtype=np.float64)
    pts[:, :3] = scene_xyz
    clip = pts @ matrix
    w = clip[:, 3]
    in_front = (w > 0.0) & (clip[:, 2] >= -w) & (clip[:, 2] <= w)
    if not np.any(in_front):
        return None
    indices = np.flatnonzero(in_front)
    ndc_x = clip[indices, 0] / w[indices]
    ndc_y = clip[indices, 1] / w[indices]
    sx = (ndc_x + 1.0) * (width * 0.5)
    sy = (1.0 - ndc_y) * (height * 0.5)
    dx = sx - pixel[0]
    dy = sy - pixel[1]
    dist_sq = dx * dx + dy * dy
    best_local = int(np.argmin(dist_sq))
    if dist_sq[best_local] <= radius * radius:
        return int(indices[best_local])
    return None
