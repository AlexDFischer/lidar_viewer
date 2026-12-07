"""Read the public header shared by LAS and LAZ files."""
import struct
from pathlib import Path


def source_version(path):
    stat = path.stat()
    return f'{stat.st_size}:{stat.st_mtime_ns}'


def header(path):
    with path.open('rb') as f:
        raw = f.read(393)
    if raw[:4] != b'LASF' or len(raw) < 227:
        raise ValueError('Invalid LAS header')
    count = struct.unpack_from('<I', raw, 107)[0]
    if raw[25] >= 4 and len(raw) >= 375:
        count = struct.unpack_from('<Q', raw, 247)[0] or count
    maxx, minx, maxy, miny, maxz, minz = struct.unpack_from('<6d', raw, 179)
    encoding, = struct.unpack_from('<H', raw, 6)
    gps_time_offset = None
    if raw[25] >= 2 and encoding & 1:
        if raw[25] >= 5 and encoding & 64:
            header_size, = struct.unpack_from('<H', raw, 94)
            if header_size >= 393 and len(raw) >= 393:
                gps_time_offset = struct.unpack_from('<H', raw, 391)[0] * 1_000_000
        else:
            gps_time_offset = 1_000_000_000
    return dict(name=path.name, count=count, bytes=path.stat().st_size,
                gps_time_offset=gps_time_offset,
                bounds=[minx, miny, minz, maxx, maxy, maxz], version=f'{raw[24]}.{raw[25]}')


LAS_PATTERNS = '*.las *.laz *.LAS *.LAZ'


def point_cloud_path(path):
    path = Path(path).expanduser()
    if path.suffix.lower() not in {'.las', '.laz'}:
        raise ValueError('Choose a LAS or LAZ file.')
    if not path.is_file():
        raise ValueError(f'File not found: {path.name}')
    return path.resolve()
