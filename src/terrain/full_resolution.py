"""Stream all LAS/LAZ points into a memory-mappable GPU cache."""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

from terrain.las_header import header

HEADER_BYTES = 4096
VERTEX = np.dtype([('xyz', '<f4', (3,)), ('intensity', '<u2'),
                   ('classification', 'u1'), ('padding', 'u1')])
CHUNK_POINTS = 1_000_000


def read_cache(path):
    with path.open('rb') as source:
        size, = struct.unpack('<I', source.read(4))
        if not 0 < size <= HEADER_BYTES - 4:
            raise ValueError('Invalid full-resolution cache header')
        info = json.loads(source.read(size))
        if os.fstat(source.fileno()).st_size != HEADER_BYTES + info['count'] * VERTEX.itemsize:
            raise ValueError('Incomplete full-resolution cache')
    return info


def packed_path(path, cache_dir, stat=None):
    if stat is None:
        stat = path.stat()
    fingerprint = hashlib.sha256(f'v1:{path}:{stat.st_size}:{stat.st_mtime_ns}'.encode()).hexdigest()
    return cache_dir / (fingerprint + '.bin')


def prepare(path, cache_dir, progress=lambda count, total: None):
    path = Path(path).resolve(strict=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stat = path.stat()
    destination = packed_path(path, cache_dir, stat)
    if destination.exists():
        return destination, read_cache(destination), True

    info = header(path)
    bounds = info['bounds']
    origin = [(bounds[i] + bounds[i + 3]) / 2 for i in range(3)]
    info['origin'] = origin
    info['intensity_max'] = 1
    import pdal

    pipeline = pdal.Pipeline(json.dumps([{'type': 'readers.las', 'filename': str(path)}]))
    count = 0
    with tempfile.NamedTemporaryFile(dir=cache_dir, prefix='.tile-', delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(bytes(HEADER_BYTES))
            for chunk in pipeline.iterator(chunk_size=CHUNK_POINTS,
                                           allowed_dims=['X', 'Y', 'Z', 'Intensity', 'Classification']):
                vertices = np.empty(len(chunk), dtype=VERTEX)
                for axis, dimension in enumerate(('X', 'Y', 'Z')):
                    vertices['xyz'][:, axis] = chunk[dimension] - origin[axis]
                vertices['intensity'] = chunk['Intensity']
                vertices['classification'] = chunk['Classification']
                vertices['padding'] = 0
                count += len(chunk)
                if count > info['count']:
                    raise ValueError('Decoded more points than the LAS header declares')
                if len(chunk):
                    info['intensity_max'] = max(info['intensity_max'], int(chunk['Intensity'].max()))
                output.write(memoryview(vertices).cast('B'))
                progress(count, info['count'])
            if count != info['count'] or not count:
                raise ValueError(f'Decoded {count:,} points, LAS header declares {info["count"]:,}')
            current = path.stat()
            if (current.st_size, current.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
                raise ValueError('Source file changed during decoding')
            metadata = json.dumps(info).encode()
            if len(metadata) > HEADER_BYTES - 4:
                raise ValueError('Cache metadata is too large')
            output.seek(0)
            output.write(struct.pack('<I', len(metadata)))
            output.write(metadata)
            output.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination, info, False
