"""Build a minimum-Z DEM, fill depressions, and extract sinkholes for a tile."""
import argparse
import ctypes
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile

import numpy as np

from full_resolution import VERTEX
from native_kernel import load_kernel
from sinkhole_colormaps import depth_to_rgb
from spatial_tiles import GRID, Blocks, block_ids
from viewer_config import sinkhole_settings

DEM_VERTEX = np.dtype([('xyz', '<f4', 3), ('rgba', 'u1', 4)])
RASTER_BATCH = 2_000_000


def dem_cache_key_settings(settings):
    return {
        'resolution': float(settings['resolution']),
        'classifications': sorted(set(int(code) for code in settings['classifications'])),
        'min_sinkhole_depth': float(settings['min_sinkhole_depth']),
        'min_sinkhole_area': float(settings['min_sinkhole_area']),
    }


def dem_path(vertices, settings):
    key = hashlib.sha256(json.dumps(dem_cache_key_settings(settings), sort_keys=True).encode()).hexdigest()[:16]
    return Path(vertices).with_suffix(f'.dem-v1-{key}.npz')


def cached_dem(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            for required in ('dem_z', 'dem_cls', 'dem_depth', 'x_min', 'y_min', 'resolution',
                             'sinkhole_count', 'triangle_count'):
                if required not in data:
                    return None
            return int(data['sinkhole_count']), int(data['triangle_count'])
    except (OSError, ValueError, KeyError, IndexError):
        return None


def load_dem_data(path):
    with np.load(path, allow_pickle=False) as data:
        return {
            'dem_z': data['dem_z'],
            'dem_cls': data['dem_cls'],
            'dem_depth': data['dem_depth'],
            'x_min': float(data['x_min']),
            'y_min': float(data['y_min']),
            'resolution': float(data['resolution']),
            'sinkhole_count': int(data['sinkhole_count']),
            'triangle_count': int(data['triangle_count']),
        }


@lru_cache(maxsize=1)
def fill_dem_kernel():
    arr_in = np.ctypeslib.ndpointer(dtype=np.float32, flags=('C_CONTIGUOUS', 'ALIGNED'))
    arr_out = np.ctypeslib.ndpointer(dtype=np.float32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
    return load_kernel('fill_dem', 'terrain_fill_dem_v1',
                       [ctypes.c_int64, ctypes.c_int64, arr_in, arr_out],
                       restype=ctypes.c_int)


def fill_depressions(dem_z):
    dem = np.ascontiguousarray(dem_z, dtype=np.float32)
    kernel = fill_dem_kernel()
    filled = np.empty_like(dem)
    status = kernel(dem.shape[0], dem.shape[1], dem, filled)
    if status != 0:
        raise RuntimeError(f'fill_dem kernel failed with status {status}.')
    return filled


def rasterize_dem(vertices, info, resolution, classifications, progress=lambda done, total: None):
    """Rasterize a tile's prepared vertices into a minimum-Z DEM grid and class grid."""
    count = int(info['count'])
    origin = np.asarray(info['origin'], dtype=np.float64)
    bounds = np.asarray(info['bounds'], dtype=np.float64)
    x_min, y_min = float(bounds[0] - origin[0]), float(bounds[1] - origin[1])
    x_max, y_max = float(bounds[3] - origin[0]), float(bounds[4] - origin[1])
    nx = max(1, int(math.ceil(max(x_max - x_min, 0.0) / resolution)))
    ny = max(1, int(math.ceil(max(y_max - y_min, 0.0) / resolution)))

    dem_z = np.full(ny * nx, np.inf, dtype=np.float32)
    dem_cls = np.zeros(ny * nx, dtype=np.uint8)
    keep_class = np.zeros(256, dtype=bool)
    keep_class[classifications] = True

    if count > 0:
        points = np.memmap(vertices, mode='r', dtype=VERTEX, shape=(count,))
        for start in range(0, count, RASTER_BATCH):
            stop = min(start + RASTER_BATCH, count)
            batch = points[start:stop]
            cls = batch['classification']
            mask = keep_class[cls]
            if not np.any(mask):
                progress(stop, count)
                continue
            xyz = batch['xyz'][mask]
            cls = cls[mask]
            col = np.clip(np.floor((xyz[:, 0].astype(np.float64) - x_min) / resolution).astype(np.int64), 0, nx - 1)
            row = np.clip(np.floor((xyz[:, 1].astype(np.float64) - y_min) / resolution).astype(np.int64), 0, ny - 1)
            cell_id = row * nx + col
            z = xyz[:, 2]
            improved = z < dem_z[cell_id]
            if np.any(improved):
                cell_id = cell_id[improved]
                z = z[improved]
                cls = cls[improved]
                np.minimum.at(dem_z, cell_id, z)
                winners = z == dem_z[cell_id]
                dem_cls[cell_id[winners]] = cls[winners]
            progress(stop, count)
        del points

    dem_z[np.isinf(dem_z)] = np.nan
    return dem_z.reshape(ny, nx), dem_cls.reshape(ny, nx), x_min, y_min


def extract_sinkholes(dem_z, resolution, min_depth, min_area):
    """Fill depressions and zero out connected components below depth/area thresholds."""
    try:
        from scipy import ndimage
    except ImportError as error:
        raise RuntimeError('Sinkhole extraction requires SciPy in the viewer Python environment.') from error

    filled = fill_depressions(dem_z)
    depth = np.where(np.isnan(dem_z), 0.0, np.maximum(0.0, filled - dem_z)).astype(np.float32)
    mask = depth > 0.0
    if not np.any(mask):
        return depth, 0

    labels, num_features = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int8))
    if num_features == 0:
        return depth, 0

    cell_area = float(resolution) * float(resolution)
    counts = np.bincount(labels.ravel(), minlength=num_features + 1)[1:]
    areas = counts.astype(np.float64) * cell_area
    max_depths = np.asarray(
        ndimage.maximum(depth, labels, index=np.arange(1, num_features + 1)),
        dtype=np.float64,
    )
    keep = (max_depths >= min_depth) & (areas >= min_area)
    keep_lut = np.empty(num_features + 1, dtype=bool)
    keep_lut[0] = False
    keep_lut[1:] = keep
    filtered = np.where(keep_lut[labels], depth, 0.0).astype(np.float32)
    return filtered, int(np.count_nonzero(keep))


def count_dem_triangles(valid_mask):
    if valid_mask.shape[0] < 2 or valid_mask.shape[1] < 2:
        return 0
    v = valid_mask.astype(np.uint8)
    quad_counts = v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:]
    return int(np.count_nonzero(quad_counts == 4) * 2 + np.count_nonzero(quad_counts == 3))


def build_dem(vertices, info, settings, progress=lambda stage, done, total: None):
    """Build and cache a tile's DEM and sinkhole depth grid."""
    vertices = Path(vertices)
    target = dem_path(vertices, settings)
    cached = cached_dem(target)
    if cached is not None:
        return target, cached[0], cached[1]

    resolution = settings['resolution']
    classifications = settings['classifications']

    def raster_progress(done, total):
        progress('Building DEM', done, total)

    dem_z, dem_cls, x_min, y_min = rasterize_dem(vertices, info, resolution, classifications, raster_progress)
    progress('Filling depressions', 0, 0)
    dem_depth, sinkhole_count = extract_sinkholes(
        dem_z, resolution, settings['min_sinkhole_depth'], settings['min_sinkhole_area'],
    )
    triangle_count = count_dem_triangles(~np.isnan(dem_z))

    with tempfile.TemporaryDirectory(dir=vertices.parent, prefix='.dem-') as folder:
        staged = Path(folder) / 'dem.npz'
        np.savez_compressed(
            staged,
            dem_z=dem_z,
            dem_cls=dem_cls,
            dem_depth=dem_depth,
            x_min=np.float64(x_min),
            y_min=np.float64(y_min),
            resolution=np.float64(resolution),
            sinkhole_count=np.int64(sinkhole_count),
            triangle_count=np.int64(triangle_count),
        )
        os.replace(staged, target)
    return target, sinkhole_count, triangle_count


def build_dem_mesh(dem_z, dem_cls, dem_depth, x_min, y_min, resolution, palette_rgba, settings,
                   class_counts=None):
    """Triangulate adjacent valid DEM cells and assign flat class or log-depth colors."""
    ny, nx = dem_z.shape
    empty_offsets = np.zeros(GRID * GRID + 1, dtype=np.int64)
    empty_low = np.full((GRID * GRID, 3), np.inf, dtype=np.float32)
    empty_high = np.full((GRID * GRID, 3), -np.inf, dtype=np.float32)
    if ny < 2 or nx < 2:
        return np.empty(0, dtype=DEM_VERTEX), 0, Blocks(empty_offsets, empty_low, empty_high)

    valid = ~np.isnan(dem_z)
    v00 = valid[:-1, :-1]
    v01 = valid[:-1, 1:]
    v10 = valid[1:, :-1]
    v11 = valid[1:, 1:]

    def quad_indices(mask):
        rows, cols = np.nonzero(mask)
        return (rows.astype(np.int32) * nx + cols.astype(np.int32))

    parts = []
    c4 = quad_indices(v00 & v01 & v10 & v11)
    if len(c4):
        parts.append(np.column_stack((c4, c4 + 1, c4 + nx + 1)))
        parts.append(np.column_stack((c4, c4 + nx + 1, c4 + nx)))
    c3_no11 = quad_indices(v00 & v01 & v10 & ~v11)
    if len(c3_no11):
        parts.append(np.column_stack((c3_no11, c3_no11 + 1, c3_no11 + nx)))
    c3_no10 = quad_indices(v00 & v01 & ~v10 & v11)
    if len(c3_no10):
        parts.append(np.column_stack((c3_no10, c3_no10 + 1, c3_no10 + nx + 1)))
    c3_no01 = quad_indices(v00 & ~v01 & v10 & v11)
    if len(c3_no01):
        parts.append(np.column_stack((c3_no01, c3_no01 + nx + 1, c3_no01 + nx)))
    c3_no00 = quad_indices(~v00 & v01 & v10 & v11)
    if len(c3_no00):
        parts.append(np.column_stack((c3_no00 + 1, c3_no00 + nx + 1, c3_no00 + nx)))

    if not parts:
        return np.empty(0, dtype=DEM_VERTEX), 0, Blocks(empty_offsets, empty_low, empty_high)

    faces = np.vstack(parts)
    triangle_count = len(faces)
    flat_cls = dem_cls.ravel()
    flat_depth = dem_depth.ravel()
    flat_z = dem_z.ravel()

    # Non-sinkhole faces: majority class, or rarest class in the tile when all three differ.
    if class_counts is None or not np.any(class_counts):
        counts = np.bincount(flat_cls[valid.ravel()], minlength=256)
    else:
        counts = np.asarray(class_counts, dtype=np.int64)
    rarity_rank = np.argsort(np.argsort(counts, kind='stable'))
    fc = flat_cls[faces]
    a, b, c = fc.T
    win_cls = c.copy()
    ab_only = (a == b) & (a != c)
    win_cls[ab_only] = a[ab_only]
    distinct = (a != b) & (a != c) & (b != c)
    if np.any(distinct):
        d_fc = fc[distinct]
        winner_col = rarity_rank[d_fc].argmin(axis=1)
        win_cls[distinct] = d_fc[np.arange(len(d_fc)), winner_col]

    palette_rgb = np.frombuffer(palette_rgba, dtype=np.uint8).reshape(256, 4)[:, :3]
    face_rgb = palette_rgb[win_cls]

    # Sinkhole faces: log-scaled depth colormap using the mean positive depth of the face's vertices.
    fd = flat_depth[faces]
    in_sink = np.any(fd > 0.0, axis=1)
    if np.any(in_sink):
        sink_fd = fd[in_sink]
        sink_depths = sink_fd.sum(axis=1) / np.count_nonzero(sink_fd > 0.0, axis=1)
        face_rgb[in_sink] = depth_to_rgb(
            sink_depths,
            settings['min_depth_for_colormap'],
            settings['max_depth_for_colormap'],
            settings['colormap'],
        )

    xs = (x_min + (np.arange(nx, dtype=np.float64) + 0.5) * resolution).astype(np.float32)
    ys = (y_min + (np.arange(ny, dtype=np.float64) + 0.5) * resolution).astype(np.float32)

    face_c = faces % nx
    face_r = faces // nx
    centroids = np.column_stack((xs[face_c].mean(axis=1), ys[face_r].mean(axis=1)))
    grid_low = np.array([x_min, y_min], dtype=np.float64)
    grid_spacing = np.maximum(np.array([nx * resolution, ny * resolution], dtype=np.float64) / GRID, 1e-9)
    cell_blocks = block_ids(centroids, grid_low, grid_spacing)
    order = np.argsort(cell_blocks, kind='stable')
    faces = faces[order]
    face_rgb = face_rgb[order]
    cell_blocks = cell_blocks[order]

    block_counts = np.bincount(cell_blocks, minlength=GRID * GRID)
    offsets = np.zeros(GRID * GRID + 1, dtype=np.int64)
    np.cumsum(block_counts, out=offsets[1:])

    verts = np.empty((triangle_count, 3), dtype=DEM_VERTEX)
    verts['xyz'][:, :, 0] = xs[faces % nx]
    verts['xyz'][:, :, 1] = ys[faces // nx]
    verts['xyz'][:, :, 2] = flat_z[faces]
    verts['rgba'][:, :, :3] = face_rgb[:, None, :]
    verts['rgba'][:, :, 3] = 255

    low = empty_low.copy()
    high = empty_high.copy()
    xyz_view = verts['xyz']
    for block in np.flatnonzero(block_counts):
        start, stop = int(offsets[block]), int(offsets[block + 1])
        pts = xyz_view[start:stop].reshape(-1, 3)
        low[block] = pts.min(axis=0)
        high[block] = pts.max(axis=0)

    return verts.reshape(-1), triangle_count, Blocks(offsets, low, high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vertices', type=Path)
    parser.add_argument('info')
    parser.add_argument('settings')
    args = parser.parse_args()

    def stop(signum, frame):
        raise InterruptedError('DEM extraction cancelled.')

    signal.signal(signal.SIGTERM, stop)
    try:
        def progress(stage, count, total):
            print(json.dumps(dict(stage=stage, count=count, total=total)), flush=True)

        settings = sinkhole_settings({'sinkhole_extraction': json.loads(args.settings)}, 'Sinkhole extraction')
        path, sinkhole_count, triangle_count = build_dem(
            args.vertices, json.loads(args.info), settings, progress,
        )
        print(json.dumps(dict(dem=str(path), sinkholes=sinkhole_count, triangles=triangle_count)), flush=True)
    except Exception as error:
        print(json.dumps(dict(error=str(error))), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
