"""Cache a gap-filtered XY Delaunay mesh indexed into the viewer's vertices."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import ctypes
from functools import lru_cache
import hashlib
from heapq import heapify, heappop, heappush
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

import numpy as np

from terrain.full_resolution import VERTEX
from terrain.native_kernel import load_kernel
from terrain.spatial_tiles import GRID, block_ids
from terrain.viewer_config import mesh_settings

FACE = np.dtype(('<u4', 3))
FACE_BATCH = 250_000


def available_cores():
    return getattr(os, 'process_cpu_count', os.cpu_count)() or 1


def block_results(build_block, workers):
    cells = iter(range(GRID * GRID))
    if workers == 1:
        yield from map(build_block, cells)
        return

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        # Limit buffered results while keeping writes in the original block order.
        pending = deque(pool.submit(build_block, next(cells))
                        for _ in range(min(workers * 2, GRID * GRID)))
        while pending:
            result = pending.popleft().result()
            cell = next(cells, None)
            if cell is not None:
                pending.append(pool.submit(build_block, cell))
            yield result
    finally:
        pool.shutdown(cancel_futures=True)


def mesh_path(vertices, settings):
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    return vertices.with_suffix(f'.mesh-v4-{key}.bin')


def cached_mesh(faces):
    try:
        with np.load(faces.with_suffix('.npz'), allow_pickle=False) as index:
            offsets, low, high = index['offsets'], index['low'], index['high']
        count = int(offsets[-1])
        if count * FACE.itemsize == faces.stat().st_size:
            return count, offsets, low, high
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return None


def edge_keys(faces):
    """Pack each undirected edge into a single key using the global vertex indices."""
    other = np.roll(faces, -1, axis=1)
    lower = np.minimum(faces, other).astype(np.uint64)
    return ((lower << 32) | np.maximum(faces, other)).ravel()


@lru_cache(maxsize=1)
def steep_face_kernel():
    index = np.ctypeslib.ndpointer(dtype=np.intp, flags=('C_CONTIGUOUS', 'ALIGNED'))
    counts = np.ctypeslib.ndpointer(dtype=np.uint32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
    mask = np.ctypeslib.ndpointer(dtype=np.bool_, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
    return load_kernel('steep_faces', 'terrain_grow_steep_faces_v1',
                       [ctypes.c_size_t, index, index, index, index, index, counts, mask, mask, index])


def grow_steep_faces(points, smooth, steep, *, frontier_backend='auto'):
    """Accept steep triangles from the tile-wide boundary in priority order."""
    added = np.zeros(len(steep), dtype=bool)
    if not len(smooth) or not len(steep):
        return added

    keys = edge_keys(steep)
    order = np.argsort(keys, kind='stable')
    ordered = keys[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(keys)]
    unique = ordered[starts[:-1]]
    edge_ids = np.empty(len(keys), dtype=np.intp)
    edge_ids[order] = np.repeat(np.arange(len(unique)), np.diff(starts))
    edge_ids = edge_ids.reshape(-1, 3)
    del keys, ordered

    # Count only edges that a steep candidate could attach to.
    uses = np.zeros(len(unique), dtype=np.uint32)
    for start in range(0, len(smooth), FACE_BATCH):
        keys = edge_keys(smooth[start:start + FACE_BATCH])
        indices = np.minimum(np.searchsorted(unique, keys), len(unique) - 1)
        np.add.at(uses, indices[unique[indices] == keys], 1)

    counts = uses[edge_ids]
    queued = np.any(counts == 1, axis=1) & np.all(counts < 2, axis=1)
    del counts
    if not queued.any():
        return added

    span = np.empty(len(steep))
    rise = np.empty_like(span)
    for start in range(0, len(steep), FACE_BATCH):
        batch = slice(start, start + FACE_BATCH)
        xyz = points[steep[batch]].astype(np.float64)
        xy = xyz[:, :, :2]
        span[batch] = ((xy - np.roll(xy, -1, axis=1))**2).sum(axis=2).max(axis=1)
        rise[batch] = np.ptp(xyz[:, :, 2], axis=1)
    a, b, c = np.sort(steep, axis=1).T
    priority = np.lexsort((c, b, a, rise, span))
    rank = np.empty_like(priority)
    rank[priority] = np.arange(len(priority))
    kernel = steep_face_kernel() if frontier_backend == 'auto' else None
    if kernel is None:
        grow_frontier_python(priority, rank, edge_ids, order, starts, uses, queued, added)
    else:
        heap = np.empty_like(priority)
        kernel(len(priority), priority, rank, edge_ids, order, starts, uses, queued, added, heap)
    return added


def grow_frontier_python(priority, rank, edge_ids, order, starts, uses, queued, added):
    frontier = rank[queued].tolist()
    heapify(frontier)

    while frontier:
        face = priority[heappop(frontier)]
        edges = edge_ids[face]
        a, b, c = edges
        if uses[a] >= 2 or uses[b] >= 2 or uses[c] >= 2:
            continue
        added[face] = True
        for edge in edges:
            uses[edge] += 1
            if uses[edge] == 1:
                for neighbor in order[starts[edge]:starts[edge + 1]] // 3:
                    if not queued[neighbor]:
                        queued[neighbor] = True
                        heappush(frontier, int(rank[neighbor]))


def build_mesh(vertices, info, settings, progress=lambda count, total: None, *, workers=1,
               frontier_backend='auto'):
    if frontier_backend not in ('auto', 'python'):
        raise ValueError('Steep-face backend must be auto or python.')
    if workers < 1:
        raise ValueError('Select at least one triangulation worker.')
    faces = mesh_path(vertices, settings)
    cached = cached_mesh(faces)
    if cached is not None:
        return faces, cached[0]
    try:
        from scipy.spatial import Delaunay, QhullError, cKDTree
    except ImportError as error:
        raise RuntimeError('Building a triangulation requires SciPy in the viewer Python environment.') from error

    index_path = faces.with_suffix('.npz')
    with np.load(vertices.with_suffix('.npz'), allow_pickle=False) as index:
        offsets, low, high = index['offsets'], index['low'], index['high']
    points = np.memmap(vertices, mode='r', dtype=VERTEX, shape=(info['count'],))['xyz']
    origin = np.asarray(info['origin'])
    grid_low = np.asarray(info['bounds'][:2]) - origin[:2]
    grid_high = np.asarray(info['bounds'][3:5]) - origin[:2]
    grid_spacing = np.maximum((grid_high - grid_low) / GRID, 1e-9)
    max_edge = settings['max_edge_length']
    # Include neighboring vertices and their bounded spacing queries.
    halo = 2 * max_edge
    jitter = 1e-10 * max(1., float(np.max(grid_high - grid_low)))
    occupied = offsets[1:] > offsets[:-1]
    face_offsets = np.zeros(GRID * GRID + 1, dtype=np.int64)
    steep_offsets = np.zeros_like(face_offsets)
    face_low = np.full((GRID * GRID, 3), np.inf, dtype=np.float32)
    face_high = np.full_like(face_low, -np.inf)

    def build_block(cell):
        base = grid_low + grid_spacing * (cell % GRID, cell // GRID)
        lower, upper = base - halo - jitter, base + grid_spacing + halo + jitter
        neighbors = np.flatnonzero(occupied & np.all(
            (low[:, :2] <= upper) & (high[:, :2] >= lower), axis=1))
        indices = []
        for block in neighbors:
            start, stop = offsets[block:block+2]
            xy = points[start:stop, :2]
            keep = np.all((xy >= lower) & (xy <= upper), axis=1)
            indices.append(np.flatnonzero(keep) + start)
        if not indices:
            return None
        ids = np.concatenate(indices)
        xyz = points[ids].astype(np.float64)
        smooth, steep = chunk_triangles(xyz, ids, grid_low, grid_spacing, cell, settings,
                                         jitter, Delaunay, QhullError, cKDTree)
        return ids[smooth].astype('<u4'), ids[steep].astype('<u4')

    with tempfile.TemporaryDirectory(dir=vertices.parent, prefix='.mesh-') as folder:
        staged_faces = Path(folder) / 'faces'
        staged_steep = Path(folder) / 'steep'
        staged_index = Path(folder) / 'index.npz'
        total = GRID * GRID + 1
        with (
            staged_faces.open('wb') as output,
            staged_steep.open('wb') as candidates,
            closing(block_results(build_block, workers)) as blocks,
        ):
            for cell, result in enumerate(blocks):
                smooth_count = steep_count = 0
                if result is not None:
                    smooth, steep = result
                    smooth_count, steep_count = len(smooth), len(steep)
                    if smooth_count:
                        smooth.tofile(output)
                        used = points[smooth.ravel()]
                        face_low[cell], face_high[cell] = used.min(axis=0), used.max(axis=0)
                    if steep_count:
                        steep.tofile(candidates)
                face_offsets[cell + 1] = face_offsets[cell] + smooth_count
                steep_offsets[cell + 1] = steep_offsets[cell] + steep_count
                progress(cell + 1, total)
        if face_offsets[-1] and steep_offsets[-1]:
            smooth = np.memmap(staged_faces, mode='r', dtype=FACE, shape=(face_offsets[-1],))
            steep = np.memmap(staged_steep, mode='r', dtype=FACE, shape=(steep_offsets[-1],))
            added = grow_steep_faces(points, smooth, steep, frontier_backend=frontier_backend)
            if added.any():
                staged_faces = Path(folder) / 'combined'
                merged_offsets = np.zeros_like(face_offsets)
                with staged_faces.open('wb') as output:
                    for cell in range(GRID * GRID):
                        start, stop = face_offsets[cell:cell + 2]
                        wall_slice = slice(steep_offsets[cell], steep_offsets[cell + 1])
                        wall = steep[wall_slice][added[wall_slice]]
                        smooth[start:stop].tofile(output)
                        if len(wall):
                            wall.tofile(output)
                            used = points[wall.ravel()]
                            face_low[cell] = np.minimum(face_low[cell], used.min(axis=0))
                            face_high[cell] = np.maximum(face_high[cell], used.max(axis=0))
                        merged_offsets[cell + 1] = merged_offsets[cell] + stop - start + len(wall)
                face_offsets = merged_offsets
            del smooth, steep
        np.savez(staged_index, offsets=face_offsets, low=face_low, high=face_high)
        os.replace(staged_faces, faces)
        os.replace(staged_index, index_path)
        progress(total, total)
    return faces, int(face_offsets[-1])


def chunk_triangles(xyz, ids, grid_low, grid_spacing, cell, settings, jitter, delaunay, qhull_error, tree):
    empty = np.empty((0, 3), dtype=np.intp)
    if len(xyz) < 3:
        return empty, empty
    x, y, z = xyz.T
    order = np.lexsort((ids, z, y, x))
    ordered_xy = xyz[order, :2]
    # A terrain mesh has one height per XY. Keep the lowest measured return at ties.
    unique = order[np.r_[True, np.any(ordered_xy[1:] != ordered_xy[:-1], axis=1)]]
    xy = xyz[unique, :2]
    if len(xy) < 3:
        return empty, empty

    # Use the same tiny perturbation for a vertex in every block to break cocircular ties.
    keys = ids[unique].astype(np.uint64) + np.uint64(0x9e3779b97f4a7c15)
    keys = (keys ^ (keys >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    keys = (keys ^ (keys >> 27)) * np.uint64(0x94d049bb133111eb)
    keys ^= keys >> 31
    noise = np.column_stack((keys >> 32, keys % 2**32))
    shifted = xy - xy[0] + jitter * (noise / 2**32 - .5)
    try:
        triangles = delaunay(shifted).simplices
    except qhull_error:
        if np.linalg.matrix_rank(xy - xy[0]) < 2:
            return empty, empty
        raise
    centroids = xy[triangles].mean(axis=1)
    triangles = triangles[block_ids(centroids, grid_low, grid_spacing) == cell]
    if not len(triangles):
        return empty, empty

    max_edge = settings['max_edge_length']
    ratio = settings['edge_spacing_ratio']
    vertices = xyz[unique[triangles]]
    edges = np.roll(vertices, -1, axis=1) - vertices
    horizontal_sq = np.sum(edges[:, :, :2]**2, axis=2)
    lengths_sq = horizontal_sq + edges[:, :, 2]**2
    area_twice = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    keep = (area_twice != 0) & np.all(horizontal_sq <= max_edge**2, axis=1)
    triangles, lengths_sq, horizontal_sq = triangles[keep], lengths_sq[keep], horizontal_sq[keep]
    if not len(triangles):
        return empty, empty

    # Query only as far as needed to determine whether an edge under the absolute cap passes.
    limit = max_edge / ratio
    neighbors = settings['spacing_neighbors']
    # One-based ranks include the zero-distance query point at rank one.
    ranks = [neighbors // 2 + 2] if neighbors % 2 else [neighbors // 2 + 1, neighbors // 2 + 2]
    ranks = [min(rank, len(xy) + 1) for rank in ranks]
    distances, _ = tree(xy).query(xy, k=ranks, distance_upper_bound=limit)
    spacing = np.mean(np.minimum(distances, limit), axis=1)
    scales = spacing[triangles]
    edge_limits = np.minimum(max_edge, ratio * np.minimum(scales, np.roll(scales, -1, axis=1)))**2
    horizontal_ok = np.all(horizontal_sq <= edge_limits, axis=1)
    smooth = horizontal_ok & np.all(lengths_sq <= edge_limits, axis=1)
    return unique[triangles[smooth]], unique[triangles[horizontal_ok & ~smooth]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vertices', type=Path)
    parser.add_argument('info')
    parser.add_argument('settings')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--frontier-backend', choices=('auto', 'python'), default='auto',
                        help='Use the optional compiled steep-face frontier or force the Python implementation.')
    args = parser.parse_args()
    if not 1 <= args.workers <= available_cores():
        parser.error(f'--workers must be between 1 and {available_cores()}')

    def stop(signum, frame):
        raise InterruptedError('Triangulation cancelled.')

    signal.signal(signal.SIGTERM, stop)
    try:
        def progress(count, total):
            if count % 16 == 0 or count == total:
                print(json.dumps(dict(stage='Triangulating tile', count=count, total=total)), flush=True)

        settings = mesh_settings({'triangulation': json.loads(args.settings)}, 'Triangulation')
        faces, count = build_mesh(args.vertices, json.loads(args.info), settings, progress,
                                  workers=args.workers, frontier_backend=args.frontier_backend)
        print(json.dumps(dict(faces=str(faces), count=count)), flush=True)
    except Exception as error:
        print(json.dumps(dict(error=str(error))), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
