"""Group a full-resolution tile into contiguous GPU ranges for view culling."""
from contextlib import nullcontext
import os
from pathlib import Path
import tempfile

import numpy as np

from terrain.full_resolution import CHUNK_POINTS, HEADER_BYTES, VERTEX
from terrain.minimap import clip_planes

GRID = 32


def block_ids(xyz, low, spacing):
    cells = np.floor((xyz[:, :2] - low) / spacing).astype(np.int32)
    np.clip(cells, 0, GRID - 1, out=cells)
    return cells[:, 1] * GRID + cells[:, 0]


def source_rows_path(vertices):
    return vertices.with_suffix('.rows')


def source_row_dtype(total):
    return np.dtype('<u4' if total <= 2**32 else '<u8')


def spatial_path(source):
    return source.with_suffix('.grid-v1.bin')


def prepare_spatial(source, info, progress=lambda count, total: None):
    """Build a spatial cache with a source record number for each reordered vertex."""
    destination = spatial_path(source)
    index = destination.with_suffix('.npz')
    total = info['count']
    rows = source_rows_path(destination)
    row_dtype = source_row_dtype(total)
    reuse = index.exists() and destination.exists() and destination.stat().st_size == total * VERTEX.itemsize
    if reuse:
        with np.load(index, allow_pickle=False) as saved:
            offsets, low, high = saved['offsets'], saved['low'], saved['high']
        if rows.exists() and rows.stat().st_size == total * row_dtype.itemsize:
            return destination, Blocks(offsets, low, high), True

    points = np.memmap(source, mode='r', offset=HEADER_BYTES, dtype=VERTEX, shape=(total,))
    local_low = np.subtract(info['bounds'][:3], info['origin'])
    local_high = np.subtract(info['bounds'][3:], info['origin'])
    spacing = np.maximum((local_high[:2] - local_low[:2]) / GRID, 1e-9)
    if not reuse:
        counts = np.zeros(GRID * GRID, dtype=np.int64)
        for start in range(0, total, CHUNK_POINTS):
            ids = block_ids(points['xyz'][start:start+CHUNK_POINTS], local_low[:2], spacing)
            counts += np.bincount(ids, minlength=len(counts))
            progress(start + len(ids), 2 * total)
        offsets = np.r_[0, counts.cumsum()]
        low = np.full((len(counts), 3), np.inf, dtype=np.float32)
        high = np.full_like(low, -np.inf)
    cursor = offsets[:-1].copy()
    with tempfile.TemporaryDirectory(dir=source.parent, prefix='.grid-') as work:
        vertices = Path(work) / 'vertices'
        staged_index = Path(work) / 'index.npz'
        staged_rows = Path(work) / 'rows'
        with staged_rows.open('wb') as row_file, (nullcontext() if reuse else vertices.open('wb')) as file:
            row_file.truncate(total * row_dtype.itemsize)
            if file is not None:
                file.truncate(total * VERTEX.itemsize)
            for start in range(0, total, CHUNK_POINTS):
                chunk = points[start:start+CHUNK_POINTS]
                ids = block_ids(chunk['xyz'], local_low[:2], spacing)
                order = np.argsort(ids, kind='stable')
                original_rows = (order + start).astype(row_dtype)
                sorted_ids = ids[order]
                starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1]
                ends = np.r_[starts[1:], len(chunk)]
                cells = sorted_ids[starts]
                if file is not None:
                    ordered = chunk[order]
                    low[cells] = np.minimum(low[cells], np.minimum.reduceat(ordered['xyz'], starts, axis=0))
                    high[cells] = np.maximum(high[cells], np.maximum.reduceat(ordered['xyz'], starts, axis=0))
                for cell, first, end in zip(cells, starts, ends):
                    if file is not None:
                        file.seek(int(cursor[cell]) * VERTEX.itemsize)
                        file.write(memoryview(ordered[first:end]).cast('B'))
                    row_file.seek(int(cursor[cell]) * row_dtype.itemsize)
                    row_file.write(memoryview(original_rows[first:end]).cast('B'))
                    cursor[cell] += end - first
                progress(start + len(chunk) + (0 if reuse else total), total if reuse else 2 * total)
        if not np.array_equal(cursor, offsets[1:]):
            raise RuntimeError('Spatial cache did not account for every point')
        if not reuse:
            np.savez(staged_index, offsets=offsets, low=low, high=high)
            os.replace(vertices, destination)
            os.replace(staged_index, index)
        os.replace(staged_rows, rows)
    return destination, Blocks(offsets, low, high), reuse


class Blocks:
    def __init__(self, offsets, low, high):
        occupied = np.diff(offsets) > 0
        self.starts = offsets[:-1][occupied]
        self.ends = offsets[1:][occupied]
        # Use float64 for conservative bounds against the float32 shader transform.
        low, high = low[occupied].astype(float), high[occupied].astype(float)
        self.centers = (low + high) / 2
        self.radii = (high - low) / 2

    def nearest_xy_ranges(self, xy):
        delta = np.maximum(np.abs(self.centers[:, :2] - xy) - self.radii[:, :2], 0)
        limits = np.sum(delta**2, axis=1)
        for block in np.argsort(limits, kind='stable'):
            yield limits[block], int(self.starts[block]), int(self.ends[block] - self.starts[block])

    def visible_blocks(self, camera, limit=None):
        planes = clip_planes(camera)
        normals = planes[:3]
        offsets = planes[3]
        centers = self.centers @ normals + offsets
        radii = self.radii @ np.abs(normals)
        # Account for rounding in both clip-coordinate calculations on the GPU.
        camera = camera.astype(float)
        terms = (np.abs(self.centers) + self.radii) @ np.abs(camera[:3]) + np.abs(camera[3])
        margin = (np.tile(terms[:, :3], (1, 2)) + terms[:, 3:4] + 1) * (8 * np.finfo(np.float32).eps)
        visible = np.all(centers - radii <= margin, axis=1)
        if limit is not None:
            eye, radius = limit
            delta = np.maximum(np.abs(self.centers[:, :2] - eye) - self.radii[:, :2], 0)
            # Leave a small margin for the float32 radius test in the shaders.
            visible &= np.sum(delta**2, axis=1) <= (radius * (1 + 8 * np.finfo(np.float32).eps))**2
        return visible

    def nearest_screen_ranges(self, camera, size, pixel, limit=None):
        """Yield visible blocks in order of their minimum possible pixel distance."""
        visible = np.flatnonzero(self.visible_blocks(camera, limit))
        if not len(visible):
            return
        cube = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        centers, radii = self.centers[visible], self.radii[visible]
        corners = centers[:, None] + radii[:, None] * cube
        camera = camera.astype(float)
        clip = corners @ camera[:3] + camera[3]
        # Bound float32 projection error. If a block crosses the eye plane,
        # its projected bounds are unbounded, so it must be considered first.
        error = ((np.abs(centers) + radii) @ np.abs(camera[:3]) + np.abs(camera[3]) + 1)
        error *= 8 * np.finfo(np.float32).eps
        lower_w = clip[:, :, 3] - error[:, 3:4]
        safe = np.all(lower_w > 0, axis=1)
        limits = np.zeros(len(visible))
        if safe.any():
            projection = clip[safe, :, :2] / clip[safe, :, 3:4]
            err = error[safe, None, :]
            margin = (err[:, :, :2] + np.abs(projection) * err[:, :, 3:4]) / lower_w[safe, :, None]
            screen = (projection * (1, -1) + 1) * (np.asarray(size) / 2)
            margin *= np.asarray(size) / 2
            low = (screen - margin).min(axis=1)
            high = (screen + margin).max(axis=1)
            delta = np.maximum(np.maximum(low - pixel, pixel - high), 0)
            limits[safe] = np.sum(delta**2, axis=1)
        for i in np.argsort(limits, kind='stable'):
            block = visible[i]
            yield limits[i], int(self.starts[block]), int(self.ends[block] - self.starts[block])

    def visible_ranges(self, camera, limit=None):
        keep = self.visible_blocks(camera, limit)
        starts, ends = self.starts[keep], self.ends[keep]
        if not len(starts):
            return []
        # Merge adjacent visible ranges so the fitted view is still one draw call.
        breaks = np.flatnonzero(starts[1:] != ends[:-1]) + 1
        first = starts[np.r_[0, breaks]]
        last = ends[np.r_[breaks - 1, len(ends) - 1]]
        return [(int(a), int(b - a)) for a, b in zip(first, last)]
