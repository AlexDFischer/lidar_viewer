"""Keep tile coordinates local on disk and select a small rendering neighborhood."""
import numpy as np


def tile_extents(info):
    return np.subtract(info['bounds'][3:], info['bounds'][:3])


def tile_contains_xy(tile, xy):
    return np.all(np.abs(xy - tile['shift'][:2]) <= tile['extents'][:2] / 2)


def tile_matrix(matrix, shift):
    adjusted = matrix.copy()
    adjusted[3] += np.asarray(shift, dtype=float) @ matrix[:3]
    return adjusted


class TileBounds:
    def __init__(self, tiles):
        self.paths = tuple(sorted(tiles))
        self.centers = np.array([tiles[path]['shift'][:2] for path in self.paths]).reshape(-1, 2)
        self.half_sizes = np.array([tiles[path]['extents'][:2] for path in self.paths]).reshape(-1, 2) / 2

    def neighborhood(self, eye, edge_length):
        """Return up to four nearby tiles and whether any tile covers the eye in XY."""
        delta = np.abs(self.centers - eye[:2])
        edges = delta - self.half_sizes
        covered = bool(np.any(np.all(edges <= 0, axis=1)))
        if len(self.paths) <= 1:
            return self.paths, covered
        candidates = np.flatnonzero(np.all(edges < edge_length / 2, axis=1))
        edge_distance = np.sum(np.maximum(edges[candidates], 0)**2, axis=1)
        center_distance = np.sum(delta[candidates]**2, axis=1)
        order = np.lexsort((center_distance, edge_distance))[:4]
        return tuple(self.paths[index] for index in candidates[order]), covered


class ScenePicker:
    """Use the same per-tile pickers and compare their hits in scene coordinates."""

    def __init__(self, payloads, tiles, limit=None, face_tiles=frozenset()):
        self.tiles = tuple((tile, tiles[tile['path']]['shift']) for tile in payloads)
        self.limit = limit
        self.face_tiles = face_tiles

    def hidden_for(self, tile, hidden):
        return frozenset() if tile['path'] in self.face_tiles else hidden

    def local_limit(self, shift):
        if self.limit is None:
            return None
        eye, radius = self.limit
        return eye - shift[:2], radius

    @staticmethod
    def screen_rank(matrix, size, point, pixel):
        clip = np.r_[point, 1] @ matrix
        projected = (clip[:2] / clip[3] * (1, -1) + 1) * (np.asarray(size) / 2)
        delta = projected - pixel
        return float(delta @ delta), float(clip[2] / clip[3])

    def pick(self, matrix, size, pixel, hidden, point_size):
        best = None
        for tile, shift in self.tiles:
            local = tile_matrix(matrix, shift)
            point = tile['picker'].pick(local, size, pixel, self.hidden_for(tile, hidden),
                                       point_size, limit=self.local_limit(shift))
            if point is not None:
                distance, depth = self.screen_rank(local, size, point, pixel)
                hit = distance <= (max(.5, point_size / 2))**2
                rank = (0, depth, distance) if hit else (1, distance, depth)
                if best is None or rank < best[0]:
                    best = rank, point + shift
        return None if best is None else best[1]

    def pick_center(self, matrix, size, hidden, eye, radius):
        best = None
        pixel = np.asarray(size) / 2
        for tile, shift in self.tiles:
            local = tile_matrix(matrix, shift)
            point = tile['picker'].pick_center(local, size, self.hidden_for(tile, hidden), eye - shift, radius,
                                               limit=self.local_limit(shift))
            if point is not None:
                distance, depth = self.screen_rank(local, size, point, pixel)
                offset = point + shift - eye
                rank = (0, float(offset @ offset), distance) if distance <= radius**2 else (1, distance, depth)
                if best is None or rank < best[0]:
                    best = rank, point + shift
        return None if best is None else best[1]

    def select(self, matrix, size, pixel, hidden, radius):
        best = None
        for tile, shift in self.tiles:
            local = tile_matrix(matrix, shift)
            picker = tile['picker']
            vertex = picker.select(local, size, pixel, self.hidden_for(tile, hidden), radius,
                                   limit=self.local_limit(shift))
            if vertex is not None:
                rank = self.screen_rank(local, size, picker.points['xyz'][vertex], pixel)
                if best is None or rank < best[0]:
                    best = rank, (tile, vertex)
        return None if best is None else best[1]
