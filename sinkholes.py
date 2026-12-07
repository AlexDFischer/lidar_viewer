"""Build a minimum-Z DEM, fill depressions, and extract sinkholes for a tile."""
import argparse
import ctypes
from ctypes.util import find_library
from functools import lru_cache
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import numpy as np

from full_resolution import VERTEX
from native_kernel import load_kernel
from sinkhole_colormaps import depth_to_rgb
from spatial_tiles import GRID, Blocks, block_ids
from viewer_config import sinkhole_settings

DEM_VERTEX = np.dtype([('xyz', '<f4', 3), ('rgba', 'u1', 4), ('depth', '<f4')])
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


@lru_cache(maxsize=1)
def _gdal_library():
    bundled = Path(sys.prefix) / 'lib/libgdal.so'
    library = str(bundled) if bundled.is_file() else find_library('gdal')
    if not library:
        raise RuntimeError('GDAL library (libgdal) is unavailable for GeoTIFF export.')
    lib = ctypes.CDLL(library)
    lib.GDALAllRegister()
    for name, restype, argtypes in [
        ('GDALGetDriverByName', ctypes.c_void_p, [ctypes.c_char_p]),
        ('GDALCreate', ctypes.c_void_p,
         [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
          ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]),
        ('GDALSetGeoTransform', ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]),
        ('GDALSetProjection', ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]),
        ('GDALGetRasterBand', ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_int]),
        ('GDALSetRasterNoDataValue', ctypes.c_int, [ctypes.c_void_p, ctypes.c_double]),
        ('GDALRasterIO', ctypes.c_int,
         [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
          ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]),
        ('GDALBuildOverviews', ctypes.c_int,
         [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
          ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_void_p]),
        ('GDALClose', ctypes.c_int, [ctypes.c_void_p]),
    ]:
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    return lib


def write_geotiff(path, dem_z, x_min, y_min, resolution, origin, srs=None):
    """Write a north-up Float32 GeoTIFF DEM in source world coordinates."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = dem_z.shape
    world_z = np.ascontiguousarray(
        (dem_z[::-1, :].astype(np.float64) + float(origin[2])).astype(np.float32)
    )
    geotransform = (ctypes.c_double * 6)(
        float(origin[0]) + float(x_min), float(resolution), 0.0,
        float(origin[1]) + float(y_min) + ny * float(resolution), 0.0, -float(resolution),
    )
    wkt = ''
    if isinstance(srs, dict):
        wkt = srs.get('compoundwkt') or srs.get('horizontal') or srs.get('wkt') or ''

    lib = _gdal_library()
    driver = lib.GDALGetDriverByName(b'GTiff')
    if not driver:
        raise RuntimeError('GDAL GTiff driver is unavailable.')
    options = (ctypes.c_char_p * 4)(b'COMPRESS=DEFLATE', b'TILED=YES', b'PREDICTOR=3', None)

    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.tif-') as folder:
        staged = Path(folder) / 'dem.tif'
        dataset = lib.GDALCreate(driver, str(staged).encode('utf-8'), nx, ny, 1, 6, options)
        if not dataset:
            raise RuntimeError(f'GDAL could not create GeoTIFF at {path}.')
        try:
            if lib.GDALSetGeoTransform(dataset, geotransform) != 0:
                raise RuntimeError(f'GDAL could not set GeoTransform for {path}.')
            if wkt:
                if lib.GDALSetProjection(dataset, wkt.encode('utf-8')) != 0:
                    fallback = (srs.get('horizontal') or srs.get('wkt') or '') if isinstance(srs, dict) else ''
                    if fallback and fallback != wkt:
                        lib.GDALSetProjection(dataset, fallback.encode('utf-8'))
            band = lib.GDALGetRasterBand(dataset, 1)
            if not band:
                raise RuntimeError(f'GDAL could not access raster band for {path}.')
            if lib.GDALSetRasterNoDataValue(band, float('nan')) != 0:
                raise RuntimeError(f'GDAL could not set NoData value for {path}.')
            if lib.GDALRasterIO(band, 1, 0, 0, nx, ny, world_z.ctypes.data, nx, ny, 6, 0, 0) != 0:
                raise RuntimeError(f'GDAL failed writing raster data for {path}.')
        except Exception:
            lib.GDALClose(dataset)
            raise
        if lib.GDALClose(dataset) != 0:
            raise RuntimeError(f'GDAL failed closing GeoTIFF {path}.')
        os.replace(staged, path)
    return path


def compute_hillshade(dem_z, dem_depth, resolution, settings):
    """Compute a north-up RGB hillshade (Horn's method) with sinkholes colored by log depth."""
    z_north = dem_z[::-1, :]
    depth_north = dem_depth[::-1, :]
    nodata = np.isnan(z_north)
    z_filled = np.where(nodata, 0.0, z_north).astype(np.float64)
    padded = np.pad(z_filled, 1, mode='edge')

    a, b, c = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    d, f = padded[1:-1, :-2], padded[1:-1, 2:]
    g, h, i = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]

    z_factor = float(settings.get('hillshade_z_factor', 1.0))
    cell_size = float(resolution)
    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * cell_size) * z_factor
    dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * cell_size) * z_factor

    zenith_rad = math.radians(90.0 - float(settings.get('hillshade_altitude', 30.0)))
    azimuth_rad = math.radians(360.0 - float(settings.get('hillshade_azimuth', 315.0)) + 90.0)

    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect_rad = np.arctan2(dz_dy, -dz_dx)
    val = (math.cos(zenith_rad) * np.cos(slope_rad)
           + math.sin(zenith_rad) * np.sin(slope_rad) * np.cos(azimuth_rad - aspect_rad))
    shade = np.clip(255.0 * (val + 1.0) / 2.0, 0.0, 255.0).astype(np.uint8)
    shade[nodata] = 0

    rgb = np.repeat(shade[:, :, None], 3, axis=2)
    sink_mask = (~nodata) & (depth_north > 0.0)
    if np.any(sink_mask):
        rgb[sink_mask] = depth_to_rgb(
            depth_north[sink_mask],
            settings['min_depth_for_colormap'],
            settings['max_depth_for_colormap'],
            settings['colormap'],
        )
    return rgb


def write_hillshade_geotiff(path, rgb, x_min, y_min, resolution, origin, srs=None,
                            overview_levels=(2, 4, 8, 16, 32)):
    """Write a north-up 3-band uint8 RGB GeoTIFF hillshade with optional overviews."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = rgb.shape[:2]
    geotransform = (ctypes.c_double * 6)(
        float(origin[0]) + float(x_min), float(resolution), 0.0,
        float(origin[1]) + float(y_min) + ny * float(resolution), 0.0, -float(resolution),
    )
    wkt = ''
    if isinstance(srs, dict):
        wkt = srs.get('compoundwkt') or srs.get('horizontal') or srs.get('wkt') or ''

    lib = _gdal_library()
    driver = lib.GDALGetDriverByName(b'GTiff')
    if not driver:
        raise RuntimeError('GDAL GTiff driver is unavailable.')
    options = (ctypes.c_char_p * 4)(b'COMPRESS=DEFLATE', b'TILED=YES', b'PHOTOMETRIC=RGB', None)

    with tempfile.TemporaryDirectory(dir=path.parent, prefix='.hillshade-') as folder:
        staged = Path(folder) / 'hillshade.tif'
        dataset = lib.GDALCreate(driver, str(staged).encode('utf-8'), nx, ny, 3, 1, options)
        if not dataset:
            raise RuntimeError(f'GDAL could not create hillshade GeoTIFF at {path}.')
        try:
            if lib.GDALSetGeoTransform(dataset, geotransform) != 0:
                raise RuntimeError(f'GDAL could not set GeoTransform for {path}.')
            if wkt:
                if lib.GDALSetProjection(dataset, wkt.encode('utf-8')) != 0:
                    fallback = (srs.get('horizontal') or srs.get('wkt') or '') if isinstance(srs, dict) else ''
                    if fallback and fallback != wkt:
                        lib.GDALSetProjection(dataset, fallback.encode('utf-8'))
            for channel in range(3):
                band = lib.GDALGetRasterBand(dataset, channel + 1)
                if not band:
                    raise RuntimeError(f'GDAL could not access raster band {channel + 1} for {path}.')
                plane = np.ascontiguousarray(rgb[:, :, channel], dtype=np.uint8)
                if lib.GDALRasterIO(band, 1, 0, 0, nx, ny, plane.ctypes.data, nx, ny, 1, 0, 0) != 0:
                    raise RuntimeError(f'GDAL failed writing hillshade band {channel + 1} for {path}.')
            levels = [int(level) for level in (overview_levels or ()) if int(level) >= 2]
            if levels:
                c_levels = (ctypes.c_int * len(levels))(*levels)
                if lib.GDALBuildOverviews(dataset, b'AVERAGE', len(levels), c_levels, 0, None, None, None) != 0:
                    raise RuntimeError(f'GDAL failed building overviews for {path}.')
        except Exception:
            lib.GDALClose(dataset)
            raise
        if lib.GDALClose(dataset) != 0:
            raise RuntimeError(f'GDAL failed closing hillshade GeoTIFF {path}.')
        os.replace(staged, path)
    return path


def build_hillshade(vertices, info, settings, hillshade_folder, progress=lambda stage, done, total: None,
                    *, dem_folder=None, tile_name=None, srs=None):
    """Ensure the tile's DEM exists and export a sinkhole-highlighted RGB hillshade GeoTIFF."""
    target, sinkhole_count, triangle_count = build_dem(
        vertices, info, settings, progress, dem_folder=dem_folder, tile_name=tile_name, srs=srs,
    )
    data = load_dem_data(target)
    progress('Generating hillshade', 0, 0)
    rgb = compute_hillshade(data['dem_z'], data['dem_depth'], data['resolution'], settings)
    out_path = Path(hillshade_folder) / f'{tile_name or Path(vertices).stem}_hillshade.tif'
    progress('Exporting hillshade GeoTIFF', 0, 0)
    write_hillshade_geotiff(
        out_path, rgb, data['x_min'], data['y_min'], data['resolution'], info['origin'],
        srs=srs, overview_levels=settings.get('hillshade_overview_levels', (2, 4, 8, 16, 32)),
    )
    return target, sinkhole_count, triangle_count, out_path


def find_qgis_python_executable():
    """Return the system/QGIS Python executable so QGIS scripts avoid Pixi's interpreter."""
    if sys.platform == 'linux':
        for qgis_dir in ('/usr/share/qgis/python', '/usr/lib/python3/dist-packages', '/usr/lib/qgis/python'):
            if os.path.isdir(qgis_dir) and os.path.isfile('/usr/bin/python3'):
                return '/usr/bin/python3'
        if os.path.isfile('/usr/bin/python3'):
            return '/usr/bin/python3'
    elif sys.platform == 'darwin':
        for app_dir in ('/Applications/QGIS.app', '/Applications/QGIS-LTR.app'):
            candidate = Path(app_dir) / 'Contents/MacOS/bin/python3'
            if candidate.is_file():
                return str(candidate)
    elif sys.platform == 'win32':
        matches = sorted(glob.glob(r'C:/Program Files/QGIS */apps/Python*/python.exe'), reverse=True)
        if matches:
            return matches[0]
    return sys.executable


def sanitized_qgis_env(base_env=None):
    """Strip Pixi/conda variables so QGIS's Python does not load Pixi's GDAL/PROJ/Qt libs."""
    env = dict(os.environ if base_env is None else base_env)
    for key in (
        'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH', 'GDAL_DATA', 'GDAL_DRIVER_PATH',
        'PROJ_DATA', 'PROJ_LIB', 'PYTHONPATH', 'PYTHONHOME',
        'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'CONDA_SHLVL',
        'PIXI_ENVIRONMENT_NAME', 'PIXI_PROJECT_ROOT', 'PIXI_IN_SHELL',
    ):
        env.pop(key, None)

    prefix_bin = str((Path(sys.prefix) / 'bin').resolve())
    if 'PATH' in env:
        parts = [part for part in env['PATH'].split(os.pathsep) if part and part != prefix_bin]
        env['PATH'] = os.pathsep.join(parts)

    if sys.platform == 'linux':
        grass_libs = sorted(glob.glob('/usr/lib/grass*/lib'))
        if grass_libs:
            env['LD_LIBRARY_PATH'] = grass_libs[-1]
        env['GDAL_DRIVER_PATH'] = ''
    return env


def run_hillshade_script(script_path, hillshade_path, *, python_executable=None):
    """Run the user-configured post-hillshade Python script with the new GeoTIFF path."""
    script = Path(script_path)
    if not script.is_file():
        raise RuntimeError(f'Hillshade script not found: {script}')
    python_exe = python_executable or find_qgis_python_executable()
    result = subprocess.run(
        [python_exe, str(script), str(hillshade_path)],
        env=sanitized_qgis_env(),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        details = (result.stderr or result.stdout or '').strip()
        raise RuntimeError(
            f'Hillshade script {script.name} failed (exit {result.returncode})'
            + (f': {details}' if details else '.')
        )
    return result


def build_dem(vertices, info, settings, progress=lambda stage, done, total: None,
              *, dem_folder=None, tile_name=None, srs=None):
    """Build and cache a tile's DEM and sinkhole depth grid."""
    vertices = Path(vertices)
    target = dem_path(vertices, settings)
    cached = cached_dem(target)
    if cached is not None:
        if dem_folder is not None:
            tif_path = Path(dem_folder) / f'{tile_name or vertices.stem}.tif'
            if not tif_path.is_file():
                data = load_dem_data(target)
                progress('Exporting GeoTIFF', 0, 0)
                write_geotiff(
                    tif_path, data['dem_z'], data['x_min'], data['y_min'],
                    data['resolution'], info['origin'], srs=srs,
                )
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
    if dem_folder is not None:
        tif_path = Path(dem_folder) / f'{tile_name or vertices.stem}.tif'
        progress('Exporting GeoTIFF', 0, 0)
        write_geotiff(tif_path, dem_z, x_min, y_min, resolution, info['origin'], srs=srs)
    return target, sinkhole_count, triangle_count


def build_dem_mesh(dem_z, dem_cls, dem_depth, x_min, y_min, resolution, palette_rgba, settings,
                   class_counts=None):
    """Triangulate adjacent valid DEM cells into 32x32 spatial blocks with flat class RGB and per-vertex depth."""
    ny, nx = dem_z.shape
    offsets = np.zeros(GRID * GRID + 1, dtype=np.int64)
    low = np.full((GRID * GRID, 3), np.inf, dtype=np.float32)
    high = np.full((GRID * GRID, 3), -np.inf, dtype=np.float32)
    if ny < 2 or nx < 2:
        return np.empty(0, dtype=DEM_VERTEX), 0, Blocks(offsets, low, high)

    valid = ~np.isnan(dem_z)
    triangle_count = count_dem_triangles(valid)
    if triangle_count == 0:
        return np.empty(0, dtype=DEM_VERTEX), 0, Blocks(offsets, low, high)

    if class_counts is None or not np.any(class_counts):
        counts = np.bincount(dem_cls[valid], minlength=256)
    else:
        counts = np.asarray(class_counts, dtype=np.int64)
    rarity_rank = np.argsort(np.argsort(counts, kind='stable'))
    palette_rgb = np.frombuffer(palette_rgba, dtype=np.uint8).reshape(256, 4)[:, :3]

    xs = (x_min + (np.arange(nx, dtype=np.float64) + 0.5) * resolution).astype(np.float32)
    ys = (y_min + (np.arange(ny, dtype=np.float64) + 0.5) * resolution).astype(np.float32)

    verts = np.empty((triangle_count, 3), dtype=DEM_VERTEX)
    row_edges = np.linspace(0, ny - 1, GRID + 1, dtype=np.int64)
    col_edges = np.linspace(0, nx - 1, GRID + 1, dtype=np.int64)
    cursor = 0

    for br in range(GRID):
        r0, r1 = int(row_edges[br]), int(row_edges[br + 1])
        for bc in range(GRID):
            block = br * GRID + bc
            c0, c1 = int(col_edges[bc]), int(col_edges[bc + 1])
            if r1 <= r0 or c1 <= c0:
                offsets[block + 1] = cursor
                continue

            bv = valid[r0:r1 + 1, c0:c1 + 1]
            v00, v01, v10, v11 = bv[:-1, :-1], bv[:-1, 1:], bv[1:, :-1], bv[1:, 1:]
            bnx = c1 - c0 + 1

            parts = []
            c4_r, c4_c = np.nonzero(v00 & v01 & v10 & v11)
            if len(c4_r):
                idx = c4_r.astype(np.int32) * bnx + c4_c.astype(np.int32)
                parts.append(np.column_stack((idx, idx + 1, idx + bnx + 1)))
                parts.append(np.column_stack((idx, idx + bnx + 1, idx + bnx)))
            for mask, d0, d1, d2 in (
                (v00 & v01 & v10 & ~v11, 0, 1, bnx),
                (v00 & v01 & ~v10 & v11, 0, 1, bnx + 1),
                (v00 & ~v01 & v10 & v11, 0, bnx + 1, bnx),
                (~v00 & v01 & v10 & v11, 1, bnx + 1, bnx),
            ):
                mr, mc = np.nonzero(mask)
                if len(mr):
                    idx = mr.astype(np.int32) * bnx + mc.astype(np.int32)
                    parts.append(np.column_stack((idx + d0, idx + d1, idx + d2)))

            if not parts:
                offsets[block + 1] = cursor
                continue

            faces = parts[0] if len(parts) == 1 else np.vstack(parts)
            n_tri = len(faces)
            bz = dem_z[r0:r1 + 1, c0:c1 + 1].ravel()
            bcls = dem_cls[r0:r1 + 1, c0:c1 + 1].ravel()
            bdep = dem_depth[r0:r1 + 1, c0:c1 + 1].ravel()

            fc = bcls[faces]
            a, b, c = fc.T
            win_cls = c.copy()
            ab_only = (a == b) & (a != c)
            win_cls[ab_only] = a[ab_only]
            distinct = (a != b) & (a != c) & (b != c)
            if np.any(distinct):
                d_fc = fc[distinct]
                winner_col = rarity_rank[d_fc].argmin(axis=1)
                win_cls[distinct] = d_fc[np.arange(len(d_fc)), winner_col]

            face_depths = np.full((n_tri, 3), -1.0, dtype=np.float32)
            fd = bdep[faces]
            in_sink = np.any(fd > 0.0, axis=1)
            if np.any(in_sink):
                sink_fd = fd[in_sink]
                sink_z = bz[faces[in_sink]]
                spill = np.where(sink_fd > 0.0, sink_z + sink_fd, -np.inf).max(axis=1, keepdims=True)
                face_depths[in_sink] = (spill - sink_z).astype(np.float32)

            bxs = xs[c0:c1 + 1]
            bys = ys[r0:r1 + 1]
            out = verts[cursor:cursor + n_tri]
            out['xyz'][:, :, 0] = bxs[faces % bnx]
            out['xyz'][:, :, 1] = bys[faces // bnx]
            out['xyz'][:, :, 2] = bz[faces]
            out['rgba'][:, :, :3] = palette_rgb[win_cls][:, None, :]
            out['rgba'][:, :, 3] = 255
            out['depth'] = face_depths

            pts = out['xyz'].reshape(-1, 3)
            low[block] = pts.min(axis=0)
            high[block] = pts.max(axis=0)
            cursor += n_tri
            offsets[block + 1] = cursor

    return verts.reshape(-1), triangle_count, Blocks(offsets, low, high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vertices', type=Path)
    parser.add_argument('info')
    parser.add_argument('settings')
    parser.add_argument('--dem-folder', type=Path)
    parser.add_argument('--hillshade-folder', type=Path)
    parser.add_argument('--hillshade-script', type=Path)
    parser.add_argument('--tile-name')
    parser.add_argument('--srs')
    args = parser.parse_args()

    def stop(signum, frame):
        raise InterruptedError('DEM extraction cancelled.')

    signal.signal(signal.SIGTERM, stop)
    try:
        def progress(stage, count, total):
            print(json.dumps(dict(stage=stage, count=count, total=total)), flush=True)

        settings = sinkhole_settings({'sinkhole_extraction': json.loads(args.settings)}, 'Sinkhole extraction')
        srs = json.loads(args.srs) if args.srs else None
        if args.hillshade_folder is not None:
            path, sinkhole_count, triangle_count, hillshade_path = build_hillshade(
                args.vertices, json.loads(args.info), settings, args.hillshade_folder, progress,
                dem_folder=args.dem_folder, tile_name=args.tile_name, srs=srs,
            )
            payload = dict(
                dem=str(path), sinkholes=sinkhole_count, triangles=triangle_count,
                hillshade=str(hillshade_path),
            )
            if args.hillshade_script is not None:
                progress('Running hillshade script', 0, 0)
                run_hillshade_script(args.hillshade_script, hillshade_path)
                payload['hillshade_script'] = str(args.hillshade_script)
            print(json.dumps(payload), flush=True)
        else:
            path, sinkhole_count, triangle_count = build_dem(
                args.vertices, json.loads(args.info), settings, progress,
                dem_folder=args.dem_folder, tile_name=args.tile_name, srs=srs,
            )
            print(json.dumps(dict(dem=str(path), sinkholes=sinkhole_count, triangles=triangle_count)), flush=True)
    except Exception as error:
        print(json.dumps(dict(error=str(error))), flush=True)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
