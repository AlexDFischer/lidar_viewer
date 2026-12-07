"""Prepare a tile in the Python environment that has PDAL."""
import argparse
import json
from pathlib import Path
import signal
import sys

import pdal

from terrain.full_resolution import prepare
from terrain.gps_time import format_gps_time
from terrain.las_header import header, point_cloud_path, source_version
from terrain.local_tiles import catalog_local_tiles
from terrain.spatial_tiles import prepare_spatial


def send(**message):
    print(json.dumps(message), flush=True)


def read_point(path, row):
    pipeline = pdal.Pipeline(json.dumps([{
        'type': 'readers.las', 'filename': str(path),
        'start': row, 'count': 1, 'use_eb_vlr': True, 'nosrs': True,
    }]))
    if pipeline.execute() != 1:
        raise ValueError(f'Could not read source record {row:,}.')
    records, = pipeline.arrays
    return {name: records[name][0].item() for name in records.dtype.names}


def tile_srs(path):
    try:
        return pdal.Pipeline(json.dumps([{
            'type': 'readers.las', 'filename': str(path)
        }])).quickinfo.get('readers.las', {}).get('srs', {})
    except RuntimeError:
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tile', type=Path, nargs='?')
    parser.add_argument('cache_dir', type=Path)
    parser.add_argument('--point-index', type=int)
    parser.add_argument('--source-version')
    parser.add_argument('--catalog', type=Path, nargs='+')
    parser.add_argument('--local-search')
    args = parser.parse_args()

    def stop(signum, frame):
        raise InterruptedError('Tile loading cancelled.')

    signal.signal(signal.SIGTERM, stop)
    try:
        if args.local_search is not None:
            query = json.loads(args.local_search)
            send(tiles=catalog_local_tiles(args.cache_dir, query['directories'], tile_srs,
                                           xy=query.get('xy'), signature=query.get('crs'),
                                           include_remembered=query.get('include_remembered', True)))
            return 0
        if args.catalog:
            tiles, errors = [], []
            for candidate in args.catalog:
                try:
                    path = point_cloud_path(candidate)
                    tiles.append(dict(path=str(path), info=header(path), srs=tile_srs(path)))
                except (OSError, ValueError) as error:
                    errors.append(f'{candidate.name}: {error}')
            send(tiles=tiles, errors=errors)
            return 0
        if args.tile is None:
            raise ValueError('A LAS/LAZ file is required.')
        path = point_cloud_path(args.tile)
        version = source_version(path)
        if args.point_index is not None:
            if args.source_version is not None and version != args.source_version:
                raise ValueError('The source file changed. Reopen the tile to inspect its points.')
            fields = read_point(path, args.point_index)
            message = {'fields': fields}
            if 'GpsTime' in fields:
                offset = header(path)['gps_time_offset']
                message['gps_time_utc'] = format_gps_time(fields['GpsTime'], offset)
            if source_version(path) != version:
                raise ValueError('The source file changed. Reopen the tile to inspect its points.')
            send(**message)
            return 0
        source, info, _ = prepare(
            path, args.cache_dir, lambda count, total: send(stage='Decoding LAZ', count=count, total=total))
        vertices, _, _ = prepare_spatial(
            source, info, lambda count, total: send(stage='Indexing points', count=count, total=total))
        srs = tile_srs(path)
        if source_version(path) != version:
            raise ValueError('The source file changed while opening the tile.')
        send(path=str(path), vertices=str(vertices), info=info, srs=srs, source_version=version)
        return 0
    except Exception as exc:
        send(error=str(exc))
        return 1


if __name__ == '__main__':
    sys.exit(main())
