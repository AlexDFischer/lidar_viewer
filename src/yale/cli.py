"""Headless CLI and top-level command dispatcher for YALE."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sqlite3
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = REPO_ROOT / 'settings.yaml'


def _load_cli_settings(settings_path: Path | None):
    from yale.viewer_config import read_settings

    if settings_path is not None:
        resolved = settings_path.expanduser().resolve()
        content = read_settings(resolved, allow_empty=True)
        return resolved, content
    if DEFAULT_SETTINGS_PATH.is_file():
        return DEFAULT_SETTINGS_PATH, read_settings(DEFAULT_SETTINGS_PATH, allow_empty=True)
    return DEFAULT_SETTINGS_PATH, {}


def _run_aws_login(args):
    from yale.aws_credentials import CredentialError, login

    try:
        credentials = login(
            args.profile,
            identity_center=args.sso,
            region=args.region,
            save=not args.no_save_profile,
        )
    except KeyboardInterrupt:
        print('YALE: AWS sign-in cancelled.', file=sys.stderr)
        return 130
    except (CredentialError, OSError) as error:
        message = str(error) if isinstance(error, CredentialError) else 'Could not save the AWS profile preference.'
        print(f'YALE: {message}', file=sys.stderr)
        return 1

    message = f'Credentials available from {credentials.source}.'
    if credentials.expires:
        message += f' Current session expires {credentials.expires}.'
    print(message)
    return 0


def _run_aws(argv):
    parser = argparse.ArgumentParser(
        prog='yale aws',
        description='AWS credentials and sign-in.',
    )
    subparsers = parser.add_subparsers(dest='aws_command', metavar='COMMAND', required=True)

    login_parser = subparsers.add_parser(
        'login',
        help='Sign in to AWS via the AWS CLI and verify credentials',
        description='Sign in to AWS via the AWS CLI and verify credentials.',
    )
    login_parser.add_argument(
        '--profile',
        help="AWS CLI profile name (defaults to AWS_PROFILE, saved profile, or 'lidar-viewer')",
    )
    login_parser.add_argument(
        '--sso',
        action='store_true',
        help='Use IAM Identity Center (aws sso login) instead of console sign-in',
    )
    login_parser.add_argument(
        '--region',
        help="AWS region for console sign-in (defaults to AWS_REGION, AWS_DEFAULT_REGION, or 'us-east-1')",
    )
    login_parser.add_argument(
        '--no-save-profile',
        action='store_true',
        help="Do not save the selected profile as YALE's default",
    )
    login_parser.set_defaults(handler=_run_aws_login)

    args = parser.parse_args(argv)
    if args.sso and args.region is not None:
        login_parser.error('--region cannot be used with --sso')
    return args.handler(args)


def _format_size(size_bytes):
    if size_bytes is None:
        return 'unknown size'
    return f'{size_bytes / 1024**2:,.1f} MiB'


def _run_download_point_clouds(argv):
    from http.client import HTTPException
    from yale.downloads import (
        FREE_PROVIDER, PAID_PROVIDER, PROVIDERS, DownloadError, filter_tiles_for_points,
        paid_estimate, paid_ledger, parse_wgs84_point, query_bounds_for_points,
    )
    from yale.viewer_config import default_folder, download_settings

    parser = argparse.ArgumentParser(
        prog='yale download-point-clouds',
        description=(
            'Search and download USGS LiDAR point clouds covering 1 WGS 84 point, '
            'a 2-point rectangle, or a 3+ point polygon.'
        ),
    )
    parser.add_argument(
        'points',
        nargs='+',
        metavar='POINT',
        help='WGS 84 coordinate(s) as "lat, lon" (1 = point, 2 = rectangle, 3+ = polygon)',
    )
    parser.add_argument(
        '--settings',
        type=Path,
        help='Path to a settings.yaml file (defaults to YALE global settings)',
    )
    parser.add_argument(
        '-m', '--method',
        choices=(FREE_PROVIDER, PAID_PROVIDER),
        help='Override download method from settings',
    )
    parser.add_argument(
        '-o', '--output-dir',
        type=Path,
        help='Destination directory for downloaded LAS/LAZ files (defaults to default_folder in settings)',
    )
    parser.add_argument(
        '--radius-km',
        type=float,
        help='Search radius in km around a single point (only valid with 1 point)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='List matching tiles and estimated cost without downloading',
    )
    parser.add_argument(
        '-y', '--yes',
        action='store_true',
        help='Skip confirmation prompt for paid AWS Requester Pays downloads',
    )
    args = parser.parse_args(argv)

    try:
        points = [parse_wgs84_point(raw) for raw in args.points]
        bounds = query_bounds_for_points(points, radius_km=args.radius_km)
        settings_path, content = _load_cli_settings(args.settings)
        dl_settings = download_settings(content, str(settings_path))
        method = args.method or dl_settings['point_cloud_method']
        output_dir = (
            args.output_dir.expanduser().resolve()
            if args.output_dir is not None
            else default_folder(content, settings_path)
        )

        if method == PAID_PROVIDER:
            paid_ledger().configure({
                'monthly_usd': dl_settings['aws_monthly_usd_limit'],
                'monthly_gib': dl_settings['aws_monthly_gib_limit'],
                'usd_per_gib': dl_settings['aws_usd_per_gib'],
            })

        provider = PROVIDERS[method]()
        print(f'Searching via {provider.label}...', file=sys.stderr)
        tiles, truncated = provider.search(bounds)
        tiles = filter_tiles_for_points(tiles, points, radius_km=args.radius_km)
    except KeyboardInterrupt:
        print('YALE: Download cancelled.', file=sys.stderr)
        return 130
    except (ValueError, OSError, HTTPException, sqlite3.Error) as error:
        print(f'YALE: {error}', file=sys.stderr)
        return 1

    if truncated:
        print('Warning: USGS search results were truncated; narrow your search area if tiles are missing.',
              file=sys.stderr)

    if not tiles:
        print('No matching point cloud tiles found.', file=sys.stderr)
        return 0

    print(f'Found {len(tiles)} tile(s):', file=sys.stderr)
    for tile in tiles:
        print(f'  {tile.name} ({_format_size(tile.size)})', file=sys.stderr)

    if method == PAID_PROVIDER:
        tile_dicts = [asdict(tile) for tile in tiles]
        total_mib = sum(tile.size or 0 for tile in tiles) / 1024**2
        estimate = paid_estimate(tile_dicts)
        print(
            f'Estimated AWS charges: ${estimate:,.6f} for up to {total_mib:,.1f} MiB '
            '(including size checks). Actual charges depend on AWS billing.',
            file=sys.stderr,
        )

    if args.dry_run:
        for tile in tiles:
            print(tile.name)
        return 0

    if method == PAID_PROVIDER and not args.yes:
        if not sys.stdin.isatty():
            print(
                'YALE: Paid AWS Requester Pays download requires confirmation. '
                'Re-run interactively or pass --yes.',
                file=sys.stderr,
            )
            return 1
        try:
            answer = input(f'Download {len(tiles)} tile(s) via {provider.label} to {output_dir}? [y/N]: ')
        except (EOFError, KeyboardInterrupt):
            print('\nYALE: Download cancelled.', file=sys.stderr)
            return 130
        if answer.strip().lower() not in ('y', 'yes'):
            print('Download cancelled.', file=sys.stderr)
            return 0

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f'YALE: Could not create output directory {output_dir}: {error}', file=sys.stderr)
        return 1

    errors = []
    for index, tile in enumerate(tiles, start=1):
        print(f'[{index}/{len(tiles)}] Downloading {tile.name}...', file=sys.stderr, flush=True)
        try:
            path = provider.download(tile, output_dir, lambda _r, _t: None)
            print(str(path), flush=True)
        except KeyboardInterrupt:
            print('YALE: Download cancelled.', file=sys.stderr)
            return 130
        except (DownloadError, ValueError, OSError, HTTPException, sqlite3.Error) as error:
            message = f'{tile.name}: {error}'
            errors.append(message)
            print(f'YALE: {message}', file=sys.stderr, flush=True)

    return 1 if errors else 0


def _collect_point_cloud_files(inputs):
    from yale.las_header import point_cloud_path

    tiles = []
    seen = set()
    for raw in inputs:
        path = raw.expanduser().resolve()
        if path.is_dir():
            candidates = sorted(
                child for child in path.iterdir()
                if child.is_file() and child.suffix.lower() in {'.las', '.laz'}
            )
            for child in candidates:
                resolved = point_cloud_path(child)
                if resolved not in seen:
                    seen.add(resolved)
                    tiles.append(resolved)
        else:
            resolved = point_cloud_path(path)
            if resolved not in seen:
                seen.add(resolved)
                tiles.append(resolved)
    if not tiles:
        raise ValueError('No LAS/LAZ files found in the provided input path(s).')
    return tiles


def _collect_dem_files(inputs):
    dems = []
    seen = set()
    for raw in inputs:
        path = raw.expanduser().resolve()
        if path.is_dir():
            candidates = sorted(
                child for child in path.iterdir()
                if child.is_file() and child.suffix.lower() in {'.tif', '.tiff'}
            )
            for child in candidates:
                if child not in seen:
                    seen.add(child)
                    dems.append(child)
        else:
            if not path.is_file():
                raise ValueError(f'DEM file not found: {path}')
            if path.suffix.lower() not in {'.tif', '.tiff'}:
                raise ValueError(f'Unsupported DEM file {path.name}: expected a .tif or .tiff GeoTIFF.')
            if path not in seen:
                seen.add(path)
                dems.append(path)
    if not dems:
        raise ValueError('No GeoTIFF (.tif/.tiff) DEM files found in the provided input path(s).')
    return dems


def _load_tile_settings(settings_arg, tile_path):
    from yale.viewer_config import load_folder_settings, read_settings

    if settings_arg is not None:
        resolved = settings_arg.expanduser().resolve()
        return resolved, read_settings(resolved, allow_empty=True)
    global_content = read_settings(DEFAULT_SETTINGS_PATH, allow_empty=True) if DEFAULT_SETTINGS_PATH.is_file() else {}
    content, source = load_folder_settings(DEFAULT_SETTINGS_PATH, tile_path.parent, global_content=global_content)
    base_path = Path(source) if Path(source).is_absolute() else DEFAULT_SETTINGS_PATH
    return base_path, content


def _prepare_tile_for_dem(tile, cache_dir):
    from yale.full_resolution import prepare
    from yale.spatial_tiles import prepare_spatial
    from yale.tile_worker import tile_srs

    packed, info = prepare(tile, cache_dir)
    spatial, info, _blocks = prepare_spatial(packed, info)
    srs = tile_srs(tile)
    return spatial, info, srs


def _export_hillshade_and_sinkholes(
    *,
    stem,
    dem_z,
    dem_depth,
    x_min,
    y_min,
    resolution,
    info,
    srs,
    sh_settings,
    hs_out,
    sh_out,
    qgis_cfg,
):
    from yale.sinkholes import (
        compute_hillshade, extract_sinkhole_points, run_qgis_add,
        write_hillshade_geotiff, write_sinkholes_geojson,
    )

    hillshade_path = None
    sinkholes_path = None
    if hs_out is not None:
        rgb = compute_hillshade(dem_z, dem_depth, resolution, sh_settings)
        hillshade_path = hs_out / f'{stem}_hillshade.tif'
        write_hillshade_geotiff(
            hillshade_path,
            rgb,
            x_min,
            y_min,
            resolution,
            info['origin'],
            srs=srs,
            overview_levels=sh_settings.get('hillshade_overview_levels', (2, 4, 8, 16, 32)),
        )
        print(str(hillshade_path), flush=True)

    if sh_out is not None:
        points = extract_sinkhole_points(
            dem_z, dem_depth, x_min, y_min, resolution, info['origin'],
        )
        geojson_path = sh_out / f'{stem}.geojson'
        sinkholes_path = write_sinkholes_geojson(geojson_path, points, info, sh_settings, srs=srs)
        if sinkholes_path is not None:
            print(str(sinkholes_path), flush=True)

    if qgis_cfg and qgis_cfg.get('project_file') and (hillshade_path or sinkholes_path):
        run_qgis_add(qgis_cfg, hillshade_path=hillshade_path, sinkholes_path=sinkholes_path)
        print(f'  Updated QGIS project: {qgis_cfg["project_file"]}', file=sys.stderr)


def _run_dem(argv):
    from yale.sinkholes import build_dem
    from yale.viewer_config import dem_folder, folder_cache, sinkhole_settings

    parser = argparse.ArgumentParser(
        prog='yale dem',
        description='Build bare-earth DEM caches (and optional GeoTIFF exports) for LAS/LAZ tiles.',
    )
    parser.add_argument(
        'inputs',
        nargs='+',
        type=Path,
        metavar='TILE_OR_DIR',
        help='One or more LAS/LAZ files or directories containing them',
    )
    parser.add_argument(
        '--settings',
        type=Path,
        help='Path to a settings.yaml file (defaults to tile folder settings.yaml or global settings)',
    )
    parser.add_argument(
        '-o', '--dem-folder',
        type=Path,
        help='Override dem_folder for GeoTIFF DEM export',
    )
    parser.add_argument(
        '--cache-dir',
        type=Path,
        help='Override the generated tile cache directory',
    )
    args = parser.parse_args(argv)

    try:
        tiles = _collect_point_cloud_files(args.inputs)
    except (ValueError, OSError) as error:
        print(f'YALE: {error}', file=sys.stderr)
        return 1

    errors = []
    for index, tile in enumerate(tiles, start=1):
        print(f'[{index}/{len(tiles)}] Processing {tile.name}...', file=sys.stderr, flush=True)
        try:
            base_path, content = _load_tile_settings(args.settings, tile)
            sh_settings = sinkhole_settings(content, str(base_path))
            dem_out = (
                args.dem_folder.expanduser().resolve()
                if args.dem_folder is not None
                else dem_folder(content, base_path)
            )
            cache_dir = (
                args.cache_dir.expanduser().resolve()
                if args.cache_dir is not None
                else folder_cache(tile.parent)
            )

            spatial, info, srs = _prepare_tile_for_dem(tile, cache_dir)
            dem_npz, sinkhole_count, _tri_count = build_dem(
                spatial,
                info,
                sh_settings,
                lambda _stage, _count, _total: None,
                dem_folder=dem_out,
                tile_name=tile.stem,
                srs=srs,
            )
            print(f'  DEM cache: {dem_npz} ({sinkhole_count} sinkholes)', file=sys.stderr)
            if dem_out is not None:
                print(str(dem_out / f'{tile.stem}.tif'), flush=True)
            else:
                print(str(dem_npz), flush=True)
        except KeyboardInterrupt:
            print('YALE: Cancelled.', file=sys.stderr)
            return 130
        except (ValueError, OSError, RuntimeError) as error:
            message = f'{tile.name}: {error}'
            errors.append(message)
            print(f'YALE: {message}', file=sys.stderr, flush=True)

    return 1 if errors else 0


def _run_hillshade_sinkholes(argv):
    from yale.sinkholes import build_dem, extract_sinkholes, load_dem_data, read_dem_geotiff
    from yale.viewer_config import (
        dem_folder, folder_cache, hillshade_folder, qgis_settings, sinkhole_settings,
        sinkholes_folder,
    )

    parser = argparse.ArgumentParser(
        prog='yale hillshade-sinkholes',
        description=(
            'Generate sinkhole-highlighted hillshade GeoTIFFs and sinkhole GeoJSONs '
            '(with optional QGIS import) from LAS/LAZ point clouds or GeoTIFF DEMs.'
        ),
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '-pc', '--point-cloud-input',
        nargs='+',
        type=Path,
        metavar='TILE_OR_DIR',
        help='One or more LAS/LAZ files or directories containing them',
    )
    input_group.add_argument(
        '-d', '--dem-input',
        nargs='+',
        type=Path,
        metavar='DEM_OR_DIR',
        help='One or more GeoTIFF (.tif/.tiff) DEM files or directories containing them',
    )
    parser.add_argument(
        '--settings',
        type=Path,
        help='Path to a settings.yaml file (defaults to input folder settings.yaml or global settings)',
    )
    parser.add_argument(
        '-o', '--dem-folder',
        type=Path,
        help='Override dem_folder for GeoTIFF DEM export (only used with --point-cloud-input)',
    )
    parser.add_argument(
        '--cache-dir',
        type=Path,
        help='Override the generated tile cache directory (only used with --point-cloud-input)',
    )
    parser.add_argument(
        '--hillshade-folder',
        type=Path,
        help='Override hillshade_folder for hillshade GeoTIFF export',
    )
    parser.add_argument(
        '--sinkholes-folder',
        type=Path,
        help='Override sinkholes_folder for sinkhole GeoJSON export',
    )
    parser.add_argument(
        '--no-qgis',
        action='store_true',
        help='Skip QGIS project import even if qgis.project_file is configured',
    )
    args = parser.parse_args(argv)

    try:
        items = (
            _collect_point_cloud_files(args.point_cloud_input)
            if args.point_cloud_input is not None
            else _collect_dem_files(args.dem_input)
        )
    except (ValueError, OSError) as error:
        print(f'YALE: {error}', file=sys.stderr)
        return 1

    errors = []
    for index, item in enumerate(items, start=1):
        print(f'[{index}/{len(items)}] Processing {item.name}...', file=sys.stderr, flush=True)
        try:
            base_path, content = _load_tile_settings(args.settings, item)
            sh_settings = sinkhole_settings(content, str(base_path))
            hs_out = (
                args.hillshade_folder.expanduser().resolve()
                if args.hillshade_folder is not None
                else hillshade_folder(content, base_path)
            )
            sh_out = (
                args.sinkholes_folder.expanduser().resolve()
                if args.sinkholes_folder is not None
                else sinkholes_folder(content, base_path)
            )
            qgis_cfg = None if args.no_qgis else qgis_settings(content, base_path)

            if args.point_cloud_input is not None:
                dem_out = (
                    args.dem_folder.expanduser().resolve()
                    if args.dem_folder is not None
                    else dem_folder(content, base_path)
                )
                cache_dir = (
                    args.cache_dir.expanduser().resolve()
                    if args.cache_dir is not None
                    else folder_cache(item.parent)
                )
                spatial, info, srs = _prepare_tile_for_dem(item, cache_dir)
                dem_npz, sinkhole_count, _tri_count = build_dem(
                    spatial,
                    info,
                    sh_settings,
                    lambda _stage, _count, _total: None,
                    dem_folder=dem_out,
                    tile_name=item.stem,
                    srs=srs,
                )
                print(f'  DEM cache: {dem_npz} ({sinkhole_count} sinkholes)', file=sys.stderr)
                data = load_dem_data(dem_npz)
                dem_z = data['dem_z']
                dem_depth = data['dem_depth']
                x_min = data['x_min']
                y_min = data['y_min']
                resolution = data['resolution']
            else:
                dem = read_dem_geotiff(item)
                dem_z = dem['dem_z']
                x_min = dem['x_min']
                y_min = dem['y_min']
                resolution = dem['resolution']
                info = {'origin': dem['origin']}
                srs = dem['srs']
                dem_depth, sinkhole_count = extract_sinkholes(
                    dem_z, resolution, sh_settings['min_sinkhole_depth'], sh_settings['min_sinkhole_area'],
                )
                print(f'  DEM loaded: {item} ({sinkhole_count} sinkholes)', file=sys.stderr)

            _export_hillshade_and_sinkholes(
                stem=item.stem,
                dem_z=dem_z,
                dem_depth=dem_depth,
                x_min=x_min,
                y_min=y_min,
                resolution=resolution,
                info=info,
                srs=srs,
                sh_settings=sh_settings,
                hs_out=hs_out,
                sh_out=sh_out,
                qgis_cfg=qgis_cfg,
            )
        except KeyboardInterrupt:
            print('YALE: Cancelled.', file=sys.stderr)
            return 130
        except (ValueError, OSError, RuntimeError) as error:
            message = f'{item.name}: {error}'
            errors.append(message)
            print(f'YALE: {message}', file=sys.stderr, flush=True)

    return 1 if errors else 0


def _run_uninstall(argv):
    import os
    import shutil
    from yale.aws_credentials import config_directory

    parser = argparse.ArgumentParser(
        prog='yale uninstall',
        description='Remove an installed YALE copy (~/.local/share/yale and ~/.local/bin/yale).',
    )
    parser.add_argument(
        '--purge-config',
        action='store_true',
        help='Also remove ~/.config/lidar_viewer (saved AWS profile, usage ledger, and Google Maps API key)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Show what would be removed without deleting anything',
    )
    parser.add_argument(
        '-y', '--yes',
        action='store_true',
        help='Skip confirmation prompt',
    )
    args = parser.parse_args(argv)

    xdg_data = os.environ.get('XDG_DATA_HOME', '').strip()
    default_data = Path(xdg_data).expanduser() if xdg_data else (Path.home() / '.local' / 'share')
    install_dir = Path(os.environ.get('YALE_INSTALL_DIR') or (default_data / 'yale')).expanduser()
    bin_dir = Path(os.environ.get('YALE_BIN_DIR') or (Path.home() / '.local' / 'bin')).expanduser()
    bin_link = bin_dir / 'yale'
    cfg_dir = config_directory()

    if install_dir.exists() and (install_dir / '.git').exists():
        print(
            f'YALE: Refusing to remove {install_dir} because it contains a .git checkout.',
            file=sys.stderr,
        )
        return 1

    targets = []
    if bin_link.is_symlink() or bin_link.is_file():
        targets.append(('symlink' if bin_link.is_symlink() else 'file', bin_link))
    if install_dir.exists():
        targets.append(('directory', install_dir))
    if args.purge_config and cfg_dir.exists():
        targets.append(('config directory', cfg_dir))

    if not targets:
        print('YALE does not appear to be installed in the default locations; nothing to remove.')
        return 0

    print('The following YALE installation paths will be removed:', file=sys.stderr)
    for kind, path in targets:
        print(f'  [{kind}] {path}', file=sys.stderr)
    if not args.purge_config and cfg_dir.exists():
        print(f'Keeping config directory: {cfg_dir} (pass --purge-config to remove it too).', file=sys.stderr)

    if args.dry_run:
        for _kind, path in targets:
            print(str(path))
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            print('YALE: Uninstall requires confirmation. Re-run interactively or pass --yes.', file=sys.stderr)
            return 1
        try:
            answer = input('Proceed with uninstalling YALE? [y/N]: ')
        except (EOFError, KeyboardInterrupt):
            print('\nYALE: Uninstall cancelled.', file=sys.stderr)
            return 130
        if answer.strip().lower() not in ('y', 'yes'):
            print('Uninstall cancelled.', file=sys.stderr)
            return 0

    try:
        for _kind, path in targets:
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            print(f'Removed {path}')
    except OSError as error:
        print(f'YALE: Could not complete uninstall: {error}', file=sys.stderr)
        return 1

    return 0


def _run_viewer(argv):
    from yale.native_viewer import main as viewer_main
    return viewer_main(argv)


SUBCOMMANDS = {
    'aws': ('AWS credentials and sign-in', _run_aws),
    'dem': ('Build bare-earth DEMs for LAS/LAZ tiles', _run_dem),
    'download-point-clouds': ('Search and download USGS LiDAR point clouds', _run_download_point_clouds),
    'hillshade-sinkholes': ('Export hillshades, sinkhole GeoJSONs, and optional QGIS layers', _run_hillshade_sinkholes),
    'uninstall': ('Remove an installed YALE copy', _run_uninstall),
    'viewer': ('Launch the interactive LiDAR viewer', _run_viewer),
}


def main(argv=None):
    from yale.debug import debug_log, set_debug

    args = list(sys.argv[1:] if argv is None else argv)
    if '--debug' in args:
        set_debug(True)
        args = [arg for arg in args if arg != '--debug']
        debug_log('cli', f'Debug logging enabled (argv={args!r})')

    if args and args[0] in SUBCOMMANDS:
        return SUBCOMMANDS[args[0]][1](args[1:])

    parser = argparse.ArgumentParser(
        prog='yale',
        description='YALE (Yet Another Lidar Explorer) command-line interface.',
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable verbose debug logging to stdout (propagated to worker subprocesses)',
    )
    subparsers = parser.add_subparsers(dest='command', metavar='COMMAND', required=True)
    for name, (summary, _handler) in SUBCOMMANDS.items():
        subparsers.add_parser(name, help=summary)
    parser.parse_args(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
