"""Read the viewer configuration without importing Qt or PDAL."""
import math
from pathlib import Path
import sys


SIDEBAR_SECTIONS = (
    'classifications', 'tile_overview', 'coordinates', 'jump_to_point', 'selected_point', 'triangulation',
    'sinkhole_extraction', 'navigation',
)

MESH_DEFAULTS = {'max_edge_length': 2., 'edge_spacing_ratio': 1.8, 'spacing_neighbors': 6}
SINKHOLE_COLORMAPS = (
    'rainbow_4_reverse', 'gist_rainbow', 'viridis_reverse',
    'plasma_reverse', 'spring_reverse', 'winter_reverse', 'cool',
)
SINKHOLE_RASTERIZE_METHODS = ('1x1', '1x1+adj4', 'circle_sqrt2')
SINKHOLE_DEFAULTS = {
    'resolution': 1.0,
    'rasterize_method': '1x1+adj4',
    'classifications': [1, 2, 7, 9, 21],
    'min_sinkhole_depth': 0.3,
    'min_sinkhole_area': 0.0,
    'min_depth_for_colormap': 0.3,
    'max_depth_for_colormap': 6.0,
    'colormap': 'rainbow_4_reverse',
    'hillshade_z_factor': 1.0,
    'hillshade_azimuth': 315.0,
    'hillshade_altitude': 30.0,
    'hillshade_overview_levels': [2, 4, 8, 16, 32],
}


def _source_label(source):
    return source.name if isinstance(source, Path) else str(source)


PROJECT_EXAMPLE_FILES = (
    'add_to_qgis.py',
    'add_hillshade_to_qgis.py',
    'add_sinkholes_to_qgis.py',
    'sinkholes_layer_style.qml',
)

QGIS_DEFAULTS = {
    'project_file': None,
    'hillshades_group': 'hillshades',
    'sinkholes_group': 'sinkholes',
    'sinkholes_style_file': None,
    'python_path': None,
}


def folder_settings_template(global_settings_path):
    return (
        '# Project-specific Terrain settings for this folder.\n'
        '# Any setting you add here overrides the global defaults in:\n'
        f'#   {Path(global_settings_path).resolve()}\n'
        '# Leave this file empty to use the global settings, or uncomment and edit\n'
        '# only the settings you want to change for this project folder.\n'
        '#\n'
        '# dem_folder: null\n'
        '# hillshade_folder: hillshades/\n'
        '# hillshade_script: add_hillshade_to_qgis.py\n'
        '# sinkholes_folder: sinkholes/\n'
        '# sinkholes_script: add_sinkholes_to_qgis.py\n'
        '# qgis:\n'
        '#   project_file: null\n'
        '#   hillshades_group: "hillshades"\n'
        '#   sinkholes_group: "sinkholes"\n'
        '#   sinkholes_style_file: sinkholes_layer_style.qml\n'
        '#   python_path: null\n'
    )


def ensure_folder_settings(folder, global_settings_path):
    folder = Path(folder)
    path = folder / 'settings.yaml'
    if not path.exists():
        try:
            with open(path, 'x', encoding='utf-8') as handle:
                handle.write(folder_settings_template(global_settings_path))
        except FileExistsError:
            pass
    examples_dir = Path(global_settings_path).resolve().parent / 'examples'
    if examples_dir.is_dir() and folder.resolve() != examples_dir.resolve():
        for name in PROJECT_EXAMPLE_FILES:
            source = examples_dir / name
            dest = folder / name
            if source.is_file() and not dest.exists():
                try:
                    with open(dest, 'xb') as handle:
                        handle.write(source.read_bytes())
                except FileExistsError:
                    pass
    return path


def read_settings(path, *, allow_empty=False):
    import yaml

    path = Path(path)
    label = str(path) if allow_empty else path.name
    try:
        content = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f'Could not load {label}: {error}') from error
    if content is None and allow_empty:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f'{label} requires a settings mapping.')
    return content


def merge_settings(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = merge_settings(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_folder_settings(global_path, folder=None, *, global_content=None):
    global_path = Path(global_path)
    if global_content is None:
        global_content = read_settings(global_path)
    if folder is None:
        return global_content, global_path.name
    override_path = Path(folder) / 'settings.yaml'
    if not override_path.is_file() or override_path.resolve() == global_path.resolve():
        return global_content, global_path.name
    override = read_settings(override_path, allow_empty=True)
    if not override:
        return global_content, global_path.name
    return merge_settings(global_content, override), str(override_path)


def default_folder(content, path):
    value = content.get('default_folder', 'downloads/')
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{path.name}: default_folder must be a directory path.')
    return (path.resolve().parent / Path(value).expanduser()).resolve()


def _optional_folder(content, path, key):
    value = content.get(key)
    if value is None:
        return None
    label = _source_label(path)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label}: {key} must be a directory path or null.')
    return (Path(path).resolve().parent / Path(value).expanduser()).resolve()


def dem_folder(content, path):
    return _optional_folder(content, path, 'dem_folder')


def hillshade_folder(content, path):
    if 'hillshade_folder' not in content:
        return (Path(path).resolve().parent / 'hillshades').resolve()
    return _optional_folder(content, path, 'hillshade_folder')


def hillshade_script(content, path):
    return _optional_folder(content, path, 'hillshade_script')


def sinkholes_folder(content, path):
    return _optional_folder(content, path, 'sinkholes_folder')


def sinkholes_script(content, path):
    return _optional_folder(content, path, 'sinkholes_script')


def qgis_settings(content, path):
    label = _source_label(path)
    values = content.get('qgis', {})
    if values is None:
        values = {}
    if not isinstance(values, dict) or values.keys() - QGIS_DEFAULTS.keys():
        raise ValueError(f'{label}: qgis must contain only {", ".join(QGIS_DEFAULTS)}.')
    result = {**QGIS_DEFAULTS, **values}
    base_dir = Path(path).resolve().parent

    project = result['project_file']
    if project is not None:
        if not isinstance(project, str) or not project.strip():
            raise ValueError(f'{label}: qgis.project_file must be a file path or null.')
        result['project_file'] = str((base_dir / Path(project).expanduser()).resolve())

    for key in ('hillshades_group', 'sinkholes_group'):
        group = result[key]
        if group is not None and not isinstance(group, str):
            raise ValueError(f'{label}: qgis.{key} must be a string or null.')

    style = result['sinkholes_style_file']
    if style is not None:
        if not isinstance(style, str):
            raise ValueError(f'{label}: qgis.sinkholes_style_file must be a file path, empty string, or null.')
        if style.strip():
            result['sinkholes_style_file'] = str((base_dir / Path(style).expanduser()).resolve())
        else:
            result['sinkholes_style_file'] = ''

    py_path = result['python_path']
    if py_path is not None:
        if not isinstance(py_path, str) or not py_path.strip():
            raise ValueError(f'{label}: qgis.python_path must be a directory path or null.')
        result['python_path'] = str(Path(py_path).expanduser())

    return result


def folder_cache(folder):
    return folder / '.cache' / 'full-resolution'


def center_pick_backend(content, path):
    label = _source_label(path)
    backend = content.get('center_pick_backend', 'auto')
    if backend not in ('auto', 'python'):
        raise ValueError(f'{label}: center_pick_backend must be auto or python.')
    return backend


def satellite_cache_tile_distances(content, path):
    label = _source_label(path)
    distance = content.get('satellite_cache_tile_distances', 10)
    if type(distance) not in (int, float) or not math.isfinite(distance) or distance < 0:
        raise ValueError(f'{label}: satellite_cache_tile_distances must be a non-negative finite number.')
    return float(distance)


def sidebar_sections(content, path):
    label = _source_label(path)
    entries = content.get('sidebar_sections', [])
    if not isinstance(entries, list):
        raise ValueError(f'{label}: sidebar_sections must be a list.')
    configured = {}
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or entry.keys() - {'section', 'expanded'}:
            raise ValueError(f'{label}: sidebar_sections entry {index} needs a section and optional expanded flag.')
        section = entry.get('section')
        if section not in SIDEBAR_SECTIONS:
            raise ValueError(f'{label}: unknown sidebar section {section!r} in entry {index}.')
        if section in configured:
            raise ValueError(f'{label}: sidebar section {section!r} appears more than once.')
        expanded = entry.get('expanded', True)
        if not isinstance(expanded, bool):
            raise ValueError(f'{label}: expanded must be true or false for sidebar section {section!r}.')
        configured[section] = expanded
    for section in SIDEBAR_SECTIONS:
        configured.setdefault(section, True)
    return tuple(configured.items())


def mesh_settings(content, source):
    values = content.get('triangulation', {})
    if not isinstance(values, dict) or values.keys() - MESH_DEFAULTS.keys():
        raise ValueError(f'{source}: triangulation must contain only {", ".join(MESH_DEFAULTS)}.')
    result = {**MESH_DEFAULTS, **values}
    for key in ('max_edge_length', 'edge_spacing_ratio'):
        value = result[key]
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError(f'{source}: triangulation.{key} must be a finite positive number.')
        result[key] = float(value)
    if result['edge_spacing_ratio'] < 1:
        raise ValueError(f'{source}: triangulation.edge_spacing_ratio must be at least 1.')
    count = result['spacing_neighbors']
    if type(count) is not int or count < 1:
        raise ValueError(f'{source}: triangulation.spacing_neighbors must be a positive integer.')
    return result


def sinkhole_settings(content, source):
    values = content.get('sinkhole_extraction', {})
    if not isinstance(values, dict) or values.keys() - SINKHOLE_DEFAULTS.keys():
        raise ValueError(f'{source}: sinkhole_extraction must contain only {", ".join(SINKHOLE_DEFAULTS)}.')
    result = {**SINKHOLE_DEFAULTS, **values}
    for key in ('resolution', 'min_depth_for_colormap', 'max_depth_for_colormap', 'hillshade_z_factor'):
        value = result[key]
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError(f'{source}: sinkhole_extraction.{key} must be a finite positive number.')
        result[key] = float(value)
    if result['min_depth_for_colormap'] >= result['max_depth_for_colormap']:
        raise ValueError(
            f'{source}: sinkhole_extraction.min_depth_for_colormap must be less than max_depth_for_colormap.')
    for key in ('min_sinkhole_depth', 'min_sinkhole_area'):
        value = result[key]
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
            raise ValueError(f'{source}: sinkhole_extraction.{key} must be a finite non-negative number.')
        result[key] = float(value)
    azimuth = result['hillshade_azimuth']
    if type(azimuth) not in (int, float) or not math.isfinite(azimuth):
        raise ValueError(f'{source}: sinkhole_extraction.hillshade_azimuth must be a finite number.')
    result['hillshade_azimuth'] = float(azimuth)
    altitude = result['hillshade_altitude']
    if type(altitude) not in (int, float) or not 0.0 <= altitude <= 90.0:
        raise ValueError(f'{source}: sinkhole_extraction.hillshade_altitude must be between 0 and 90.')
    result['hillshade_altitude'] = float(altitude)
    levels = result['hillshade_overview_levels']
    if (not isinstance(levels, list)
            or any(type(level) is not int or level < 2 for level in levels)):
        raise ValueError(
            f'{source}: sinkhole_extraction.hillshade_overview_levels must be a list of integers >= 2.')
    result['hillshade_overview_levels'] = list(levels)
    classes = result['classifications']
    if (not isinstance(classes, list) or not classes
            or any(type(code) is not int or not 0 <= code <= 255 for code in classes)):
        raise ValueError(f'{source}: sinkhole_extraction.classifications must be a non-empty list of LAS codes 0..255.')
    result['classifications'] = sorted(set(classes))
    colormap = result['colormap']
    if colormap not in SINKHOLE_COLORMAPS:
        raise ValueError(
            f'{source}: sinkhole_extraction.colormap must be one of {", ".join(SINKHOLE_COLORMAPS)}.')
    method = result['rasterize_method']
    if method not in SINKHOLE_RASTERIZE_METHODS:
        raise ValueError(
            f'{source}: sinkhole_extraction.rasterize_method must be one of {", ".join(SINKHOLE_RASTERIZE_METHODS)}.')
    return result
