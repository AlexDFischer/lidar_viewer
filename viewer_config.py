"""Read the viewer configuration without importing Qt or PDAL."""
import math
from pathlib import Path
import sys


SIDEBAR_SECTIONS = (
    'classifications', 'tile_overview', 'coordinates', 'jump_to_point', 'selected_point', 'triangulation',
    'navigation',
)

MESH_DEFAULTS = {'max_edge_length': 2., 'edge_spacing_ratio': 1.8, 'spacing_neighbors': 6}


def read_settings(path):
    import yaml

    try:
        content = yaml.safe_load(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ValueError(f'Could not load {path.name}: {error}') from error
    if not isinstance(content, dict):
        raise ValueError(f'{path.name} requires a settings mapping.')
    return content


def default_folder(content, path):
    value = content.get('default_folder', 'downloads/')
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{path.name}: default_folder must be a directory path.')
    return (path.resolve().parent / Path(value).expanduser()).resolve()


def folder_cache(folder):
    return folder / '.cache' / 'full-resolution'


def center_pick_backend(content, path):
    backend = content.get('center_pick_backend', 'auto')
    if backend not in ('auto', 'python'):
        raise ValueError(f'{path.name}: center_pick_backend must be auto or python.')
    return backend


def satellite_cache_tile_distances(content, path):
    distance = content.get('satellite_cache_tile_distances', 10)
    if type(distance) not in (int, float) or not math.isfinite(distance) or distance < 0:
        raise ValueError(f'{path.name}: satellite_cache_tile_distances must be a non-negative finite number.')
    return float(distance)


def sidebar_sections(content, path):
    entries = content.get('sidebar_sections', [])
    if not isinstance(entries, list):
        raise ValueError(f'{path.name}: sidebar_sections must be a list.')
    configured = {}
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or entry.keys() - {'section', 'expanded'}:
            raise ValueError(f'{path.name}: sidebar_sections entry {index} needs a section and optional expanded flag.')
        section = entry.get('section')
        if section not in SIDEBAR_SECTIONS:
            raise ValueError(f'{path.name}: unknown sidebar section {section!r} in entry {index}.')
        if section in configured:
            raise ValueError(f'{path.name}: sidebar section {section!r} appears more than once.')
        expanded = entry.get('expanded', True)
        if not isinstance(expanded, bool):
            raise ValueError(f'{path.name}: expanded must be true or false for sidebar section {section!r}.')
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
