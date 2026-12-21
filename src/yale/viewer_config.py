"""Pydantic settings schema and YAML configuration helpers (no Qt or PDAL imports)."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from yale.lidar_classes import CLASSES


SIDEBAR_SECTIONS = (
    'classifications', 'tile_overview', 'coordinates', 'jump_to_point', 'selected_point', 'triangulation',
    'sinkhole_extraction', 'cave_surveys', 'navigation',
)

SidebarSectionName = Literal[
    'classifications', 'tile_overview', 'coordinates', 'jump_to_point', 'selected_point', 'triangulation',
    'sinkhole_extraction', 'cave_surveys', 'navigation',
]

SIDEBAR_SECTION_LABELS = {
    'classifications': 'Classifications',
    'tile_overview': 'Tile overview',
    'coordinates': 'Coordinates',
    'jump_to_point': 'Jump to point',
    'selected_point': 'Selected point',
    'triangulation': 'Triangulation',
    'sinkhole_extraction': 'Sinkhole extraction',
    'cave_surveys': 'Cave surveys',
    'navigation': 'Navigation',
}

MESH_DEFAULTS = {'max_edge_length': 2., 'edge_spacing_ratio': 20., 'spacing_neighbors': 6}
SINKHOLE_COLORMAPS = (
    'rainbow_4_reverse', 'gist_rainbow', 'viridis_reverse',
    'plasma_reverse', 'spring_reverse', 'winter_reverse', 'cool',
)
SinkholeColormap = Literal[
    'rainbow_4_reverse', 'gist_rainbow', 'viridis_reverse',
    'plasma_reverse', 'spring_reverse', 'winter_reverse', 'cool',
]
SINKHOLE_RASTERIZE_METHODS = ('1x1', '1x1+adj4', 'circle_sqrt2')
SinkholeRasterizeMethod = Literal['1x1', '1x1+adj4', 'circle_sqrt2']
CenterPickBackend = Literal['auto', 'python']
PointCloudDownloadMethod = Literal['usgs-public', 'usgs-requester-pays']
SatelliteDownloadMethod = Literal['xyz', 'tile_api']

DOWNLOAD_DEFAULTS = {
    'point_cloud_method': 'usgs-public',
    'aws_monthly_usd_limit': 1.0,
    'aws_monthly_gib_limit': 5.0,
    'aws_usd_per_gib': 0.10,
    'satellite_method': 'xyz',
}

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

PROJECT_EXAMPLE_FILES = (
    'add_to_qgis.py',
    'sinkholes_layer_style.qml',
)

QGIS_DEFAULTS = {
    'project_file': None,
    'script': 'examples/add_to_qgis.py',
    'hillshades_group': 'hillshades',
    'sinkholes_group': 'sinkholes',
    'sinkholes_style_file': 'examples/sinkholes_layer_style.qml',
    'python_path': None,
}

MAX_POINT_SIZE = 64


def _check_finite_number(value: Any, *, gt: float | None = None, ge: float | None = None,
                         le: float | None = None) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('must be a finite number')
    result = float(value)
    if gt is not None and not (result > gt and result <= sys.float_info.max):
        raise ValueError(f'must be greater than {gt}')
    if ge is not None and result < ge:
        raise ValueError(f'must be at least {ge}')
    if le is not None and result > le:
        raise ValueError(f'must be at most {le}')
    return result


def _check_strict_int(value: Any, *, ge: int | None = None, le: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError('must be an integer')
    if ge is not None and value < ge:
        raise ValueError(f'must be at least {ge}')
    if le is not None and value > le:
        raise ValueError(f'must be at most {le}')
    return value


def _check_optional_non_empty_str(value: Any, label: str = 'path') -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'must be a {label} or null')
    return value


def default_sidebar_sections() -> list[SidebarSectionConfig]:
    return [SidebarSectionConfig(section=name, expanded=True) for name in SIDEBAR_SECTIONS]


def default_class_colors() -> dict[int, str]:
    return {code: hex_color for code, (_, hex_color) in CLASSES.items()}


@dataclass(frozen=True)
class SettingGroup:
    """Annotation metadata assigning a Pydantic setting field (or nested model) to a UI group."""
    name: str


def _field_group(field_info: Any) -> str | None:
    for meta in getattr(field_info, 'metadata', ()):
        if isinstance(meta, SettingGroup):
            return meta.name
    return None


class QgisSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')

    project_file: str | None = Field(
        default=None,
        title='QGIS project file',
        description=(
            'Optional QGIS project (.qgz / .qgs) where YALE automatically adds newly '
            'exported hillshades and sinkhole GeoJSON layers. Relative paths resolve from '
            'the settings.yaml directory. Leave empty to disable.'
        ),
        json_schema_extra={'widget': 'file', 'filter': 'QGIS projects (*.qgz *.qgs);;All files (*)'},
    )
    script: str | None = Field(
        default='examples/add_to_qgis.py',
        title='QGIS integration script',
        description=(
            'Python script for adding layers to QGIS. Defaults to YALE\'s bundled '
            'examples/add_to_qgis.py; point to your own copy to customize.'
        ),
        json_schema_extra={'widget': 'file', 'filter': 'Python scripts (*.py);;All files (*)'},
    )
    hillshades_group: str | None = Field(
        default='hillshades',
        title='QGIS hillshades group',
        description='Layer group name in QGIS for exported hillshade rasters.',
    )
    sinkholes_group: str | None = Field(
        default='sinkholes',
        title='QGIS sinkholes group',
        description='Layer group name in QGIS for exported sinkhole GeoJSON layers.',
    )
    sinkholes_style_file: str | None = Field(
        default='examples/sinkholes_layer_style.qml',
        title='QGIS sinkholes style file',
        description=(
            'QML style file for exported sinkhole layers. Defaults to YALE\'s bundled '
            'examples/sinkholes_layer_style.qml; set to "" to disable styling or select a custom .qml file.'
        ),
        json_schema_extra={
            'widget': 'file',
            'allow_empty': True,
            'filter': 'QGIS styles (*.qml);;All files (*)',
        },
    )
    python_path: str | None = Field(
        default=None,
        title='QGIS Python API path',
        description=(
            'Optional override for the QGIS Python API directory (e.g. /usr/share/qgis/python). '
            'Leave empty to auto-detect.'
        ),
        json_schema_extra={'widget': 'dir'},
    )

    @field_validator('project_file', 'script', mode='before')
    @classmethod
    def _validate_file_path(cls, value: Any) -> str | None:
        return _check_optional_non_empty_str(value, 'file path')

    @field_validator('python_path', mode='before')
    @classmethod
    def _validate_python_path(cls, value: Any) -> str | None:
        return _check_optional_non_empty_str(value, 'directory path')

    @field_validator('hillshades_group', 'sinkholes_group', mode='before')
    @classmethod
    def _validate_group(cls, value: Any) -> str | None:
        if value is not None and not isinstance(value, str):
            raise ValueError('must be a string or null')
        return value

    @field_validator('sinkholes_style_file', mode='before')
    @classmethod
    def _validate_style(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError('must be a file path, empty string, or null')
        return value if value.strip() else ''


class SidebarSectionConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    section: SidebarSectionName = Field(
        title='Section',
        description='Sidebar section identifier.',
    )
    expanded: bool = Field(
        default=True,
        title='Expanded',
        description='Whether this sidebar section starts expanded.',
    )

    @field_validator('expanded', mode='before')
    @classmethod
    def _validate_expanded(cls, value: Any) -> bool:
        if type(value) is not bool:
            raise ValueError('expanded must be true or false')
        return value


class KeyBindingsSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')

    forward: str = Field(default='T', title='Key: Move forward', description='Move camera forward along view direction.', json_schema_extra={'widget': 'key_sequence'})
    backward: str = Field(default='G', title='Key: Move backward', description='Move camera backward along view direction.', json_schema_extra={'widget': 'key_sequence'})
    horizontal_forward: str = Field(default='W', title='Key: Move forward (level)', description='Move camera forward horizontally.', json_schema_extra={'widget': 'key_sequence'})
    horizontal_backward: str = Field(default='S', title='Key: Move backward (level)', description='Move camera backward horizontally.', json_schema_extra={'widget': 'key_sequence'})
    strafe_left: str = Field(default='A', title='Key: Strafe left', description='Move camera horizontally left.', json_schema_extra={'widget': 'key_sequence'})
    strafe_right: str = Field(default='D', title='Key: Strafe right', description='Move camera horizontally right.', json_schema_extra={'widget': 'key_sequence'})
    rise: str = Field(default='R', title='Key: Rise', description='Move camera upward.', json_schema_extra={'widget': 'key_sequence'})
    descend: str = Field(default='F', title='Key: Descend', description='Move camera downward.', json_schema_extra={'widget': 'key_sequence'})
    look_left: str = Field(default='Left', title='Key: Look left', description='Yaw camera left.', json_schema_extra={'widget': 'key_sequence'})
    look_right: str = Field(default='Right', title='Key: Look right', description='Yaw camera right.', json_schema_extra={'widget': 'key_sequence'})
    look_up: str = Field(default='Up', title='Key: Look up', description='Pitch camera up.', json_schema_extra={'widget': 'key_sequence'})
    look_down: str = Field(default='Down', title='Key: Look down', description='Pitch camera down.', json_schema_extra={'widget': 'key_sequence'})
    fit_view: str = Field(default='Home', title='Key: Fit view', description='Fit the camera to the loaded scene.', json_schema_extra={'widget': 'key_sequence'})
    top_view: str = Field(default='Shift+T', title='Key: Top view', description='Switch to a top-down overview of the scene.', json_schema_extra={'widget': 'key_sequence'})
    cycle_colors: str = Field(default='C', title='Key: Cycle colors', description='Cycle point-cloud color modes.', json_schema_extra={'widget': 'key_sequence'})
    ground_only: str = Field(default='Shift+G', title='Key: Ground only', description='Toggle showing ground returns only.', json_schema_extra={'widget': 'key_sequence'})
    cycle_point_size: str = Field(default='P', title='Key: Cycle point size', description='Cycle through preset point sizes.', json_schema_extra={'widget': 'key_sequence'})
    open_file: str = Field(default='Ctrl+O', title='Key: Open file', description='Open a LAS/LAZ file.', json_schema_extra={'widget': 'key_sequence'})
    open_folder: str = Field(default='Ctrl+Shift+O', title='Key: Open folder', description='Open a project folder.', json_schema_extra={'widget': 'key_sequence'})
    copy_coordinate: str = Field(default='Ctrl+C', title='Key: Copy coordinate', description='Copy the selected point\'s WGS 84 coordinate.', json_schema_extra={'widget': 'key_sequence'})
    jump_to_point: str = Field(default='Ctrl+K', title='Key: Jump to point', description='Focus the Jump to point input.', json_schema_extra={'widget': 'key_sequence'})
    toggle_orbit: str = Field(default='Ctrl+R', title='Key: Toggle orbit', description='Toggle orbit mode around the selected point.', json_schema_extra={'widget': 'key_sequence'})
    toggle_faces: str = Field(default='Ctrl+F', title='Key: Toggle faces', description='Switch between points and triangulated faces.', json_schema_extra={'widget': 'key_sequence'})
    build_dem: str = Field(default='Ctrl+D', title='Key: Build DEM', description='Build the bare-earth DEM for sinkhole extraction.', json_schema_extra={'widget': 'key_sequence'})
    toggle_dem: str = Field(default='Ctrl+E', title='Key: Toggle DEM', description='Switch between points and the bare-earth DEM.', json_schema_extra={'widget': 'key_sequence'})
    build_hillshade: str = Field(default='Ctrl+H', title='Key: Build hillshade & sinkholes', description='Export sinkhole-highlighted hillshade and GeoJSON.', json_schema_extra={'widget': 'key_sequence'})
    toggle_satellite: str = Field(default='Ctrl+G', title='Key: Toggle satellite overlay', description='Toggle Google Maps satellite imagery.', json_schema_extra={'widget': 'key_sequence'})
    close: str = Field(default='Ctrl+Q', title='Key: Quit', description='Quit YALE.', json_schema_extra={'widget': 'key_sequence'})

    @field_validator('*', mode='before')
    @classmethod
    def _validate_key_str(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError('must be a quoted shortcut string')
        return value


class DownloadSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')

    point_cloud_method: PointCloudDownloadMethod = Field(
        default='usgs-public',
        title='Point cloud download method',
        description=(
            'Provider for USGS LiDAR point cloud downloads: free USGS National Map '
            'or AWS S3 Requester Pays.'
        ),
        json_schema_extra={
            'choice_labels': {
                'usgs-public': 'USGS National Map (free)',
                'usgs-requester-pays': 'USGS S3 (Requester Pays)',
            },
        },
    )
    aws_monthly_usd_limit: float = Field(
        default=1.0,
        ge=0.001,
        le=10000.0,
        title='AWS monthly estimated dollar limit ($)',
        description='Monthly estimated USD cap enforced by YALE\'s local AWS usage ledger.',
        json_schema_extra={'step': 0.5, 'decimals': 3},
    )
    aws_monthly_gib_limit: float = Field(
        default=5.0,
        ge=0.001,
        le=100000.0,
        title='AWS monthly transfer limit (GiB)',
        description='Monthly data transfer cap (GiB) enforced by YALE\'s local AWS usage ledger.',
        json_schema_extra={'step': 1.0, 'decimals': 3},
    )
    aws_usd_per_gib: float = Field(
        default=0.10,
        ge=0.01,
        le=100.0,
        title='AWS estimated transfer rate ($/GiB)',
        description=(
            'Estimated S3 egress rate ($/GiB) used by YALE\'s local AWS usage ledger. '
            'See https://registry.opendata.aws/usgs-lidar/ (us-west-2) and '
            'https://aws.amazon.com/s3/pricing/ for current pricing.'
        ),
        json_schema_extra={'step': 0.01, 'decimals': 3},
    )
    satellite_method: Annotated[SatelliteDownloadMethod, SettingGroup('Google Maps Tiles')] = Field(
        default='xyz',
        title='Google Maps satellite download method',
        description=(
            'Provider for Google Maps satellite imagery: free XYZ tiles (no key) '
            'or paid Google Map Tiles API (requires API key).'
        ),
        json_schema_extra={
            'choice_labels': {
                'xyz': 'Google Maps XYZ (free, no key)',
                'tile_api': 'Google Map Tiles API (paid, API key)',
            },
        },
    )

    @field_validator('aws_monthly_usd_limit', mode='before')
    @classmethod
    def _validate_monthly_usd(cls, value: Any) -> float:
        return _check_finite_number(value, ge=0.001, le=10000.0)

    @field_validator('aws_monthly_gib_limit', mode='before')
    @classmethod
    def _validate_monthly_gib(cls, value: Any) -> float:
        return _check_finite_number(value, ge=0.001, le=100000.0)

    @field_validator('aws_usd_per_gib', mode='before')
    @classmethod
    def _validate_usd_per_gib(cls, value: Any) -> float:
        return _check_finite_number(value, ge=0.01, le=100.0)


class TriangulationSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')

    max_edge_length: float = Field(
        default=2.0,
        gt=0.0,
        title='Triangulation max edge length',
        description=(
            'Hard upper limit on each triangle edge\'s 3D length in pass 1 and horizontal '
            'length in pass 2 (in source XYZ units). Lower to leave wider gaps open; raise '
            'to allow wider spans.'
        ),
        json_schema_extra={'step': 0.5, 'decimals': 3},
    )
    edge_spacing_ratio: float = Field(
        default=20.0,
        ge=1.0,
        title='Triangulation edge spacing ratio',
        description=(
            'Multiplier applied to the smaller endpoint\'s local spacing estimate to compute '
            'the local edge limit (must be >= 1.0). Raise this to fill small gaps without '
            'raising the hard maximum edge length.'
        ),
        json_schema_extra={'step': 0.5, 'decimals': 2},
    )
    spacing_neighbors: int = Field(
        default=6,
        ge=1,
        title='Triangulation spacing neighbors',
        description=(
            'Number of nearest distinct XY neighbors used to estimate local point spacing '
            'at each vertex (positive integer).'
        ),
    )

    @field_validator('max_edge_length', mode='before')
    @classmethod
    def _validate_max_edge_length(cls, value: Any) -> float:
        return _check_finite_number(value, gt=0.0)

    @field_validator('edge_spacing_ratio', mode='before')
    @classmethod
    def _validate_edge_spacing_ratio(cls, value: Any) -> float:
        return _check_finite_number(value, ge=1.0)

    @field_validator('spacing_neighbors', mode='before')
    @classmethod
    def _validate_spacing_neighbors(cls, value: Any) -> int:
        return _check_strict_int(value, ge=1)


class SinkholeExtractionSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')

    resolution: float = Field(
        default=1.0,
        gt=0.0,
        title='DEM resolution',
        description='DEM grid cell size in source XY units (e.g. 1.0 = 1m on meter-based tiles).',
        json_schema_extra={'step': 0.25, 'decimals': 3},
    )
    rasterize_method: SinkholeRasterizeMethod = Field(
        default='1x1+adj4',
        title='DEM rasterize method',
        description=(
            'How points are rasterized into DEM cells: 1x1 (strict cell min-Z), '
            '1x1+adj4 (fill empty cells from 4 orthogonal neighbors), or '
            'circle_sqrt2 (circular search matching PDAL writers.gdal).'
        ),
    )
    classifications: list[int] = Field(
        default_factory=lambda: [1, 2, 7, 9, 21],
        title='DEM LAS classifications',
        description='LAS classification codes (0–255) included when rasterizing the bare-earth DEM.',
        json_schema_extra={'widget': 'las_classes'},
    )
    min_sinkhole_depth: float = Field(
        default=0.3,
        ge=0.0,
        title='Minimum sinkhole depth',
        description='Minimum depression maximum depth (in source Z units) to classify as a sinkhole.',
        json_schema_extra={'step': 0.1, 'decimals': 3},
    )
    min_sinkhole_area: float = Field(
        default=0.0,
        ge=0.0,
        title='Minimum sinkhole area',
        description='Minimum depression area (in square source XY units) to classify as a sinkhole.',
        json_schema_extra={'step': 1.0, 'decimals': 2},
    )
    min_depth_for_colormap: float = Field(
        default=0.3,
        gt=0.0,
        title='Colormap min depth',
        description='Lower bound of the logarithmic depth colormap (in source Z units).',
        json_schema_extra={'step': 0.1, 'decimals': 3},
    )
    max_depth_for_colormap: float = Field(
        default=6.0,
        gt=0.0,
        title='Colormap max depth',
        description='Upper bound of the logarithmic depth colormap (in source Z units).',
        json_schema_extra={'step': 0.5, 'decimals': 3},
    )
    colormap: SinkholeColormap = Field(
        default='rainbow_4_reverse',
        title='Sinkhole depth colormap',
        description='Color ramp used to highlight sinkhole depth on DEM faces and hillshades.',
    )
    hillshade_z_factor: float = Field(
        default=1.0,
        gt=0.0,
        title='Hillshade Z factor',
        description='Vertical exaggeration factor for hillshade rendering.',
        json_schema_extra={'step': 0.25, 'decimals': 3},
    )
    hillshade_azimuth: float = Field(
        default=315.0,
        title='Hillshade sun azimuth',
        description='Sun azimuth angle in degrees clockwise from north (e.g. 315 = NW).',
        json_schema_extra={'step': 15.0, 'decimals': 1},
    )
    hillshade_altitude: float = Field(
        default=30.0,
        ge=0.0,
        le=90.0,
        title='Hillshade sun altitude',
        description='Sun elevation angle above the horizon in degrees (0 to 90).',
        json_schema_extra={'step': 5.0, 'decimals': 1},
    )
    hillshade_overview_levels: list[int] = Field(
        default_factory=lambda: [2, 4, 8, 16, 32],
        title='Hillshade overview levels',
        description='GeoTIFF overview pyramid decimation factors (comma-separated integers >= 2).',
        json_schema_extra={'widget': 'int_list', 'min_item': 2},
    )

    @field_validator('resolution', 'min_depth_for_colormap', 'max_depth_for_colormap',
                     'hillshade_z_factor', mode='before')
    @classmethod
    def _validate_positive_float(cls, value: Any) -> float:
        return _check_finite_number(value, gt=0.0)

    @field_validator('min_sinkhole_depth', 'min_sinkhole_area', mode='before')
    @classmethod
    def _validate_non_negative_float(cls, value: Any) -> float:
        return _check_finite_number(value, ge=0.0)

    @field_validator('hillshade_azimuth', mode='before')
    @classmethod
    def _validate_azimuth(cls, value: Any) -> float:
        return _check_finite_number(value)

    @field_validator('hillshade_altitude', mode='before')
    @classmethod
    def _validate_altitude(cls, value: Any) -> float:
        return _check_finite_number(value, ge=0.0, le=90.0)

    @field_validator('hillshade_overview_levels', mode='before')
    @classmethod
    def _validate_overview_levels(cls, value: Any) -> list[int]:
        if not isinstance(value, list) or any(type(level) is not int or level < 2 for level in value):
            raise ValueError('must be a list of integers >= 2')
        return list(value)

    @field_validator('classifications', mode='before')
    @classmethod
    def _validate_classifications(cls, value: Any) -> list[int]:
        if (not isinstance(value, list) or not value
                or any(type(code) is not int or not 0 <= code <= 255 for code in value)):
            raise ValueError('must be a non-empty list of LAS codes 0..255')
        return sorted(set(value))

    @model_validator(mode='after')
    def _validate_depth_range(self) -> SinkholeExtractionSettings:
        if self.min_depth_for_colormap >= self.max_depth_for_colormap:
            raise ValueError('min_depth_for_colormap must be less than max_depth_for_colormap')
        return self


class YaleSettings(BaseModel):
    model_config = ConfigDict(extra='forbid')

    default_folder: Annotated[str, SettingGroup('Folders')] = Field(
        default='default_project/',
        title='Startup project folder',
        description=(
            'Default project folder opened at startup. Relative paths resolve from the '
            'repository root. Only used in global settings.'
        ),
        json_schema_extra={'widget': 'dir', 'global_only': True},
    )
    dem_folder: Annotated[str | None, SettingGroup('Folders')] = Field(
        default=None,
        title='DEM GeoTIFF export folder',
        description=(
            'Optional directory where YALE exports georeferenced GeoTIFF (.tif) DEMs. '
            'Relative paths resolve from the settings.yaml directory. Leave empty to disable.'
        ),
        json_schema_extra={'widget': 'dir'},
    )
    hillshade_folder: Annotated[str | None, SettingGroup('Folders')] = Field(
        default='hillshades/',
        title='Hillshade export folder',
        description=(
            'Directory where YALE writes sinkhole-highlighted hillshade GeoTIFFs '
            '(<tile>_hillshade.tif). Relative paths resolve from the settings.yaml directory. '
            'Leave empty to disable.'
        ),
        json_schema_extra={'widget': 'dir'},
    )
    sinkholes_folder: Annotated[str | None, SettingGroup('Folders')] = Field(
        default='sinkholes/',
        title='Sinkholes GeoJSON export folder',
        description=(
            'Directory where YALE exports extracted sinkhole points as GeoJSON '
            '(<tile>.geojson). Relative paths resolve from the settings.yaml directory. '
            'Leave empty to disable.'
        ),
        json_schema_extra={'widget': 'dir'},
    )
    qgis: Annotated[QgisSettings, SettingGroup('QGIS Integration')] = Field(
        default_factory=QgisSettings,
        title='QGIS integration',
        description='Optional automatic layer import into a QGIS project.',
    )
    selection_radius_px: Annotated[float, SettingGroup('Display & Navigation')] = Field(
        default=10.0,
        gt=0.0,
        title='Selection radius (px)',
        description='Maximum distance from a left click to a point in screen pixels.',
        json_schema_extra={'step': 1.0, 'decimals': 1},
    )
    point_size_px: Annotated[int, SettingGroup('Display & Navigation')] = Field(
        default=3,
        ge=1,
        le=MAX_POINT_SIZE,
        title='Point size (px)',
        description=f'Diameter of points in Points view, in screen pixels (1 to {MAX_POINT_SIZE}).',
    )
    navigation_center_radius_px: Annotated[float, SettingGroup('Display & Navigation')] = Field(
        default=10.0,
        gt=0.0,
        title='Navigation center radius (px)',
        description='Prefer the nearest return to the vantage within this many pixels of screen center.',
        json_schema_extra={'step': 1.0, 'decimals': 1},
    )
    center_pick_backend: Annotated[CenterPickBackend, SettingGroup('Display & Navigation')] = Field(
        default='auto',
        title='Center pick backend',
        description='auto uses the compiled Rust center picker when available; python always uses NumPy.',
    )
    satellite_cache_tile_distances: Annotated[float, SettingGroup('Display & Navigation')] = Field(
        default=10.0,
        ge=0.0,
        title='Satellite cache distance (tiles)',
        description=(
            'Maximum horizontal (XY) distance in Google Maps tile edge lengths from the camera '
            'to a cached tile\'s center before its image is evicted from memory.'
        ),
        json_schema_extra={'step': 1.0, 'decimals': 1},
    )
    downloads: Annotated[DownloadSettings, SettingGroup('Point Cloud Downloads')] = Field(
        default_factory=DownloadSettings,
        title='Downloads',
        description='Point cloud and Google Maps satellite download providers and AWS limits.',
    )
    triangulation: Annotated[TriangulationSettings, SettingGroup('Triangulation')] = Field(
        default_factory=TriangulationSettings,
        title='Triangulation',
        description='CPU terrain meshing thresholds.',
    )
    sinkhole_extraction: Annotated[SinkholeExtractionSettings, SettingGroup('Sinkhole Extraction')] = Field(
        default_factory=SinkholeExtractionSettings,
        title='Sinkhole extraction',
        description='Bare-earth DEM gridding, depression filling, and hillshade parameters.',
    )
    sidebar_sections: Annotated[list[SidebarSectionConfig], SettingGroup('Sidebar')] = Field(
        default_factory=default_sidebar_sections,
        title='Sidebar sections',
        description='Order and initial expanded state of sidebar panels.',
        json_schema_extra={'widget': 'sidebar_sections'},
    )
    keys: Annotated[KeyBindingsSettings, SettingGroup('Keyboard Shortcuts')] = Field(
        default_factory=KeyBindingsSettings,
        title='Keyboard shortcuts',
        description='Qt shortcut names (e.g. "W", "Up", "Shift+T", "Ctrl+O"). Each action needs a distinct binding.',
    )
    class_colors: Annotated[dict[int, str], SettingGroup('Classification Colors')] = Field(
        default_factory=default_class_colors,
        title='LAS classification colors',
        description='LAS classification colors (codes 0–255) in "#RRGGBB" format.',
        json_schema_extra={'widget': 'class_colors'},
    )

    @field_validator('default_folder', mode='before')
    @classmethod
    def _validate_default_folder(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError('must be a directory path')
        return value

    @field_validator('dem_folder', 'hillshade_folder', 'sinkholes_folder', mode='before')
    @classmethod
    def _validate_optional_dir(cls, value: Any) -> str | None:
        return _check_optional_non_empty_str(value, 'directory path')

    @field_validator('selection_radius_px', 'navigation_center_radius_px', mode='before')
    @classmethod
    def _validate_radius(cls, value: Any) -> float:
        return _check_finite_number(value, gt=0.0)

    @field_validator('point_size_px', mode='before')
    @classmethod
    def _validate_point_size(cls, value: Any) -> int:
        return _check_strict_int(value, ge=1, le=MAX_POINT_SIZE)

    @field_validator('satellite_cache_tile_distances', mode='before')
    @classmethod
    def _validate_satellite_cache_distance(cls, value: Any) -> float:
        return _check_finite_number(value, ge=0.0)

    @field_validator('sidebar_sections', mode='before')
    @classmethod
    def _validate_sidebar_sections(cls, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            raise ValueError('sidebar_sections must be a list')
        seen: set[str] = set()
        normalized: list[dict[str, Any]] = []
        for index, entry in enumerate(value, start=1):
            if isinstance(entry, SidebarSectionConfig):
                data = entry.model_dump()
            elif isinstance(entry, dict):
                data = entry
            else:
                raise ValueError(
                    f'sidebar_sections entry {index} needs a section and optional expanded flag'
                )
            section = data.get('section')
            if section in seen:
                raise ValueError(f'sidebar section {section!r} appears more than once')
            if isinstance(section, str):
                seen.add(section)
            normalized.append(data)
        return normalized

    @field_validator('class_colors', mode='before')
    @classmethod
    def _validate_class_colors(cls, value: Any) -> dict[int, str]:
        if not isinstance(value, dict):
            raise ValueError('class_colors must map class codes to quoted "#RRGGBB" values')
        result: dict[int, str] = {}
        for key, color in value.items():
            if type(key) is int:
                code = key
            elif isinstance(key, str) and re.fullmatch(r'[0-9]{1,3}', key):
                code = int(key)
            else:
                raise ValueError(f'Invalid class_colors code {key!r}. Use an integer from 0 to 255.')
            if not 0 <= code <= 255 or code in result:
                raise ValueError(f'Class color code {code} must be unique and between 0 and 255.')
            if not isinstance(color, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
                raise ValueError(f'Class {code} needs a quoted color in "#RRGGBB" format.')
            result[code] = color.lower()
        return result


@dataclass(frozen=True)
class SettingFieldSpec:
    """Metadata for one leaf setting field discovered by introspecting YaleSettings."""
    path: str
    field_info: Any
    model_cls: type[BaseModel]
    field_name: str
    annotation: Any
    group: str = 'General'

    @property
    def extra(self) -> dict[str, Any]:
        extra = self.field_info.json_schema_extra
        return extra if isinstance(extra, dict) else {}

    @property
    def title(self) -> str:
        return self.field_info.title or self.path.replace('_', ' ').replace('.', ' / ').capitalize()

    @property
    def description(self) -> str:
        return self.field_info.description or ''


def iter_setting_fields(
    model_cls: type[BaseModel] = YaleSettings,
    prefix: str = '',
    default_group: str = 'General',
) -> list[SettingFieldSpec]:
    """Walk a Pydantic settings model and return all leaf SettingFieldSpec entries in declaration order."""
    specs: list[SettingFieldSpec] = []
    for name, field_info in model_cls.model_fields.items():
        path = f'{prefix}.{name}' if prefix else name
        annotation = field_info.annotation
        group = _field_group(field_info) or default_group
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            specs.extend(iter_setting_fields(annotation, path, default_group=group))
        else:
            specs.append(SettingFieldSpec(
                path=path,
                field_info=field_info,
                model_cls=model_cls,
                field_name=name,
                annotation=annotation,
                group=group,
            ))
    return specs


def grouped_setting_fields(
    model_cls: type[BaseModel] = YaleSettings,
) -> list[tuple[str, list[SettingFieldSpec]]]:
    """Return (group_name, [SettingFieldSpec, ...]) pairs in first-appearance order."""
    groups: dict[str, list[SettingFieldSpec]] = {}
    for spec in iter_setting_fields(model_cls):
        groups.setdefault(spec.group, []).append(spec)
    return list(groups.items())


def _nested_model_keys(model_cls: type[BaseModel] = YaleSettings) -> dict[str, type[BaseModel]]:
    return {
        name: info.annotation
        for name, info in model_cls.model_fields.items()
        if isinstance(info.annotation, type) and issubclass(info.annotation, BaseModel)
    }


def overridden_paths(mapping: dict[str, Any], model_cls: type[BaseModel] = YaleSettings,
                     prefix: str = '') -> set[str]:
    """Return dotted leaf field paths explicitly present in a project override mapping."""
    if not isinstance(mapping, dict):
        return set()
    nested_models = _nested_model_keys(model_cls)
    paths: set[str] = set()
    for key, value in mapping.items():
        path = f'{prefix}.{key}' if prefix else str(key)
        if key in nested_models and isinstance(value, dict):
            paths.update(overridden_paths(value, nested_models[key], path))
        else:
            paths.add(path)
    return paths


def get_nested_value(mapping: dict[str, Any], path: str, default: Any = None) -> Any:
    current: Any = mapping
    for part in path.split('.'):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def set_nested_value(mapping: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split('.')
    current = mapping
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    current[parts[-1]] = value


def delete_nested_value(mapping: dict[str, Any], path: str) -> None:
    parts = path.split('.')
    stack: list[tuple[dict[str, Any], str]] = []
    current = mapping
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            return
        stack.append((current, part))
        current = child
    current.pop(parts[-1], None)
    for parent, part in reversed(stack):
        if not parent[part]:
            parent.pop(part, None)


def format_validation_error(error: ValidationError, label: str = '') -> str:
    lines = []
    for item in error.errors():
        loc = '.'.join(str(part) for part in item.get('loc', ()))
        msg = item.get('msg', 'invalid value')
        if msg.startswith('Value error, '):
            msg = msg[len('Value error, '):]
        prefix = f'{label}: ' if label else ''
        lines.append(f'{prefix}{loc}: {msg}' if loc else f'{prefix}{msg}')
    return '\n'.join(lines) if lines else str(error)


def parse_settings_model(content: dict[str, Any], label: str = '') -> YaleSettings:
    """Validate a raw settings dict into a YaleSettings Pydantic model."""
    try:
        return YaleSettings.model_validate(content)
    except ValidationError as error:
        raise ValueError(format_validation_error(error, label)) from error


def _source_label(source):
    return source.name if isinstance(source, Path) else str(source)


def global_settings_header() -> str:
    return (
        '# Global YALE settings overrides.\n'
        '#\n'
        '# All default values live in yale.viewer_config.YaleSettings.\n'
        '# Add any keys here to override the defaults globally, or use the Settings\n'
        '# dialog in the viewer.\n'
    )


def folder_settings_template(global_settings_path):
    return (
        '# Project-specific YALE settings for this folder.\n'
        '# Any setting you add here overrides the global defaults in:\n'
        f'#   {Path(global_settings_path).resolve()}\n'
        '# Leave this file empty to use the global settings, or uncomment and edit\n'
        '# only the settings you want to change for this project folder.\n'
        '#\n'
        '# dem_folder: null\n'
        '# hillshade_folder: hillshades/\n'
        '# sinkholes_folder: sinkholes/\n'
        '# qgis:\n'
        '#   project_file: null\n'
        '#   script: add_to_qgis.py\n'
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


def read_settings(path, *, allow_empty=True):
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


def write_settings(path, data: dict[str, Any], *, header_comment: str | None = None) -> Path:
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=True) if data else ''
    text = f'{header_comment.rstrip()}\n\n{body}' if header_comment and body else (header_comment or body)
    path.write_text(text, encoding='utf-8')
    return path


def diff_settings(values: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Return a minimal nested mapping containing only entries in values that differ from defaults."""
    diff: dict[str, Any] = {}
    for key, value in values.items():
        if key not in defaults:
            diff[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(defaults[key], dict):
            sub_diff = diff_settings(value, defaults[key])
            if sub_diff:
                diff[key] = sub_diff
        elif (type(value) is bool) != (type(defaults[key]) is bool) or value != defaults[key]:
            diff[key] = copy.deepcopy(value)
    return diff


def merge_settings(base, override):
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = merge_settings(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_folder_settings(global_path, folder=None, *, global_content=None):
    global_path = Path(global_path)
    if global_content is None:
        global_content = read_settings(global_path) if global_path.is_file() else {}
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
    value = content.get('default_folder', 'default_project/')
    try:
        validated = YaleSettings.model_validate({'default_folder': value}).default_folder
    except ValidationError as error:
        raise ValueError(f'{path.name}: default_folder must be a directory path.') from error
    return (path.resolve().parent / Path(validated).expanduser()).resolve()


def _optional_folder(content, path, key):
    value = content.get(key)
    if value is None:
        return None
    label = _source_label(path)
    try:
        validated = getattr(YaleSettings.model_validate({key: value}), key)
    except ValidationError as error:
        raise ValueError(f'{label}: {key} must be a directory path or null.') from error
    return (Path(path).resolve().parent / Path(validated).expanduser()).resolve()


def dem_folder(content, path):
    return _optional_folder(content, path, 'dem_folder')


def hillshade_folder(content, path):
    if 'hillshade_folder' not in content:
        return (Path(path).resolve().parent / 'hillshades').resolve()
    return _optional_folder(content, path, 'hillshade_folder')


def sinkholes_folder(content, path):
    if 'sinkholes_folder' not in content:
        return (Path(path).resolve().parent / 'sinkholes').resolve()
    return _optional_folder(content, path, 'sinkholes_folder')


def qgis_settings(content, path):
    label = _source_label(path)
    values = content.get('qgis', {})
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ValueError(f'{label}: qgis must contain only {", ".join(QGIS_DEFAULTS)}.')
    try:
        model = QgisSettings.model_validate(values)
    except ValidationError as error:
        raise ValueError(f'{label}: qgis: {format_validation_error(error)}') from error
    result = model.model_dump()
    base_dir = Path(path).resolve().parent
    repo_root = Path(__file__).resolve().parents[2]

    def _resolve_qgis_path(key, value):
        expanded = Path(value).expanduser()
        if expanded.is_absolute():
            return str(expanded.resolve())
        if key not in values:
            return str((repo_root / expanded).resolve())
        candidate = (base_dir / expanded).resolve()
        if not candidate.exists():
            bundled = (repo_root / expanded).resolve()
            if bundled.exists():
                return str(bundled)
        return str(candidate)

    if result['project_file'] is not None:
        result['project_file'] = str((base_dir / Path(result['project_file']).expanduser()).resolve())

    if result['script'] is not None:
        result['script'] = _resolve_qgis_path('script', result['script'])

    style = result['sinkholes_style_file']
    if style is not None and style.strip():
        result['sinkholes_style_file'] = _resolve_qgis_path('sinkholes_style_file', style)

    py_path = result['python_path']
    if py_path is not None:
        result['python_path'] = str(Path(py_path).expanduser())

    return result


def folder_cache(folder):
    return folder / '.cache' / 'full-resolution'


def center_pick_backend(content, path):
    label = _source_label(path)
    backend = content.get('center_pick_backend', 'auto')
    try:
        return YaleSettings.model_validate({'center_pick_backend': backend}).center_pick_backend
    except ValidationError as error:
        raise ValueError(f'{label}: center_pick_backend must be auto or python.') from error


def satellite_cache_tile_distances(content, path):
    label = _source_label(path)
    distance = content.get('satellite_cache_tile_distances', 10)
    try:
        return YaleSettings.model_validate(
            {'satellite_cache_tile_distances': distance}
        ).satellite_cache_tile_distances
    except ValidationError as error:
        raise ValueError(f'{label}: satellite_cache_tile_distances must be a non-negative finite number.') from error


def sidebar_sections(content, path):
    label = _source_label(path)
    entries = content.get('sidebar_sections', [])
    try:
        parsed = YaleSettings.model_validate({'sidebar_sections': entries}).sidebar_sections
    except ValidationError as error:
        raise ValueError(f'{label}: sidebar_sections: {format_validation_error(error)}') from error
    configured = {entry.section: entry.expanded for entry in parsed}
    for section in SIDEBAR_SECTIONS:
        configured.setdefault(section, True)
    return tuple(configured.items())


def mesh_settings(content, source):
    values = content.get('triangulation', {})
    if not isinstance(values, dict):
        raise ValueError(f'{source}: triangulation must contain only {", ".join(MESH_DEFAULTS)}.')
    try:
        return TriangulationSettings.model_validate(values).model_dump()
    except ValidationError as error:
        raise ValueError(f'{source}: triangulation: {format_validation_error(error)}') from error


def download_settings(content, source):
    values = content.get('downloads', {})
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ValueError(f'{source}: downloads must contain only {", ".join(DOWNLOAD_DEFAULTS)}.')
    try:
        return DownloadSettings.model_validate(values).model_dump()
    except ValidationError as error:
        raise ValueError(f'{source}: downloads: {format_validation_error(error)}') from error


def sinkhole_settings(content, source):
    values = content.get('sinkhole_extraction', {})
    if not isinstance(values, dict):
        raise ValueError(f'{source}: sinkhole_extraction must contain only {", ".join(SINKHOLE_DEFAULTS)}.')
    try:
        return SinkholeExtractionSettings.model_validate(values).model_dump()
    except ValidationError as error:
        raise ValueError(f'{source}: sinkhole_extraction: {format_validation_error(error)}') from error
