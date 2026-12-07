#!/usr/bin/env python3
"""Example post-export script that adds Terrain sinkhole GeoJSON layers to a QGIS project.

Copy this file into your project folder (or anywhere convenient), edit the
SCREAMING_SNAKE_CASE constants below, and set `sinkholes_script` in your
settings.yaml to point to your copy. Terrain will run it automatically after
exporting sinkhole points, passing the generated .geojson path as an argument.
"""
import glob
import os
from pathlib import Path
import sys

# =============================================================================
# Edit these constants for your QGIS project:
# =============================================================================
QGIS_PROJECT_FILE = "/path/to/your/project.qgz"
SINKHOLES_GROUP = "sinkholes"
SINKHOLES_STYLE_FILE = str(Path(__file__).resolve().parent / "sinkholes_layer_style.qml")  # Or "" for no style.
QGIS_PYTHON_PATH = ""  # Optional override (e.g. "/usr/share/qgis/python"), or "" to auto-detect.
# =============================================================================

_QGIS_PYTHON_CANDIDATES = {
    'linux': [
        '/usr/share/qgis/python',
        '/usr/lib/python3/dist-packages',
        '/usr/lib/qgis/python',
    ],
    'darwin': [
        '/Applications/QGIS.app/Contents/Resources/python',
        '/Applications/QGIS-LTR.app/Contents/Resources/python',
    ],
    'win32': [
        r'C:/Program Files/QGIS */apps/qgis/python',
    ],
}


def find_qgis_python():
    if QGIS_PYTHON_PATH:
        return QGIS_PYTHON_PATH
    for pattern in _QGIS_PYTHON_CANDIDATES.get(sys.platform, ()):
        for match in sorted(glob.glob(pattern), reverse=True):
            if os.path.isdir(match) and os.path.isdir(os.path.join(match, 'qgis')):
                return match
    return None


def init_qgis():
    qgis_python = find_qgis_python()
    if qgis_python is None:
        sys.exit(
            'Error: could not find the QGIS Python API on this system.\n'
            'Install QGIS (https://qgis.org) or set QGIS_PYTHON_PATH in this script.'
        )
    if qgis_python not in sys.path:
        sys.path.insert(0, qgis_python)
    try:
        from qgis.core import QgsApplication
    except ImportError as error:
        sys.exit(f'Error: could not import qgis.core from {qgis_python!r}: {error}')
    app = QgsApplication([], False)
    app.initQgis()
    return app


def get_or_create_group(root, name):
    group = root.findGroup(name)
    if group is None:
        group = root.addGroup(name)
    return group


def main():
    geojson_paths = [str(Path(arg).expanduser().resolve()) for arg in sys.argv[1:]]
    if not geojson_paths:
        sys.exit('Usage: add_sinkholes_to_qgis.py <sinkholes.geojson> [more.geojson ...]')

    project_path = Path(QGIS_PROJECT_FILE).expanduser().resolve()
    if str(project_path) == '/path/to/your/project.qgz':
        sys.exit('Error: edit QGIS_PROJECT_FILE at the top of this script first.')

    style_path = str(Path(SINKHOLES_STYLE_FILE).expanduser().resolve()) if SINKHOLES_STYLE_FILE else ''
    if style_path and not Path(style_path).is_file():
        sys.exit(f'Error: QML style file not found: {style_path}')

    app = init_qgis()
    try:
        from qgis.core import QgsProject, QgsVectorLayer

        project = QgsProject.instance()
        if project_path.is_file():
            if not project.read(str(project_path)):
                sys.exit(f'Error: could not read QGIS project {project_path}')
        else:
            project_path.parent.mkdir(parents=True, exist_ok=True)
            project.setFileName(str(project_path))

        root = project.layerTreeRoot()
        group = get_or_create_group(root, SINKHOLES_GROUP) if SINKHOLES_GROUP else root

        existing_sources = set()
        for layer in project.mapLayers().values():
            try:
                existing_sources.add(str(Path(layer.source()).resolve()))
            except OSError:
                existing_sources.add(layer.source())

        for path in geojson_paths:
            if path in existing_sources:
                continue
            name = Path(path).stem
            layer = QgsVectorLayer(path, name, 'ogr')
            if not layer.isValid():
                sys.exit(f'Error: could not load sinkholes vector layer from {path}')
            if style_path:
                layer.loadNamedStyle(style_path)
            project.addMapLayer(layer, False)
            node = group.addLayer(layer)
            if node is not None:
                node.setExpanded(False)

        if not project.write(str(project_path)):
            sys.exit(f'Error: could not write QGIS project {project_path}')
    finally:
        app.exitQgis()


if __name__ == '__main__':
    main()
