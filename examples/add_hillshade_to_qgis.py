#!/usr/bin/env python3
"""Example post-export script that adds Terrain hillshade GeoTIFFs to a QGIS project.

Copy this file into your project folder (or anywhere convenient), edit the
ALL_CAPS constants below, and set `hillshade_script` in your settings.yaml to
point to your copy. Terrain will run it automatically after Build hillshade
writes a GeoTIFF, passing the generated .tif path as an argument.
"""
import glob
import os
from pathlib import Path
import sys

# =============================================================================
# Edit these constants for your QGIS project:
# =============================================================================
QGIS_PROJECT_FILE = "/home/alex/cave_gis/hummingbird.qgz"
HILLSHADES_GROUP = "hillshades"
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
    hillshade_paths = [str(Path(arg).expanduser().resolve()) for arg in sys.argv[1:]]
    if not hillshade_paths:
        sys.exit('Usage: add_hillshade_to_qgis.py <hillshade.tif> [more.tif ...]')

    project_path = Path(QGIS_PROJECT_FILE).expanduser().resolve()
    if str(project_path) == '/path/to/your/project.qgz':
        sys.exit('Error: edit QGIS_PROJECT_FILE at the top of this script first.')

    app = init_qgis()
    try:
        from qgis.core import QgsProject, QgsRasterLayer

        project = QgsProject.instance()
        if project_path.is_file():
            if not project.read(str(project_path)):
                sys.exit(f'Error: could not read QGIS project {project_path}')
        else:
            project_path.parent.mkdir(parents=True, exist_ok=True)
            project.setFileName(str(project_path))

        root = project.layerTreeRoot()
        group = get_or_create_group(root, HILLSHADES_GROUP) if HILLSHADES_GROUP else root

        existing_sources = set()
        for layer in project.mapLayers().values():
            try:
                existing_sources.add(str(Path(layer.source()).resolve()))
            except OSError:
                existing_sources.add(layer.source())

        for tif_path in hillshade_paths:
            if tif_path in existing_sources:
                continue
            name = Path(tif_path).stem
            layer = QgsRasterLayer(tif_path, name)
            if not layer.isValid():
                sys.exit(f'Error: could not load hillshade raster layer from {tif_path}')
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
