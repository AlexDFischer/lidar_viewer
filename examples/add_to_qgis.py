#!/usr/bin/env python3
"""Add Terrain hillshade GeoTIFFs and/or sinkhole GeoJSON layers to a QGIS project."""
import argparse
import glob
import os
from pathlib import Path
import sys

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


def find_qgis_python(override=''):
    if override:
        return override
    for pattern in _QGIS_PYTHON_CANDIDATES.get(sys.platform, ()):
        for match in sorted(glob.glob(pattern), reverse=True):
            if os.path.isdir(match) and os.path.isdir(os.path.join(match, 'qgis')):
                return match
    return None


def init_qgis(python_path=''):
    qgis_python = find_qgis_python(python_path)
    if qgis_python is None:
        sys.exit(
            'Error: could not find the QGIS Python API on this system.\n'
            'Install QGIS (https://qgis.org) or set qgis.python_path in settings.yaml.'
        )
    if qgis_python not in sys.path:
        sys.path.insert(0, qgis_python)
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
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


def add_layers_to_qgis(project_file, *, hillshades=(), hillshades_group='hillshades',
                       sinkholes=(), sinkholes_group='sinkholes', sinkholes_style='',
                       qgis_python_path=''):
    hillshade_paths = [str(Path(p).expanduser().resolve()) for p in hillshades]
    sinkhole_paths = [str(Path(p).expanduser().resolve()) for p in sinkholes]
    if not hillshade_paths and not sinkhole_paths:
        return

    project_path = Path(project_file).expanduser().resolve()
    style_path = str(Path(sinkholes_style).expanduser().resolve()) if sinkholes_style else ''
    if style_path and not Path(style_path).is_file():
        sys.exit(f'Error: QML style file not found: {style_path}')

    app = init_qgis(qgis_python_path)
    try:
        from qgis.core import QgsProject, QgsRasterLayer, QgsVectorLayer

        project = QgsProject.instance()
        if project_path.is_file():
            # Skip resolving existing raster/vector/network layers on read so adding layers stays fast.
            flags = getattr(QgsProject, 'FlagDontResolveLayers', None)
            ok = (project.read(str(project_path), QgsProject.ReadFlags(flags))
                  if flags is not None else project.read(str(project_path)))
            if not ok:
                sys.exit(f'Error: could not read QGIS project {project_path}')
        else:
            project_path.parent.mkdir(parents=True, exist_ok=True)
            project.setFileName(str(project_path))

        root = project.layerTreeRoot()
        existing_sources = set()
        for layer in project.mapLayers().values():
            try:
                existing_sources.add(str(Path(layer.source()).resolve()))
            except OSError:
                existing_sources.add(layer.source())

        if hillshade_paths:
            group = get_or_create_group(root, hillshades_group) if hillshades_group else root
            for tif_path in hillshade_paths:
                if tif_path in existing_sources:
                    continue
                layer = QgsRasterLayer(tif_path, Path(tif_path).stem)
                if not layer.isValid():
                    sys.exit(f'Error: could not load hillshade raster layer from {tif_path}')
                project.addMapLayer(layer, False)
                node = group.addLayer(layer)
                if node is not None:
                    node.setExpanded(False)
                existing_sources.add(tif_path)

        if sinkhole_paths:
            group = get_or_create_group(root, sinkholes_group) if sinkholes_group else root
            for geojson_path in sinkhole_paths:
                if geojson_path in existing_sources:
                    continue
                layer = QgsVectorLayer(geojson_path, Path(geojson_path).stem, 'ogr')
                if not layer.isValid():
                    sys.exit(f'Error: could not load sinkholes vector layer from {geojson_path}')
                if style_path:
                    layer.loadNamedStyle(style_path)
                project.addMapLayer(layer, False)
                node = group.addLayer(layer)
                if node is not None:
                    node.setExpanded(False)
                existing_sources.add(geojson_path)

        if not project.write(str(project_path)):
            sys.exit(f'Error: could not write QGIS project {project_path}')
    finally:
        app.exitQgis()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Path to the QGIS project (.qgz or .qgs).')
    parser.add_argument('--hillshades', nargs='+', default=[], help='Hillshade GeoTIFF file(s) to add.')
    parser.add_argument('--hillshades-group', default='hillshades', help='Layer group for hillshades.')
    parser.add_argument('--sinkholes', nargs='+', default=[], help='Sinkhole GeoJSON file(s) to add.')
    parser.add_argument('--sinkholes-group', default='sinkholes', help='Layer group for sinkhole points.')
    parser.add_argument('--sinkholes-style', default='', help='Optional QML style file for sinkhole layers.')
    parser.add_argument('--qgis-python-path', default='', help='Optional QGIS Python API directory.')
    args = parser.parse_args()

    if not args.hillshades and not args.sinkholes:
        parser.error('Specify at least one of --hillshades or --sinkholes.')

    add_layers_to_qgis(
        args.project,
        hillshades=args.hillshades,
        hillshades_group=args.hillshades_group,
        sinkholes=args.sinkholes,
        sinkholes_group=args.sinkholes_group,
        sinkholes_style=args.sinkholes_style,
        qgis_python_path=args.qgis_python_path,
    )


if __name__ == '__main__':
    main()
