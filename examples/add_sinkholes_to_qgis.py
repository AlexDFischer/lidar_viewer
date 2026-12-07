#!/usr/bin/env python3
"""Add Terrain sinkhole GeoJSON file(s) to a QGIS project via CLI arguments."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_to_qgis import add_layers_to_qgis

DEFAULT_STYLE = str(Path(__file__).resolve().parent / 'sinkholes_layer_style.qml')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Path to the QGIS project (.qgz or .qgs).')
    parser.add_argument('--group', default='sinkholes', help='Layer group name for sinkhole points.')
    parser.add_argument('--style', default=DEFAULT_STYLE, help='Optional QML style file (empty string for none).')
    parser.add_argument('--qgis-python-path', default='', help='Optional QGIS Python API directory.')
    parser.add_argument('sinkholes', nargs='+', help='Sinkhole GeoJSON file(s) to add.')
    args = parser.parse_args()

    add_layers_to_qgis(
        args.project,
        sinkholes=args.sinkholes,
        sinkholes_group=args.group,
        sinkholes_style=args.style,
        qgis_python_path=args.qgis_python_path,
    )


if __name__ == '__main__':
    main()
