#!/usr/bin/env python3
"""Add Terrain hillshade GeoTIFF(s) to a QGIS project via CLI arguments."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_to_qgis import add_layers_to_qgis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Path to the QGIS project (.qgz or .qgs).')
    parser.add_argument('--group', default='hillshades', help='Layer group name for hillshades.')
    parser.add_argument('--qgis-python-path', default='', help='Optional QGIS Python API directory.')
    parser.add_argument('hillshades', nargs='+', help='Hillshade GeoTIFF file(s) to add.')
    args = parser.parse_args()

    add_layers_to_qgis(
        args.project,
        hillshades=args.hillshades,
        hillshades_group=args.group,
        qgis_python_path=args.qgis_python_path,
    )


if __name__ == '__main__':
    main()
