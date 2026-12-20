#!/usr/bin/env python3
"""Build a per-platform YALE release tarball with prebuilt Rust kernels."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib


KERNELS = ('point_scan', 'steep_faces', 'fill_dem')
ROOT_FILES = (
    'pyproject.toml', 'pixi.toml', 'pixi.lock', 'settings.yaml', 'README.md', 'install.sh',
    'examples/add_to_qgis.py', 'examples/sinkholes_layer_style.qml',
)
LINUX_RPATH = '$ORIGIN/../.pixi/envs/default/lib'
EXAMPLE_SETTINGS_HEADER = (
    '# Example YALE settings file showing all default values.\n'
    '#\n'
    '# This file is NOT loaded by YALE. To override defaults globally, edit\n'
    '# settings.yaml in this directory (or edit per-project overrides in a\n'
    "# project folder's settings.yaml). You can also edit settings in the\n"
    '# viewer via File > Settings.'
)


def repo_root():
    return Path(__file__).resolve().parents[1]


def project_version(root):
    with (root / 'pyproject.toml').open('rb') as file:
        data = tomllib.load(file)
    return data['project']['version']


def detect_platform(sys_platform=None, machine=None):
    sys_platform = sys.platform if sys_platform is None else sys_platform
    machine = platform.machine().lower() if machine is None else machine.lower()
    arch_map = {
        'x86_64': 'x86_64',
        'amd64': 'x86_64',
        'arm64': 'arm64',
        'aarch64': 'arm64',
    }
    arch = arch_map.get(machine)
    if sys_platform == 'linux' and arch in ('x86_64', 'arm64'):
        return f'linux-{arch}', '.so'
    if sys_platform == 'darwin' and arch in ('arm64', 'x86_64'):
        return f'macos-{arch}', '.dylib'
    raise RuntimeError(f'Unsupported release platform: {sys_platform} ({machine})')


def collect_source_files(root):
    src_root = root / 'src'
    files = []
    for path in sorted(src_root.rglob('*')):
        if not path.is_file():
            continue
        if '__pycache__' in path.parts or path.suffix in ('.pyc', '.pyo'):
            continue
        files.append(path.relative_to(root))
    return files


def rewrite_linux_rpath(kernel_path):
    patchelf = shutil.which('patchelf')
    if patchelf is None:
        raise RuntimeError(
            'patchelf is required on Linux to replace local RPATHs in release kernels. '
            'Run via `pixi run release` or install patchelf.'
        )
    subprocess.run(
        [patchelf, '--set-rpath', LINUX_RPATH, str(kernel_path)],
        check=True,
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_example_settings(root, destination):
    src_path = str(root / 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    from yale.viewer_config import YaleSettings, write_settings

    write_settings(destination, YaleSettings().model_dump(), header_comment=EXAMPLE_SETTINGS_HEADER)


def build_release(
    root=None,
    output_dir=None,
    version=None,
    sys_platform=None,
    machine=None,
    fix_rpath=True,
):
    root = repo_root() if root is None else Path(root).resolve()
    version = project_version(root) if version is None else version
    platform_tag, kernel_ext = detect_platform(sys_platform, machine)
    output_dir = (root / 'dist') if output_dir is None else Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    release_name = f'yale-{version}-{platform_tag}'
    archive_path = output_dir / f'{release_name}.tar.gz'
    checksum_path = output_dir / f'{release_name}.tar.gz.sha256'

    kernel_relpaths = [Path('.cache') / f'{name}{kernel_ext}' for name in KERNELS]
    missing = [str(rel) for rel in kernel_relpaths if not (root / rel).is_file()]
    if missing:
        raise RuntimeError(
            f'Missing prebuilt Rust kernel(s): {", ".join(missing)}. '
            'Run `pixi run build-kernels` first.'
        )

    required = [Path('bin/yale'), *(Path(name) for name in ROOT_FILES)]
    missing_files = [str(rel) for rel in required if not (root / rel).is_file()]
    if missing_files:
        raise RuntimeError(f'Missing required release file(s): {", ".join(missing_files)}')

    relpaths = [*required, *collect_source_files(root), *kernel_relpaths]
    generated = [Path('example_settings.yaml')]

    with tempfile.TemporaryDirectory() as staging_dir:
        staging_root = Path(staging_dir) / release_name
        for rel in relpaths:
            src = root / rel
            dst = staging_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        write_example_settings(root, staging_root / 'example_settings.yaml')

        (staging_root / 'bin' / 'yale').chmod(0o755)
        (staging_root / 'install.sh').chmod(0o755)

        if fix_rpath and kernel_ext == '.so':
            for rel in kernel_relpaths:
                rewrite_linux_rpath(staging_root / rel)

        all_relpaths = sorted([*relpaths, *generated])
        with tarfile.open(archive_path, 'w:gz') as tar:
            for rel in all_relpaths:
                tar.add(staging_root / rel, arcname=f'{release_name}/{rel.as_posix()}')

    digest = sha256_file(archive_path)
    checksum_path.write_text(f'{digest}  {archive_path.name}\n', encoding='utf-8')
    return archive_path, checksum_path, digest, len(all_relpaths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='Directory for release artifacts (default: dist/)')
    parser.add_argument('--version', help='Override version from pyproject.toml')
    parser.add_argument('--skip-rpath-fix', action='store_true', help='Skip patchelf RPATH rewrite on Linux')
    args = parser.parse_args(argv)
    try:
        archive_path, checksum_path, digest, count = build_release(
            output_dir=args.output_dir,
            version=args.version,
            fix_rpath=not args.skip_rpath_fix,
        )
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(f'release: {error}', file=sys.stderr)
        return 1
    size_kib = archive_path.stat().st_size / 1024
    print(f'Created {archive_path} ({size_kib:.1f} KiB, {count} files)')
    print(f'SHA-256: {digest} ({checksum_path.name})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
