import hashlib
import importlib.util
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / 'scripts' / 'release.py'
SPEC = importlib.util.spec_from_file_location('yale_release_script', SCRIPT_PATH)
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def make_fake_repo(root, kernel_ext='.so'):
    (root / 'bin').mkdir(parents=True)
    (root / 'bin' / 'yale').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (root / 'src' / 'yale' / '__pycache__').mkdir(parents=True)
    (root / 'src' / 'yale' / '__init__.py').write_text('', encoding='utf-8')
    (root / 'src' / 'yale' / 'cli.py').write_text('def main(): return 0\n', encoding='utf-8')
    (root / 'src' / 'yale' / '__pycache__' / 'cli.cpython-313.pyc').write_bytes(b'pyc')
    (root / '.cache').mkdir(parents=True)
    for name in release.KERNELS:
        (root / '.cache' / f'{name}{kernel_ext}').write_bytes(b'fake-kernel')
    (root / 'pyproject.toml').write_text('[project]\nname = "yale"\nversion = "1.2.3"\n', encoding='utf-8')
    for filename in ('pixi.toml', 'pixi.lock', 'settings.yaml', 'README.md'):
        (root / filename).write_text(f'{filename}\n', encoding='utf-8')
    (root / 'rust_src').mkdir()
    (root / 'rust_src' / 'point_scan.rs').write_text('fn main() {}\n', encoding='utf-8')
    (root / 'tests').mkdir()
    (root / 'tests' / 'test_dummy.py').write_text('', encoding='utf-8')


class ReleaseScriptTests(unittest.TestCase):
    def test_detect_platform(self):
        self.assertEqual(release.detect_platform('linux', 'x86_64'), ('linux-x86_64', '.so'))
        self.assertEqual(release.detect_platform('darwin', 'arm64'), ('macos-arm64', '.dylib'))
        self.assertEqual(release.detect_platform('darwin', 'x86_64'), ('macos-x86_64', '.dylib'))
        with self.assertRaisesRegex(RuntimeError, 'Unsupported release platform'):
            release.detect_platform('win32', 'amd64')

    def test_build_linux_release_rewrites_rpath_and_excludes_dev_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            out = Path(tmp) / 'dist'
            make_fake_repo(root, '.so')

            with patch.object(release, 'rewrite_linux_rpath') as rewrite:
                archive, checksum, digest, count = release.build_release(
                    root=root,
                    output_dir=out,
                    sys_platform='linux',
                    machine='x86_64',
                )

            self.assertEqual(archive.name, 'yale-1.2.3-linux-x86_64.tar.gz')
            self.assertEqual(checksum.name, 'yale-1.2.3-linux-x86_64.tar.gz.sha256')
            self.assertEqual(rewrite.call_count, 3)
            self.assertEqual(digest, hashlib.sha256(archive.read_bytes()).hexdigest())
            self.assertEqual(checksum.read_text(encoding='utf-8'), f'{digest}  {archive.name}\n')

            with tarfile.open(archive, 'r:gz') as tar:
                members = {member.name: member for member in tar.getmembers()}

            self.assertEqual(len(members), count)
            prefix = 'yale-1.2.3-linux-x86_64'
            self.assertIn(f'{prefix}/bin/yale', members)
            self.assertEqual(members[f'{prefix}/bin/yale'].mode & 0o777, 0o755)
            self.assertIn(f'{prefix}/.cache/point_scan.so', members)
            self.assertIn(f'{prefix}/src/yale/cli.py', members)
            self.assertIn(f'{prefix}/pixi.toml', members)
            self.assertIn(f'{prefix}/pixi.lock', members)
            self.assertFalse(any('__pycache__' in name or name.endswith('.pyc') for name in members))
            self.assertFalse(any('rust_src/' in name or 'tests/' in name for name in members))

    def test_build_macos_release_packs_dylibs_without_patchelf(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            out = Path(tmp) / 'dist'
            make_fake_repo(root, '.dylib')

            with patch.object(release, 'rewrite_linux_rpath') as rewrite:
                archive, _checksum, _digest, _count = release.build_release(
                    root=root,
                    output_dir=out,
                    sys_platform='darwin',
                    machine='arm64',
                )

            rewrite.assert_not_called()
            self.assertEqual(archive.name, 'yale-1.2.3-macos-arm64.tar.gz')
            with tarfile.open(archive, 'r:gz') as tar:
                names = set(tar.getnames())
            self.assertIn('yale-1.2.3-macos-arm64/.cache/fill_dem.dylib', names)

    def test_missing_kernel_fails_with_clear_error(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            make_fake_repo(root, '.so')
            (root / '.cache' / 'fill_dem.so').unlink()

            with self.assertRaisesRegex(RuntimeError, r'Missing prebuilt Rust kernel.*fill_dem\.so'):
                release.build_release(
                    root=root,
                    output_dir=Path(tmp) / 'dist',
                    sys_platform='linux',
                    machine='x86_64',
                    fix_rpath=False,
                )
