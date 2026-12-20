import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from yale.viewer_config import YaleSettings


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
    for filename in ('pixi.toml', 'pixi.lock', 'settings.yaml', 'README.md', 'install.sh'):
        (root / filename).write_text(f'{filename}\n', encoding='utf-8')
    (root / 'examples').mkdir()
    (root / 'examples' / 'add_to_qgis.py').write_text('# qgis\n', encoding='utf-8')
    (root / 'examples' / 'sinkholes_layer_style.qml').write_text('<qgis/>\n', encoding='utf-8')
    (root / 'rust_src').mkdir()
    (root / 'rust_src' / 'point_scan.rs').write_text('fn main() {}\n', encoding='utf-8')
    (root / 'tests').mkdir()
    (root / 'tests' / 'test_dummy.py').write_text('', encoding='utf-8')


class ReleaseScriptTests(unittest.TestCase):
    def test_detect_platform(self):
        self.assertEqual(release.detect_platform('linux', 'x86_64'), ('linux-x86_64', '.so'))
        self.assertEqual(release.detect_platform('linux', 'aarch64'), ('linux-arm64', '.so'))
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

            prefix = 'yale-1.2.3-linux-x86_64'
            with tarfile.open(archive, 'r:gz') as tar:
                members = {member.name: member for member in tar.getmembers()}
                example_text = tar.extractfile(f'{prefix}/example_settings.yaml').read().decode('utf-8')

            self.assertEqual(len(members), count)
            self.assertIn(f'{prefix}/bin/yale', members)
            self.assertEqual(members[f'{prefix}/bin/yale'].mode & 0o777, 0o755)
            self.assertIn(f'{prefix}/install.sh', members)
            self.assertEqual(members[f'{prefix}/install.sh'].mode & 0o777, 0o755)
            self.assertIn(f'{prefix}/.cache/point_scan.so', members)
            self.assertIn(f'{prefix}/src/yale/cli.py', members)
            self.assertIn(f'{prefix}/pixi.toml', members)
            self.assertIn(f'{prefix}/pixi.lock', members)
            self.assertIn(f'{prefix}/example_settings.yaml', members)
            self.assertIn('NOT loaded by YALE', example_text)
            self.assertIn('File > Settings', example_text)
            self.assertEqual(yaml.safe_load(example_text), YaleSettings().model_dump())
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

    def test_install_script_fresh_install_and_upgrade_preserves_user_files(self):
        real_install_sh = Path(__file__).resolve().parents[1] / 'install.sh'
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            source = tmp_path / 'release'
            install_dir = tmp_path / 'share' / 'yale'
            bin_dir = tmp_path / 'bin'
            fake_bin = tmp_path / 'fake_bin'
            fake_bin.mkdir()
            pixi_log = tmp_path / 'pixi.log'
            fake_pixi = fake_bin / 'pixi'
            fake_pixi.write_text(
                f'#!/usr/bin/env bash\necho "$PWD: $*" >> "{pixi_log}"\n',
                encoding='utf-8',
            )
            fake_pixi.chmod(0o755)

            make_fake_repo(source, '.so')
            (source / 'install.sh').write_text(real_install_sh.read_text(encoding='utf-8'), encoding='utf-8')
            (source / 'install.sh').chmod(0o755)

            env = {
                'HOME': str(tmp_path),
                'PATH': f'{fake_bin}:/usr/bin:/bin',
                'YALE_INSTALL_DIR': str(install_dir),
                'YALE_BIN_DIR': str(bin_dir),
            }
            result = subprocess.run(
                [str(source / 'install.sh')],
                cwd=source,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((bin_dir / 'yale').resolve(), (install_dir / 'bin' / 'yale').resolve())
            self.assertTrue((install_dir / '.cache' / 'point_scan.so').is_file())
            self.assertTrue((install_dir / 'settings.yaml').is_file())
            self.assertIn(f'{install_dir.resolve()}: install --locked', pixi_log.read_text(encoding='utf-8'))

            # Simulate user state and an upgrade with modified source files.
            (install_dir / '.pixi').mkdir()
            (install_dir / '.pixi' / 'sentinel').write_text('keep-pixi', encoding='utf-8')
            (install_dir / 'default_project').mkdir()
            (install_dir / 'default_project' / 'tile.laz').write_text('keep-tile', encoding='utf-8')
            (install_dir / 'settings.yaml').write_text('point_size_px: 9\n', encoding='utf-8')
            (source / 'src' / 'yale' / 'cli.py').write_text('def main(): return 42\n', encoding='utf-8')

            upgrade = subprocess.run(
                [str(source / 'install.sh')],
                cwd=source,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(upgrade.returncode, 0, upgrade.stderr)
            self.assertEqual((install_dir / '.pixi' / 'sentinel').read_text(encoding='utf-8'), 'keep-pixi')
            self.assertEqual((install_dir / 'default_project' / 'tile.laz').read_text(encoding='utf-8'), 'keep-tile')
            self.assertEqual((install_dir / 'settings.yaml').read_text(encoding='utf-8'), 'point_size_px: 9\n')
            self.assertIn('return 42', (install_dir / 'src' / 'yale' / 'cli.py').read_text(encoding='utf-8'))

    def test_web_install_script_downloads_verifies_and_runs_tarball_installer(self):
        from functools import partial
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
        import threading

        repo_root = Path(__file__).resolve().parents[1]
        web_installer = repo_root / 'docs' / 'install.sh'
        real_install_sh = repo_root / 'install.sh'
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            fake_repo = tmp_path / 'repo'
            dist_dir = tmp_path / 'dist'
            install_dir = tmp_path / 'share' / 'yale'
            bin_dir = tmp_path / 'bin'
            fake_bin = tmp_path / 'fake_bin'
            fake_bin.mkdir()
            pixi_log = tmp_path / 'pixi.log'
            fake_pixi = fake_bin / 'pixi'
            fake_pixi.write_text(
                f'#!/usr/bin/env bash\necho "$PWD: $*" >> "{pixi_log}"\n',
                encoding='utf-8',
            )
            fake_pixi.chmod(0o755)

            _platform_tag, kernel_ext = release.detect_platform()
            make_fake_repo(fake_repo, kernel_ext)
            (fake_repo / 'install.sh').write_text(real_install_sh.read_text(encoding='utf-8'), encoding='utf-8')
            (fake_repo / 'install.sh').chmod(0o755)
            release.build_release(root=fake_repo, output_dir=dist_dir, version='0.1.0', fix_rpath=False)

            class QuietHandler(SimpleHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

            handler = partial(QuietHandler, directory=str(dist_dir))
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f'http://127.0.0.1:{server.server_port}'
                env = {
                    'HOME': str(tmp_path),
                    'PATH': f'{fake_bin}:/usr/bin:/bin',
                    'YALE_VERSION': '0.1.0',
                    'YALE_DOWNLOAD_BASE': base_url,
                    'YALE_INSTALL_DIR': str(install_dir),
                    'YALE_BIN_DIR': str(bin_dir),
                }
                result = subprocess.run(
                    ['sh', str(web_installer)],
                    cwd=tmp_path,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            finally:
                server.shutdown()
                server.server_close()

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((bin_dir / 'yale').resolve(), (install_dir / 'bin' / 'yale').resolve())
            self.assertTrue((install_dir / 'example_settings.yaml').is_file())
            self.assertIn(f'{install_dir}: install --locked', pixi_log.read_text(encoding='utf-8'))
