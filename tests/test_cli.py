from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yale.aws_credentials as auth
import yale.cli as cli


CLI_EXPORT = {
    'Version': 1,
    'AccessKeyId': 'sensitive-key',
    'SecretAccessKey': 'sensitive-secret',
    'SessionToken': 'sensitive-token',
    'Expiration': '2026-12-20T06:00:00Z',
}


def fake_subprocess_run(login_code=0, export_payload=CLI_EXPORT):
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        if 'export-credentials' in command:
            return subprocess.CompletedProcess(command, 0, json.dumps(export_payload).encode())
        return subprocess.CompletedProcess(command, login_code)

    return calls, runner


class CliAwsLoginTests(unittest.TestCase):
    def test_console_login_verifies_credentials_saves_profile_and_hides_secrets(self):
        calls, runner = fake_subprocess_run()
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login', '--profile', 'survey', '--region', 'us-west-2'])
            saved_profile = auth.selected_profile()

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), '')
        self.assertIn('Credentials available from AWS profile survey.', stdout.getvalue())
        self.assertIn(CLI_EXPORT['Expiration'], stdout.getvalue())
        self.assertNotIn('sensitive', stdout.getvalue())
        self.assertEqual(
            calls[0][0],
            ['/usr/bin/aws', 'login', '--region', 'us-west-2', '--profile', 'survey', '--no-cli-pager'],
        )
        self.assertNotIn('capture_output', calls[0][1])
        self.assertIn('export-credentials', calls[1][0])
        self.assertEqual(saved_profile, 'survey')

    def test_sso_login_and_no_save_profile(self):
        calls, runner = fake_subprocess_run()
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login', '--profile', 'sso-user', '--sso', '--no-save-profile'])
            saved_exists = auth.profile_file().exists()

        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), '')
        self.assertEqual(
            calls[0][0],
            ['/usr/bin/aws', 'sso', 'login', '--profile', 'sso-user', '--no-cli-pager'],
        )
        self.assertFalse(saved_exists)

    def test_aws_profile_env_override_is_used_and_not_saved(self):
        calls, runner = fake_subprocess_run()
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory, 'AWS_PROFILE': 'env-profile'}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])
            saved_exists = auth.profile_file().exists()

        self.assertEqual(code, 0)
        self.assertIn('--profile', calls[0][0])
        self.assertEqual(calls[0][0][calls[0][0].index('--profile') + 1], 'env-profile')
        self.assertFalse(saved_exists)

    def test_region_with_sso_is_rejected(self):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exited:
            cli.main(['aws', 'login', '--sso', '--region', 'us-west-2'])
        self.assertEqual(exited.exception.code, 2)
        self.assertIn('--region cannot be used with --sso', stderr.getvalue())

    def test_env_credentials_block_profile_login(self):
        stdout, stderr = StringIO(), StringIO()
        env = {'AWS_ACCESS_KEY_ID': 'test-id', 'AWS_SECRET_ACCESS_KEY': 'test-secret'}
        with (patch.dict(os.environ, env, clear=True),
              patch.object(subprocess, 'run') as run,
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])

        self.assertEqual(code, 1)
        run.assert_not_called()
        self.assertIn('environment variables are set', stderr.getvalue())

    def test_failed_login_returns_error_and_does_not_save_profile(self):
        _calls, runner = fake_subprocess_run(login_code=1)
        stdout, stderr = StringIO(), StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=runner),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            code = cli.main(['aws', 'login', '--profile', 'survey'])
            saved_exists = auth.profile_file().exists()

        self.assertEqual(code, 1)
        self.assertIn('AWS browser sign-in failed', stderr.getvalue())
        self.assertFalse(saved_exists)

    def test_keyboard_interrupt_returns_130(self):
        stderr = StringIO()
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=KeyboardInterrupt),
              redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])

        self.assertEqual(code, 130)
        self.assertIn('cancelled', stderr.getvalue())

    def test_repo_cache_is_refused(self):
        stderr = StringIO()
        env = {'AWS_LOGIN_CACHE_DIRECTORY': str(Path(auth.__file__).parent)}
        with (TemporaryDirectory() as directory,
              patch.dict(os.environ, env, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run') as run,
              redirect_stderr(stderr)):
            code = cli.main(['aws', 'login'])

        self.assertEqual(code, 1)
        run.assert_not_called()
        self.assertIn('outside the YALE repository', stderr.getvalue())

    def test_aws_login_does_not_import_native_viewer(self):
        _calls, runner = fake_subprocess_run()
        saved_native = sys.modules.pop('yale.native_viewer', None)
        try:
            with (TemporaryDirectory() as directory,
                  patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True),
                  patch.object(Path, 'home', return_value=Path(directory)),
                  patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
                  patch.object(subprocess, 'run', side_effect=runner),
                  redirect_stdout(StringIO())):
                code = cli.main(['aws', 'login', '--no-save-profile'])
            self.assertEqual(code, 0)
            self.assertNotIn('yale.native_viewer', sys.modules)
        finally:
            if saved_native is not None:
                sys.modules['yale.native_viewer'] = saved_native

    def test_viewer_subcommand_dispatches_to_native_viewer(self):
        with patch('yale.native_viewer.main', return_value=0) as viewer_main:
            code = cli.main(['viewer', '--tile-dir', '/tmp/tiles'])
        self.assertEqual(code, 0)
        viewer_main.assert_called_once_with(['--tile-dir', '/tmp/tiles'])

    def test_missing_subcommand_exits_with_usage_without_importing_viewer(self):
        stderr = StringIO()
        saved_native = sys.modules.pop('yale.native_viewer', None)
        try:
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as exited:
                cli.main([])
            self.assertEqual(exited.exception.code, 2)
            self.assertIn('COMMAND', stderr.getvalue())
            self.assertNotIn('yale.native_viewer', sys.modules)
        finally:
            if saved_native is not None:
                sys.modules['yale.native_viewer'] = saved_native

    def test_bin_yale_works_via_symlink_without_pixi_env(self):
        repo_root = Path(__file__).resolve().parents[1]
        launcher = repo_root / 'bin' / 'yale'
        with TemporaryDirectory() as directory:
            symlink = Path(directory) / 'yale'
            symlink.symlink_to(launcher)
            env = {'PATH': '/usr/bin:/bin'}
            result = subprocess.run(
                [str(symlink), 'aws', 'login', '--help'],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('usage: yale aws login', result.stdout)
