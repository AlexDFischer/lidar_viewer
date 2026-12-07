from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import stat
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import terrain.aws_credentials as auth


class CredentialTests(unittest.TestCase):
    def test_environment_credentials_take_precedence_over_profile_and_cli(self):
        with patch.dict(os.environ, {'AWS_ACCESS_KEY_ID': 'test-id',
                                     'AWS_SECRET_ACCESS_KEY': 'test-secret',
                                     'AWS_SESSION_TOKEN': 'test-token',
                                     'AWS_PROFILE': 'other'}, clear=True):
            with patch.object(auth, 'aws_cli') as cli:
                credentials = auth.resolve_credentials('lidar-viewer')
            cli.assert_not_called()
        self.assertEqual(credentials.values['session_token'], 'test-token')
        self.assertNotIn('test-secret', repr(credentials))
        self.assertEqual(credentials.source, 'AWS environment variables')

    def test_incomplete_environment_does_not_fall_back_to_a_profile(self):
        with patch.dict(os.environ, {'AWS_SESSION_TOKEN': 'orphaned-token'}, clear=True):
            with patch.object(auth, 'aws_cli') as cli:
                with self.assertRaisesRegex(auth.CredentialError, 'Set both'):
                    auth.resolve_credentials()
            cli.assert_not_called()

    def test_profile_preference_stores_only_name_and_honors_environment_override(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {'XDG_CONFIG_HOME': directory}, clear=True):
            self.assertEqual(auth.selected_profile(), 'lidar-viewer')
            auth.save_profile('survey')
            saved = auth.profile_file()
            self.assertEqual(json.loads(saved.read_text()), {'profile': 'survey'})
            self.assertEqual(auth.selected_profile(), 'survey')
            self.assertEqual(stat.S_IMODE(saved.stat().st_mode), 0o600)
            with patch.dict(os.environ, {'AWS_PROFILE': 'override'}):
                self.assertEqual(auth.selected_profile(), 'override')

    def test_cli_export_is_used_in_memory_and_checker_never_prints_credentials(self):
        cli_export = {'Version': 1, 'AccessKeyId': 'sensitive-key',
                      'SecretAccessKey': 'sensitive-secret', 'SessionToken': 'sensitive-token',
                      'Expiration': '2026-12-01T22:00:00Z'}
        output = StringIO()
        with (patch.dict(os.environ, {}, clear=True), patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess(
                  [], 0, json.dumps(cli_export).encode())) as run,
              patch('sys.argv', ['aws_credentials', '--profile=survey']), redirect_stdout(output)):
            self.assertEqual(auth.main(), 0)
        self.assertEqual(json.loads(output.getvalue()), {'source': 'AWS profile survey',
                                                        'expires': cli_export['Expiration']})
        self.assertIn('export-credentials', run.call_args.args[0])
        self.assertNotIn('sensitive', output.getvalue())

    def test_cli_failures_do_not_expose_cli_output(self):
        failure = subprocess.CalledProcessError(1, ['aws'], output=b'sensitive', stderr=b'sensitive')
        with (patch.dict(os.environ, {}, clear=True), patch.object(auth, 'aws_cli', return_value='/usr/bin/aws'),
              patch.object(subprocess, 'run', side_effect=failure)):
            with self.assertRaisesRegex(auth.CredentialError, '^Could not resolve credentials for AWS profile survey'):
                auth.resolve_credentials('survey')

    def test_browser_commands_use_cli_and_refuse_a_repo_cache(self):
        with (TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True),
              patch.object(Path, 'home', return_value=Path(directory)),
              patch.object(auth, 'aws_cli', return_value='/usr/bin/aws')):
            self.assertEqual(auth.browser_command('survey')[:4], ['/usr/bin/aws', 'login', '--region', 'us-east-1'])
            self.assertEqual(auth.browser_command('survey', True)[:3], ['/usr/bin/aws', 'sso', 'login'])
            with patch.dict(os.environ, {'AWS_LOGIN_CACHE_DIRECTORY': str(Path(auth.__file__).parent)}):
                with self.assertRaisesRegex(auth.CredentialError, 'outside the Terrain repository'):
                    auth.browser_command('survey')
