"""Resolve AWS credentials for Terrain without writing keys or tokens."""
import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


class CredentialError(ValueError):
    pass


@dataclass
class ResolvedCredentials:
    values: dict[str, str] = field(repr=False)
    source: str
    expires: str | None = None


ENV_KEYS = {
    'AWS_ACCESS_KEY_ID': 'access_key_id',
    'AWS_SECRET_ACCESS_KEY': 'secret_access_key',
    'AWS_SESSION_TOKEN': 'session_token',
}


def config_directory():
    config = Path(os.environ.get('XDG_CONFIG_HOME', '')).expanduser()
    if not config.is_absolute():
        config = Path.home() / '.config'
    return config / 'lidar_viewer'


def profile_file():
    return config_directory() / 'aws-profile.json'


def validate_profile(value):
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise CredentialError('Enter a valid AWS CLI profile name.')
    profile = value.strip()
    if not profile or profile.startswith('-'):
        raise CredentialError('Enter a valid AWS CLI profile name.')
    return profile


def selected_profile(preferred=None):
    override = os.environ.get('AWS_PROFILE') or os.environ.get('AWS_DEFAULT_PROFILE')
    if override or preferred is not None:
        return validate_profile(override or preferred)
    try:
        with profile_file().open(encoding='utf-8') as file:
            return validate_profile(json.load(file)['profile'])
    except FileNotFoundError:
        return 'lidar-viewer'
    except (OSError, ValueError, KeyError, TypeError):
        raise CredentialError('Could not read the saved Terrain AWS profile.') from None


def save_profile(profile):
    save_preference(profile_file(), {'profile': validate_profile(profile)})


def save_preference(path, values):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(values, file)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def environment_credentials(environ):
    values = {key: environ.get(variable, '') for variable, key in ENV_KEYS.items()}
    if any(values.values()):
        if not values['access_key_id'] or not values['secret_access_key']:
            raise CredentialError('Set both AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or unset the AWS credential variables.')
        return ResolvedCredentials(values, 'AWS environment variables')
    return None


def aws_cli():
    program = shutil.which('aws')
    if program is None:
        raise CredentialError('Install AWS CLI v2 to use AWS profiles and browser sign-in.')
    return program


def cli_environment():
    env = os.environ.copy()
    env['AWS_PAGER'] = ''
    env['AWS_CLI_AUTO_PROMPT'] = 'off'
    return env


def browser_command(profile, identity_center=False):
    profile = selected_profile(profile)
    repo = Path(__file__).resolve().parents[2]
    aws_dir = Path.home() / '.aws'
    config = Path(os.environ.get('AWS_CONFIG_FILE') or aws_dir / 'config').expanduser()
    cache = (aws_dir / 'sso/cache' if identity_center else
             Path(os.environ.get('AWS_LOGIN_CACHE_DIRECTORY') or aws_dir / 'login/cache').expanduser())
    if any(path.resolve().is_relative_to(repo) for path in (config, cache)):
        raise CredentialError('Choose AWS config and cache locations outside the Terrain repository before signing in.')
    region = os.environ.get('AWS_REGION') or os.environ.get('AWS_DEFAULT_REGION') or 'us-east-1'
    operation = ['sso', 'login'] if identity_center else ['login', '--region', region]
    return [aws_cli(), *operation, '--profile', profile, '--no-cli-pager']


def resolve_credentials(profile=None):
    supplied = environment_credentials(os.environ)
    if supplied is not None:
        return supplied
    profile = selected_profile(profile)
    command = [aws_cli(), 'configure', 'export-credentials', '--format', 'process',
               '--profile', profile, '--no-cli-pager']
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=45, env=cli_environment())
        payload = json.loads(result.stdout)
        values = {key: payload[name] for name, key in (('AccessKeyId', 'access_key_id'),
                                                       ('SecretAccessKey', 'secret_access_key'))}
        token, expires = payload.get('SessionToken', ''), payload.get('Expiration')
        if payload.get('Version') != 1 or any(not isinstance(value, str) or not value for value in values.values()):
            raise ValueError('Invalid credential export')
        if not isinstance(token, str) or (expires is not None and not isinstance(expires, str)):
            raise ValueError('Invalid session metadata')
        values['session_token'] = token
        return ResolvedCredentials(values, f'AWS profile {profile}', expires)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        # CLI output may contain credential material, URLs, or device codes.
        raise CredentialError(f'Could not resolve credentials for AWS profile {profile}. Sign in or check your AWS CLI configuration.') from None


def main():
    parser = argparse.ArgumentParser(description='Check Terrain’s AWS credential source without printing keys.')
    parser.add_argument('--profile')
    parser.add_argument('--save-profile', action='store_true')
    args = parser.parse_args()
    try:
        credentials = resolve_credentials(args.profile)
        if args.save_profile and environment_credentials(os.environ) is None:
            if not (os.environ.get('AWS_PROFILE') or os.environ.get('AWS_DEFAULT_PROFILE')):
                save_profile(selected_profile(args.profile))
        print(json.dumps(dict(source=credentials.source, expires=credentials.expires)), flush=True)
        return 0
    except (CredentialError, OSError) as error:
        message = str(error) if isinstance(error, CredentialError) else 'Could not save the AWS profile preference.'
        print(json.dumps(dict(error=message)), flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
