"""Headless CLI and top-level command dispatcher for YALE."""
import argparse
import sys


def _run_aws_login(args):
    from yale.aws_credentials import CredentialError, login

    try:
        credentials = login(
            args.profile,
            identity_center=args.sso,
            region=args.region,
            save=not args.no_save_profile,
        )
    except KeyboardInterrupt:
        print('YALE: AWS sign-in cancelled.', file=sys.stderr)
        return 130
    except (CredentialError, OSError) as error:
        message = str(error) if isinstance(error, CredentialError) else 'Could not save the AWS profile preference.'
        print(f'YALE: {message}', file=sys.stderr)
        return 1

    message = f'Credentials available from {credentials.source}.'
    if credentials.expires:
        message += f' Current session expires {credentials.expires}.'
    print(message)
    return 0


def _run_aws(argv):
    parser = argparse.ArgumentParser(
        prog='yale aws',
        description='AWS credentials and sign-in.',
    )
    subparsers = parser.add_subparsers(dest='aws_command', metavar='COMMAND', required=True)

    login_parser = subparsers.add_parser(
        'login',
        help='Sign in to AWS via the AWS CLI and verify credentials',
        description='Sign in to AWS via the AWS CLI and verify credentials.',
    )
    login_parser.add_argument(
        '--profile',
        help="AWS CLI profile name (defaults to AWS_PROFILE, saved profile, or 'lidar-viewer')",
    )
    login_parser.add_argument(
        '--sso',
        action='store_true',
        help='Use IAM Identity Center (aws sso login) instead of console sign-in',
    )
    login_parser.add_argument(
        '--region',
        help="AWS region for console sign-in (defaults to AWS_REGION, AWS_DEFAULT_REGION, or 'us-east-1')",
    )
    login_parser.add_argument(
        '--no-save-profile',
        action='store_true',
        help="Do not save the selected profile as YALE's default",
    )
    login_parser.set_defaults(handler=_run_aws_login)

    args = parser.parse_args(argv)
    if args.sso and args.region is not None:
        login_parser.error('--region cannot be used with --sso')
    return args.handler(args)


def _run_viewer(argv):
    from yale.native_viewer import main as viewer_main
    return viewer_main(argv)


SUBCOMMANDS = {
    'aws': ('AWS credentials and sign-in', _run_aws),
    'viewer': ('Launch the interactive LiDAR viewer', _run_viewer),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in SUBCOMMANDS:
        return SUBCOMMANDS[args[0]][1](args[1:])

    parser = argparse.ArgumentParser(
        prog='yale',
        description='YALE (Yet Another Lidar Explorer) command-line interface.',
    )
    subparsers = parser.add_subparsers(dest='command', metavar='COMMAND', required=True)
    for name, (summary, _handler) in SUBCOMMANDS.items():
        subparsers.add_parser(name, help=summary)
    parser.parse_args(args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
