"""Global debug flag and lightweight structured logging utilities for YALE."""
from datetime import datetime, timezone
import os
import sys

DEBUG_ENV = 'YALE_DEBUG'
DEBUG_PREFIX = '[YALE DEBUG'


def _env_enabled():
    return os.environ.get(DEBUG_ENV, '').strip().lower() in ('1', 'true', 'yes', 'on')


DEBUG = _env_enabled()
_stream = None


def is_debug():
    """Return True if global debug logging is enabled."""
    return DEBUG


def set_debug(enabled=True):
    """Enable or disable global debug logging and propagate via YALE_DEBUG."""
    global DEBUG
    DEBUG = bool(enabled)
    if DEBUG:
        os.environ[DEBUG_ENV] = '1'
    else:
        os.environ.pop(DEBUG_ENV, None)


def set_debug_stream(stream):
    """Override the output stream used by debug_log (e.g. sys.stderr in JSON-IPC workers)."""
    global _stream
    _stream = stream


def debug_log(component, message):
    """Print a timestamped debug line to stdout (or configured stream) when DEBUG is True."""
    if not DEBUG:
        return
    stamp = datetime.now(timezone.utc).strftime('%H:%M:%S.%f')[:-3]
    target = sys.stdout if _stream is None else _stream
    print(f'{DEBUG_PREFIX} {stamp}] [{component}] {message}', file=target, flush=True)
