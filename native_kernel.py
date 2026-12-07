"""Load optional Linux kernels built with the host C compiler."""
import ctypes
from pathlib import Path
import subprocess
import sys


def load_kernel(name, symbol, argtypes, restype=None):
    if sys.platform != 'linux':
        return None
    directory = Path(__file__).resolve().parent
    library = directory / '.cache' / f'{name}.so'
    source = directory / f'{name}.c'
    builder = directory / 'build-kernel.sh'

    def load():
        try:
            kernel = getattr(ctypes.CDLL(str(library)), symbol)
        except (OSError, AttributeError):
            return None
        kernel.argtypes = argtypes
        kernel.restype = restype
        return kernel

    try:
        current = library.stat().st_mtime_ns >= max(source.stat().st_mtime_ns, builder.stat().st_mtime_ns)
    except OSError:
        current = False
    if current:
        kernel = load()
        if kernel is not None:
            return kernel
    try:
        subprocess.run([str(builder), name], check=True, timeout=10,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return load()
