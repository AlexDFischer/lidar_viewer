"""Load prebuilt Rust kernels from viewer/.cache/."""
import ctypes
from pathlib import Path
import sys


def shared_library_ext(platform=None):
    platform = sys.platform if platform is None else platform
    if platform == 'darwin':
        return '.dylib'
    if platform == 'linux':
        return '.so'
    raise RuntimeError(f'Compiled Rust kernels are only supported on Linux and macOS (not {platform!r}).')


def load_kernel(name, symbol, argtypes, restype=None):
    ext = shared_library_ext()
    directory = Path(__file__).resolve().parents[2]
    library = directory / '.cache' / f'{name}{ext}'
    if not library.is_file():
        raise RuntimeError(
            f'Compiled Rust kernel {library} not found. '
            f'Run `pixi run build-kernels` to build it.'
        )
    try:
        kernel = getattr(ctypes.CDLL(str(library)), symbol)
    except (OSError, AttributeError) as error:
        raise RuntimeError(
            f'Could not load {symbol} from {library}: {error}. '
            f'Rebuild with `pixi run build-kernels`.'
        ) from error
    kernel.argtypes = argtypes
    kernel.restype = restype
    return kernel
