"""Load prebuilt Rust kernels from viewer/.cache/."""
import ctypes
from pathlib import Path
import sys


def load_kernel(name, symbol, argtypes, restype=None):
    if sys.platform != 'linux':
        raise RuntimeError(f'Compiled Rust kernel {name!r} is only supported on Linux.')
    directory = Path(__file__).resolve().parents[2]
    library = directory / '.cache' / f'{name}.so'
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
