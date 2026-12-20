"""LAS class labels and a shared palette for the native renderer and legend."""
from colorsys import hsv_to_rgb
import re

# LAS 1.4 R15 standard names, shortened for the legend. Codes 8 and 12
# describe legacy classifications in point formats 0–5.
CLASSES = {
    0: ('Never classified', '#a2afb8'),
    1: ('Unclassified', '#c4ced8'),
    2: ('Ground', '#d7b97b'),
    3: ('Low vegetation', '#a3d891'),
    4: ('Medium vegetation', '#66ca82'),
    5: ('High vegetation', '#218f6a'),
    6: ('Building', '#e78e81'),
    7: ('Low noise', '#f45c86'),
    8: ('Model key (legacy)', '#81bfd1'),
    9: ('Water', '#569be2'),
    10: ('Rail', '#c49dd9'),
    11: ('Road surface', '#aaa7a1'),
    12: ('Overlap (legacy)', '#a099d7'),
    13: ('Wire guard', '#efce66'),
    14: ('Wire conductor', '#ffa34f'),
    15: ('Transmission tower', '#bd7c4c'),
    16: ('Wire connector', '#ee749e'),
    17: ('Bridge deck', '#8d98e7'),
    18: ('High noise', '#ca3869'),
    19: ('Overhead structure', '#ff6940'),
    20: ('Ignored ground', '#a98b61'),
    21: ('Snow', '#e4f4ff'),
    22: ('Temporal exclusion', '#bd83fa'),
}


def make_palette():
    colors = bytearray()
    used = {bytes.fromhex(hex_color[1:]) for _, hex_color in CLASSES.values()}
    for code in range(256):
        if code in CLASSES:
            rgb = bytes.fromhex(CLASSES[code][1][1:])
        else:
            hue = code * .61803398875 % 1
            saturation = (.48, .66, .84)[code // 8 % 3]
            value = (.72, .85, .98)[code // 3 % 3]
            rgb = bytes(round(255 * channel) for channel in hsv_to_rgb(hue, saturation, value))
            while rgb in used:
                rgb = rgb[:2] + bytes([(rgb[2] + 1) % 256])
            used.add(rgb)
        colors.extend(rgb + b'\xff')
    return bytes(colors)


PALETTE = make_palette()


def palette_with_overrides(colors):
    """Return an opaque RGBA lookup table indexed by LAS class code."""
    if not isinstance(colors, dict):
        raise ValueError('class_colors must map class codes to quoted "#RRGGBB" values.')
    palette = bytearray(PALETTE)
    seen = set()
    for key, color in colors.items():
        if type(key) is int:
            code = key
        elif isinstance(key, str) and re.fullmatch(r'[0-9]{1,3}', key):
            code = int(key)
        else:
            raise ValueError(f'Invalid class_colors code {key!r}. Use an integer from 0 to 255.')
        if not 0 <= code <= 255 or code in seen:
            raise ValueError(f'Class color code {code} must be unique and between 0 and 255.')
        if not isinstance(color, str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
            raise ValueError(f'Class {code} needs a quoted color in "#RRGGBB" format.')
        palette[code*4:code*4+3] = bytes.fromhex(color[1:])
        seen.add(code)
    return bytes(palette)


def class_label(code):
    if code in CLASSES:
        return f'{code}  {CLASSES[code][0]}'
    return f'Class {code}'


def format_share(count, total):
    share = 100 * count / total
    return '<0.01%' if 0 < share < .01 else f'{share:.2f}%'
