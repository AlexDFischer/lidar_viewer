"""Full-resolution OpenGL renderer, camera, and native viewer entry point."""
import argparse
import ctypes as C
from ctypes.util import find_library
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from yale.full_resolution import VERTEX, prepare
from yale.spatial_tiles import prepare_spatial
from yale.lidar_classes import PALETTE
from yale.las_header import point_cloud_path
from yale.viewer_config import default_folder, folder_cache, read_settings

VIEWER_DIR = Path(__file__).resolve().parents[2]
SETTINGS_PATH = VIEWER_DIR / 'settings.yaml'
DEFAULT_POINT_SIZE = 3

# Only the SDL functions needed to create a window, context, and handle input.
def init_sdl(hidden):
    ext = '.dylib' if sys.platform == 'darwin' else '.so'
    bundled = Path(sys.prefix) / f'lib/libSDL2{ext}'
    fallback = 'SDL2' if sys.platform == 'darwin' else 'SDL2-2.0'
    library = str(bundled) if bundled.is_file() else find_library(fallback)
    if not library:
        raise RuntimeError('SDL2 runtime library is required')
    sdl = C.CDLL(library)
    for name, result, args in [
        ('Init', C.c_int, [C.c_uint]),
        ('GetError', C.c_char_p, []),
        ('GL_SetAttribute', C.c_int, [C.c_int, C.c_int]),
        ('CreateWindow', C.c_void_p, [C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_int, C.c_uint]),
        ('GL_CreateContext', C.c_void_p, [C.c_void_p]),
        ('GL_GetProcAddress', C.c_void_p, [C.c_char_p]),
        ('GL_GetDrawableSize', None, [C.c_void_p, C.c_void_p, C.c_void_p]),
        ('GL_SetSwapInterval', C.c_int, [C.c_int]),
        ('GL_SwapWindow', None, [C.c_void_p]),
        ('GL_DeleteContext', None, [C.c_void_p]),
        ('DestroyWindow', None, [C.c_void_p]),
        ('Quit', None, []),
    ]:
        fn = getattr(sdl, 'SDL_' + name)
        fn.restype, fn.argtypes = result, args
    if sdl.SDL_Init(0x20):
        raise RuntimeError(sdl.SDL_GetError().decode())
    # Double buffer, 24-bit depth buffer, desktop OpenGL 2.1 or newer.
    for attribute, value in [(5, 1), (6, 24), (17, 2), (18, 1)]:
        sdl.SDL_GL_SetAttribute(attribute, value)
    window = sdl.SDL_CreateWindow(b'YALE | Full resolution', 0x2fff0000, 0x2fff0000,
                                  1280, 800, 0x02 | 0x20 | (0x08 if hidden else 0))
    context = sdl.SDL_GL_CreateContext(window) if window else None
    if not context:
        error = sdl.SDL_GetError().decode()
        sdl.SDL_Quit()
        raise RuntimeError(error)
    sdl.SDL_GL_SetSwapInterval(int(not hidden))
    return sdl, window, context


VERTEX_SHADER = b'''#version 120
attribute vec3 xyz;
attribute float intensity;
attribute float classification;
uniform mat4 camera;
uniform vec2 elevation;
uniform float intensityMax;
uniform int mode;
uniform int filterClasses;
uniform sampler2D classPalette;
uniform vec3 groundLimit;
varying vec3 color;

void main() {
    gl_Position = camera * vec4(xyz, 1.0);
    vec2 offset = xyz.xy - groundLimit.xy;
    if (groundLimit.z > 0.0 && dot(offset, offset) > groundLimit.z) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    vec4 entry;
    if (mode == 1 || filterClasses != 0)
        entry = texture2D(classPalette, vec2((classification + 0.5) / 256.0, 0.5));
    if (filterClasses != 0 && entry.a < 0.5) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    float t = clamp((xyz.z - elevation.x) / max(elevation.y - elevation.x, 0.001), 0.0, 1.0);
    color = mix(vec3(0.18, 0.36, 0.52), vec3(1.0, 0.86, 0.62), t);
    if (mode == 1)
        color = entry.rgb;
    if (mode == 2)
        color = vec3(0.2 + 0.8 * sqrt(clamp(intensity / intensityMax, 0.0, 1.0)));
    if (mode == 3)
        color = vec3(0.035, 0.06, 0.085);
    if (mode == 4)
        color = vec3(1.0, 0.86, 0.2);
}
'''
FRAGMENT_SHADER = b'''#version 120
uniform int mode;
uniform int roundPoints;
varying vec3 color;
void main() {
    if (roundPoints != 0 && mode < 3) {
        vec2 offset = gl_PointCoord - vec2(0.5);
        if (dot(offset, offset) > 0.25)
            discard;
    }
    gl_FragColor = vec4(color, 1.0);
}
'''
MESH_VERTEX_SHADER = b'''#version 120
attribute vec3 xyz;
attribute float classification;
uniform mat4 camera;
uniform sampler2D classPalette;
varying vec3 position;
void main() {
    position = xyz;
    vec4 color = texture2D(classPalette, vec2((classification + 0.5) / 256.0, 0.5));
    gl_FrontColor = gl_BackColor = color;
    gl_Position = camera * vec4(xyz, 1.0);
}
'''
MESH_FRAGMENT_SHADER = b'''#version 120
varying vec3 position;
uniform vec3 groundLimit;
uniform int satelliteCount;
uniform sampler2D satelliteImage0;
uniform vec3 satelliteU0;
uniform vec3 satelliteV0;
uniform sampler2D satelliteImage1;
uniform vec3 satelliteU1;
uniform vec3 satelliteV1;
uniform sampler2D satelliteImage2;
uniform vec3 satelliteU2;
uniform vec3 satelliteV2;
void main() {
    vec3 normal = normalize(cross(dFdx(position), dFdy(position)));
    vec2 offset = position.xy - groundLimit.xy;
    if (groundLimit.z > 0.0 && dot(offset, offset) > groundLimit.z)
        discard;
    if (normal.z < 0.0)
        normal = -normal;
    float shade = 0.32 + 0.68 * max(0.0, dot(normal, normalize(vec3(-0.45, 0.55, 0.75))));
    if (satelliteCount > 0) {
        vec3 xy = vec3(position.xy, 1.0);
        vec2 uv0 = vec2(dot(xy, satelliteU0), dot(xy, satelliteV0));
        if (all(greaterThanEqual(uv0, vec2(0.0))) && all(lessThanEqual(uv0, vec2(1.0)))) {
            gl_FragColor = vec4(mix(0.7, 1.0, shade) * texture2D(satelliteImage0, uv0).rgb, 1.0);
            return;
        }
        if (satelliteCount > 1) {
            vec2 uv1 = vec2(dot(xy, satelliteU1), dot(xy, satelliteV1));
            if (all(greaterThanEqual(uv1, vec2(0.0))) && all(lessThanEqual(uv1, vec2(1.0)))) {
                gl_FragColor = vec4(mix(0.7, 1.0, shade) * texture2D(satelliteImage1, uv1).rgb, 1.0);
                return;
            }
        }
        if (satelliteCount > 2) {
            vec2 uv2 = vec2(dot(xy, satelliteU2), dot(xy, satelliteV2));
            if (all(greaterThanEqual(uv2, vec2(0.0))) && all(lessThanEqual(uv2, vec2(1.0)))) {
                gl_FragColor = vec4(mix(0.7, 1.0, shade) * texture2D(satelliteImage2, uv2).rgb, 1.0);
                return;
            }
        }
    }
    gl_FragColor = vec4(shade * gl_Color.rgb, 1.0);
}
'''
DEM_VERTEX_SHADER = b'''#version 120
attribute vec3 xyz;
attribute vec4 color;
attribute float depth;
uniform mat4 camera;
varying vec3 position;
varying vec3 faceColor;
varying float vDepth;
void main() {
    position = xyz;
    faceColor = color.rgb;
    vDepth = depth;
    gl_Position = camera * vec4(xyz, 1.0);
}
'''
DEM_FRAGMENT_SHADER = b'''#version 120
varying vec3 position;
varying vec3 faceColor;
varying float vDepth;
uniform vec3 groundLimit;
uniform vec3 depthLogParams;
uniform sampler2D depthPalette;
uniform int satelliteCount;
uniform sampler2D satelliteImage0;
uniform vec3 satelliteU0;
uniform vec3 satelliteV0;
uniform sampler2D satelliteImage1;
uniform vec3 satelliteU1;
uniform vec3 satelliteV1;
uniform sampler2D satelliteImage2;
uniform vec3 satelliteU2;
uniform vec3 satelliteV2;
void main() {
    vec3 normal = normalize(cross(dFdx(position), dFdy(position)));
    vec2 offset = position.xy - groundLimit.xy;
    if (groundLimit.z > 0.0 && dot(offset, offset) > groundLimit.z)
        discard;
    if (normal.z < 0.0)
        normal = -normal;
    float shade = 0.32 + 0.68 * max(0.0, dot(normal, normalize(vec3(-0.45, 0.55, 0.75))));
    if (satelliteCount > 0) {
        vec3 xy = vec3(position.xy, 1.0);
        vec2 uv0 = vec2(dot(xy, satelliteU0), dot(xy, satelliteV0));
        if (all(greaterThanEqual(uv0, vec2(0.0))) && all(lessThanEqual(uv0, vec2(1.0)))) {
            gl_FragColor = vec4(mix(0.7, 1.0, shade) * texture2D(satelliteImage0, uv0).rgb, 1.0);
            return;
        }
        if (satelliteCount > 1) {
            vec2 uv1 = vec2(dot(xy, satelliteU1), dot(xy, satelliteV1));
            if (all(greaterThanEqual(uv1, vec2(0.0))) && all(lessThanEqual(uv1, vec2(1.0)))) {
                gl_FragColor = vec4(mix(0.7, 1.0, shade) * texture2D(satelliteImage1, uv1).rgb, 1.0);
                return;
            }
        }
        if (satelliteCount > 2) {
            vec2 uv2 = vec2(dot(xy, satelliteU2), dot(xy, satelliteV2));
            if (all(greaterThanEqual(uv2, vec2(0.0))) && all(lessThanEqual(uv2, vec2(1.0)))) {
                gl_FragColor = vec4(mix(0.7, 1.0, shade) * texture2D(satelliteImage2, uv2).rgb, 1.0);
                return;
            }
        }
    }
    vec3 baseColor = faceColor;
    if (vDepth > 0.0) {
        float t = clamp((log(max(vDepth, depthLogParams.x)) - depthLogParams.y) * depthLogParams.z, 0.0, 1.0);
        baseColor = texture2D(depthPalette, vec2((t * 255.0 + 0.5) / 256.0, 0.5)).rgb;
    }
    gl_FragColor = vec4(shade * baseColor, 1.0);
}
'''
CAVE_VERTEX_SHADER = b'''#version 120
attribute vec3 xyz;
attribute vec4 color;
uniform mat4 camera;
varying vec4 vColor;
void main() {
    vColor = color;
    gl_Position = camera * vec4(xyz, 1.0);
}
'''
CAVE_FRAGMENT_SHADER = b'''#version 120
uniform float alpha;
varying vec4 vColor;
void main() {
    gl_FragColor = vec4(vColor.rgb, vColor.a * alpha);
}
'''


def face_color_indices(faces, point_classes, rarity_rank):
    """Put each face's winning class on its final vertex, preserving winding."""
    classes = point_classes[faces]
    a, b, c = classes.T
    distinct = (a != b) & (a != c) & (b != c)
    winner = np.full(len(faces), 2, dtype=np.int8)
    winner[(a == b) & (a != c)] = 0
    winner[distinct] = rarity_rank[classes[distinct]].argmin(axis=1)
    ordered = faces.copy()
    for index, rotation in ((0, [1, 2, 0]), (1, [2, 0, 1])):
        mask = winner == index
        ordered[mask] = faces[mask][:, rotation]
    return ordered


class Renderer:
    def __init__(self, lookup, palette=PALETTE):
        self.lookup = lookup
        self.palette_rgba = palette
        u, i, f, p, s = C.c_uint, C.c_int, C.c_float, C.c_void_p, C.c_char_p
        for name, result, args in [
            ('GetString', s, [u]), ('GetError', u, []), ('Finish', None, []),
            ('CreateShader', u, [u]), ('ShaderSource', None, [u, i, p, p]),
            ('CompileShader', None, [u]), ('GetShaderiv', None, [u, u, p]),
            ('GetShaderInfoLog', None, [u, i, p, p]), ('DeleteShader', None, [u]),
            ('CreateProgram', u, []), ('DeleteProgram', None, [u]), ('AttachShader', None, [u, u]), ('LinkProgram', None, [u]),
            ('GetProgramiv', None, [u, u, p]), ('GetProgramInfoLog', None, [u, i, p, p]),
            ('UseProgram', None, [u]), ('GetAttribLocation', i, [u,s]),
            ('GetUniformLocation', i, [u,s]), ('Uniform1i', None, [i,i]),
            ('BindAttribLocation', None, [u, u, s]),
            ('Uniform1f', None, [i,f]), ('Uniform2f', None, [i,f,f]),
            ('Uniform3f', None, [i,f,f,f]),
            ('UniformMatrix4fv', None, [i,i,C.c_ubyte,p]),
            ('GenBuffers', None, [i,p]), ('DeleteBuffers', None, [i,p]), ('BindBuffer', None, [u,u]),
            ('BufferData', None, [u,C.c_ssize_t,p,u]),
            ('BufferSubData', None, [u,C.c_ssize_t,C.c_ssize_t,p]),
            ('EnableVertexAttribArray', None, [u]),
            ('VertexAttribPointer', None, [u,i,u,C.c_ubyte,i,p]),
            ('Viewport', None, [i,i,i,i]), ('ClearColor', None, [f,f,f,f]),
            ('Clear', None, [u]), ('Enable', None, [u]), ('Disable', None, [u]),
            ('ShadeModel', None, [u]),
            ('DrawArrays', None, [u,i,i]),
            ('DrawElements', None, [u,i,u,p]),
            ('GenTextures', None, [i,p]), ('DeleteTextures', None, [i,p]),
            ('ActiveTexture', None, [u]), ('BindTexture', None, [u,u]), ('TexParameteri', None, [u,u,i]),
            ('TexImage2D', None, [u,i,i,i,i,i,u,u,p]),
            ('TexSubImage2D', None, [u,i,i,i,i,i,u,u,p]),
            ('PointSize', None, [f]), ('LineWidth', None, [f]),
            ('BlendFunc', None, [u, u]), ('DepthMask', None, [C.c_ubyte]),
            ('ReadPixels', None, [i,i,i,i,u,u,p]),
        ]:
            address = lookup(('gl' + name).encode())
            if not address:
                raise RuntimeError(f'OpenGL function gl{name} unavailable')
            setattr(self, name, C.CFUNCTYPE(result, *args)(address))

        program = self.compile_program(VERTEX_SHADER, FRAGMENT_SHADER)
        self.program = program
        self.UseProgram(program)
        self.uniforms = {key: self.GetUniformLocation(program, key.encode()) for key in
                         ('camera', 'elevation', 'intensityMax', 'mode', 'filterClasses', 'classPalette', 'roundPoints',
                          'groundLimit')}
        self.attributes = [(self.GetAttribLocation(program, name), size, kind, offset)
                           for name, size, kind, offset in
                           [(b'xyz', 3, 0x1406, 0), (b'intensity', 1, 0x1403, 12),
                            (b'classification', 1, 0x1401, 14)]]
        self.Enable(0x0b71)
        self.Enable(0x8861)  # GL_POINT_SPRITE provides gl_PointCoord on the compatibility context.
        self.ClearColor(0.035, 0.06, 0.085, 1.0)
        self.count = 0
        self.buffer = C.c_uint()
        self.mesh_buffer = C.c_uint()
        self.mesh_program = 0
        self.dem_buffer = C.c_uint()
        self.dem_palette = C.c_uint()
        self.dem_program = 0
        self.dem_blocks = None
        self.dem_count = 0
        self.dem_depth_params = (0.3, math.log(0.3), 1.0 / (math.log(6.0) - math.log(0.3)))
        self.cave_program = 0
        self.cave_line_buffer = C.c_uint()
        self.cave_line_count = 0
        self.cave_passage_buffer = C.c_uint()
        self.cave_passage_count = 0
        self.cave_marker_buffer = C.c_uint()
        self.satellite_textures = [C.c_uint(), C.c_uint(), C.c_uint()]
        self.satellite_layers = [None, None, None]
        self.filter_classes = False
        self.hidden_classes = frozenset()
        self.class_counts = np.zeros(256, dtype=np.int64)

        self.palette = C.c_uint()
        self.GenTextures(1, C.byref(self.palette))
        self.ActiveTexture(0x84c1)  # GL_TEXTURE1
        self.BindTexture(0x0de1, self.palette)
        self.TexParameteri(0x0de1, 0x2801, 0x2600)
        self.TexParameteri(0x0de1, 0x2800, 0x2600)
        self.TexImage2D(0x0de1, 0, 0x1908, 256, 1, 0, 0x1908, 0x1401, self.palette_rgba)
        self.Uniform1i(self.uniforms['classPalette'], 1)
        self.ActiveTexture(0x84c0)
        self.check_error('classification palette upload')

    def compile_program(self, vertex, fragment, locations=()):
        program = self.CreateProgram()
        shaders = []
        try:
            for kind, code in [(0x8b31, vertex), (0x8b30, fragment)]:
                shader = self.CreateShader(kind)
                shaders.append(shader)
                source = C.c_char_p(code)
                self.ShaderSource(shader, 1, C.byref(source), None)
                self.CompileShader(shader)
                self.check_status(shader, self.GetShaderiv, self.GetShaderInfoLog, 0x8b81)
                self.AttachShader(program, shader)
            for name, location in locations:
                self.BindAttribLocation(program, location, name)
            self.LinkProgram(program)
            self.check_status(program, self.GetProgramiv, self.GetProgramInfoLog, 0x8b82)
        except Exception:
            self.DeleteProgram(program)
            raise
        finally:
            for shader in shaders:
                self.DeleteShader(shader)
        return program

    @staticmethod
    def check_status(obj, get_status, get_log, field):
        status = C.c_int()
        get_status(obj, field, C.byref(status))
        if not status.value:
            log = C.create_string_buffer(8192)
            get_log(obj, len(log), None, log)
            raise RuntimeError(log.value.decode(errors='replace'))

    def check_error(self, stage):
        error = self.GetError()
        if error:
            raise RuntimeError(f'OpenGL error 0x{error:04x} during {stage}')

    def upload(self, path, info, blocks, count_classes=False, *, class_counts=None):
        self.UseProgram(self.program)
        count = info['count']
        if count > 2**31 - 1:
            raise ValueError('Tile exceeds the OpenGL vertex count limit')
        points = np.memmap(path, mode='r', dtype=VERTEX, shape=(count,))
        buffer = C.c_uint()
        self.GenBuffers(1, C.byref(buffer))
        if class_counts is None:
            class_counts = np.zeros(256, dtype=np.int64)
        else:
            count_classes = False
        try:
            self.BindBuffer(0x8892, buffer)
            self.BufferData(0x8892, points.nbytes, None, 0x88e4)
            self.check_error('vertex buffer allocation')
            chunk_bytes = 32 * 1024**2
            for offset in range(0, points.nbytes, chunk_bytes):
                self.BufferSubData(0x8892, offset, min(chunk_bytes, points.nbytes - offset),
                                   points.ctypes.data + offset)
                if count_classes:
                    batch = points[offset // VERTEX.itemsize:(offset + chunk_bytes) // VERTEX.itemsize]
                    class_counts += np.bincount(batch['classification'], minlength=256)
            self.Finish()
            self.check_error('full tile upload')
        except Exception:
            self.DeleteBuffers(1, C.byref(buffer))
            self.BindBuffer(0x8892, self.buffer)
            raise
        for location, size, kind, offset in self.attributes:
            self.EnableVertexAttribArray(location)
            self.VertexAttribPointer(location, size, kind, 0, VERTEX.itemsize, C.c_void_p(offset))
        self.Uniform2f(self.uniforms['elevation'], info['bounds'][2] - info['origin'][2],
                       info['bounds'][5] - info['origin'][2])
        self.Uniform1f(self.uniforms['intensityMax'], info['intensity_max'])
        self.DeleteBuffers(1, C.byref(self.buffer))
        self.buffer = buffer
        self.class_counts = class_counts
        self.point_classes = points['classification']
        self.count = count
        self.blocks = blocks
        self.clear_mesh()
        self.clear_dem()

    def clear_mesh(self):
        if self.mesh_buffer.value:
            self.DeleteBuffers(1, C.byref(self.mesh_buffer))
            self.mesh_buffer.value = 0

    def clear_dem(self):
        if self.dem_buffer.value:
            self.DeleteBuffers(1, C.byref(self.dem_buffer))
            self.dem_buffer.value = 0
        self.dem_blocks = None
        self.dem_count = 0

    def clear_cave(self):
        for buf in (self.cave_line_buffer, self.cave_passage_buffer, self.cave_marker_buffer):
            if buf.value:
                self.DeleteBuffers(1, C.byref(buf))
                buf.value = 0
        self.cave_line_count = 0
        self.cave_passage_count = 0

    def _ensure_cave_program(self):
        if not self.cave_program:
            self.cave_program = self.compile_program(
                CAVE_VERTEX_SHADER, CAVE_FRAGMENT_SHADER,
                locations=((b'xyz', self.attributes[0][0]),
                           (b'color', self.attributes[1][0])),
            )
            self.cave_camera = self.GetUniformLocation(self.cave_program, b'camera')
            self.cave_alpha = self.GetUniformLocation(self.cave_program, b'alpha')

    def upload_cave(self, line_vertices, passage_vertices=None):
        self._ensure_cave_program()
        self.clear_cave()
        line_vertices = np.ascontiguousarray(line_vertices)
        if len(line_vertices):
            buf = C.c_uint()
            self.GenBuffers(1, C.byref(buf))
            try:
                self.BindBuffer(0x8892, buf)
                self.BufferData(0x8892, line_vertices.nbytes, line_vertices.ctypes.data, 0x88e4)
                self.check_error('cave centerline upload')
            except Exception:
                self.DeleteBuffers(1, C.byref(buf))
                raise
            self.cave_line_buffer = buf
            self.cave_line_count = len(line_vertices)
        if passage_vertices is not None and len(passage_vertices):
            passage_vertices = np.ascontiguousarray(passage_vertices)
            buf = C.c_uint()
            self.GenBuffers(1, C.byref(buf))
            try:
                self.BindBuffer(0x8892, buf)
                self.BufferData(0x8892, passage_vertices.nbytes, passage_vertices.ctypes.data, 0x88e4)
                self.check_error('cave passage upload')
            except Exception:
                self.DeleteBuffers(1, C.byref(buf))
                raise
            self.cave_passage_buffer = buf
            self.cave_passage_count = len(passage_vertices)
        self.BindBuffer(0x8892, self.buffer)

    def draw_cave(self, camera, *, show_passages=False, xray=True, line_width=2.0,
                  selected_xyz=None, pixel_ratio=1.0):
        if not self.cave_program or (not self.cave_line_count and not self.cave_passage_count):
            return 0
        self.UseProgram(self.cave_program)
        self.UniformMatrix4fv(self.cave_camera, 1, 0, camera.ctypes.data)
        self.EnableVertexAttribArray(self.attributes[0][0])
        self.EnableVertexAttribArray(self.attributes[1][0])
        self.DisableVertexAttribArray(self.attributes[2][0]) if hasattr(self, 'DisableVertexAttribArray') else None

        drawn = 0
        # 1. Depth-tested passage walls (optional)
        if show_passages and self.cave_passage_count and self.cave_passage_buffer.value:
            self.BindBuffer(0x8892, self.cave_passage_buffer)
            self.VertexAttribPointer(self.attributes[0][0], 3, 0x1406, 0, 16, C.c_void_p(0))
            self.VertexAttribPointer(self.attributes[1][0], 4, 0x1401, 1, 16, C.c_void_p(12))
            self.Enable(0x0b71)  # GL_DEPTH_TEST
            self.Enable(0x0be2)  # GL_BLEND
            self.BlendFunc(0x0302, 0x0303)
            self.Uniform1f(self.cave_alpha, 0.85)
            self.DrawArrays(0x0004, 0, self.cave_passage_count)
            self.Disable(0x0be2)
            drawn += self.cave_passage_count // 3

        # 2. Centerlines (depth-tested full brightness + optional X-ray ghost pass behind terrain)
        if self.cave_line_count and self.cave_line_buffer.value:
            self.BindBuffer(0x8892, self.cave_line_buffer)
            self.VertexAttribPointer(self.attributes[0][0], 3, 0x1406, 0, 16, C.c_void_p(0))
            self.VertexAttribPointer(self.attributes[1][0], 4, 0x1401, 1, 16, C.c_void_p(12))
            self.LineWidth(max(1.0, float(line_width) * float(pixel_ratio)))
            if xray:
                self.Disable(0x0b71)  # GL_DEPTH_TEST
                self.DepthMask(0)
                self.Enable(0x0be2)  # GL_BLEND
                self.BlendFunc(0x0302, 0x0303)
                self.Uniform1f(self.cave_alpha, 0.45)
                self.DrawArrays(0x0001, 0, self.cave_line_count)
                self.Disable(0x0be2)
                self.DepthMask(1)
                self.Enable(0x0b71)
            self.Uniform1f(self.cave_alpha, 1.0)
            self.DrawArrays(0x0001, 0, self.cave_line_count)
            self.LineWidth(1.0)
            drawn += self.cave_line_count // 2

        # 3. Selected station highlight marker
        if selected_xyz is not None:
            marker = np.zeros(2, dtype=[('xyz', np.float32, 3), ('color', np.uint8, 4)])
            marker['xyz'] = np.asarray(selected_xyz, dtype=np.float32)
            marker['color'][0] = (9, 15, 22, 255)
            marker['color'][1] = (255, 220, 51, 255)
            if not self.cave_marker_buffer.value:
                self.GenBuffers(1, C.byref(self.cave_marker_buffer))
            self.BindBuffer(0x8892, self.cave_marker_buffer)
            self.BufferData(0x8892, marker.nbytes, marker.ctypes.data, 0x88e8)
            self.VertexAttribPointer(self.attributes[0][0], 3, 0x1406, 0, 16, C.c_void_p(0))
            self.VertexAttribPointer(self.attributes[1][0], 4, 0x1401, 1, 16, C.c_void_p(12))
            self.Disable(0x0b71)
            self.Uniform1f(self.cave_alpha, 1.0)
            for idx, size in ((0, 10.0), (1, 6.0)):
                self.PointSize(size * float(pixel_ratio))
                self.DrawArrays(0x0000, idx, 1)
            self.Enable(0x0b71)

        self.BindBuffer(0x8892, self.buffer)
        return drawn

    def clear_tile(self):
        self.set_satellite(None)
        self.clear_mesh()
        self.clear_dem()
        if self.buffer.value:
            self.DeleteBuffers(1, C.byref(self.buffer))
            self.buffer.value = 0
        self.count = 0
        self.point_classes = None

    def upload_mesh(self, path, triangle_count, blocks):
        if not self.mesh_program:
            self.mesh_program = self.compile_program(MESH_VERTEX_SHADER, MESH_FRAGMENT_SHADER,
                                                     locations=((b'xyz', self.attributes[0][0]),
                                                                (b'classification', self.attributes[2][0])))
            self.mesh_camera = self.GetUniformLocation(self.mesh_program, b'camera')
            self.mesh_ground_limit = self.GetUniformLocation(self.mesh_program, b'groundLimit')
            self.satellite_uniforms = {
                key: self.GetUniformLocation(self.mesh_program, key.encode())
                for key in ('satelliteCount', 'satelliteImage0', 'satelliteU0', 'satelliteV0',
                            'satelliteImage1', 'satelliteU1', 'satelliteV1',
                            'satelliteImage2', 'satelliteU2', 'satelliteV2')
            }
            self.UseProgram(self.mesh_program)
            self.Uniform1i(self.GetUniformLocation(self.mesh_program, b'classPalette'), 1)
            for slot, unit in enumerate((0, 2, 3)):
                self.Uniform1i(self.satellite_uniforms[f'satelliteImage{slot}'], unit)
        faces = np.memmap(path, mode='r', dtype='<u4', shape=(triangle_count, 3))
        counts = self.class_counts
        if not counts.any():
            for start in range(0, self.count, 1_000_000):
                counts += np.bincount(self.point_classes[start:start + 1_000_000], minlength=256)
        # The stable sort makes the lower class code win ties in the tile histogram.
        rarity_rank = np.argsort(np.argsort(counts, kind='stable'))
        buffer = C.c_uint()
        target = 0x8893  # GL_ELEMENT_ARRAY_BUFFER
        self.GenBuffers(1, C.byref(buffer))
        try:
            self.BindBuffer(target, buffer)
            self.BufferData(target, faces.nbytes, None, 0x88e4)
            self.check_error('triangle index buffer allocation')
            for first in range(0, triangle_count, 250_000):
                colored = face_color_indices(faces[first:first + 250_000], self.point_classes, rarity_rank)
                self.BufferSubData(target, first * 12, colored.nbytes, colored.ctypes.data)
            self.Finish()
            self.check_error('triangle index upload')
        except Exception:
            self.DeleteBuffers(1, C.byref(buffer))
            raise
        self.clear_mesh()
        self.mesh_buffer = buffer
        self.mesh_blocks = blocks

    def upload_dem(self, vertices, triangle_count, blocks, colormap_rgb, min_depth, max_depth):
        if not self.dem_program:
            self.dem_program = self.compile_program(
                DEM_VERTEX_SHADER, DEM_FRAGMENT_SHADER,
                locations=((b'xyz', self.attributes[0][0]),
                           (b'color', self.attributes[1][0]),
                           (b'depth', self.attributes[2][0])),
            )
            self.dem_camera = self.GetUniformLocation(self.dem_program, b'camera')
            self.dem_ground_limit = self.GetUniformLocation(self.dem_program, b'groundLimit')
            self.dem_depth_uniform = self.GetUniformLocation(self.dem_program, b'depthLogParams')
            self.dem_satellite_uniforms = {
                key: self.GetUniformLocation(self.dem_program, key.encode())
                for key in ('satelliteCount', 'satelliteImage0', 'satelliteU0', 'satelliteV0',
                            'satelliteImage1', 'satelliteU1', 'satelliteV1',
                            'satelliteImage2', 'satelliteU2', 'satelliteV2')
            }
            self.UseProgram(self.dem_program)
            self.Uniform1i(self.GetUniformLocation(self.dem_program, b'depthPalette'), 4)
            for slot, unit in enumerate((0, 2, 3)):
                self.Uniform1i(self.dem_satellite_uniforms[f'satelliteImage{slot}'], unit)
        rgba = np.empty((256, 4), dtype=np.uint8)
        rgba[:, :3] = np.asarray(colormap_rgb, dtype=np.uint8).reshape(256, 3)
        rgba[:, 3] = 255
        if not self.dem_palette.value:
            self.GenTextures(1, C.byref(self.dem_palette))
        self.ActiveTexture(0x84c4)  # GL_TEXTURE4
        self.BindTexture(0x0de1, self.dem_palette)
        for parameter, value in ((0x2801, 0x2601), (0x2800, 0x2601), (0x2802, 0x812f), (0x2803, 0x812f)):
            self.TexParameteri(0x0de1, parameter, value)
        self.TexImage2D(0x0de1, 0, 0x1908, 256, 1, 0, 0x1908, 0x1401, rgba.ctypes.data)
        self.ActiveTexture(0x84c0)
        self.check_error('DEM depth palette upload')
        log_min = math.log(float(min_depth))
        log_span = math.log(float(max_depth)) - log_min
        self.dem_depth_params = (float(min_depth), log_min, 1.0 / log_span)

        vertices = np.ascontiguousarray(vertices)
        buffer = C.c_uint()
        self.GenBuffers(1, C.byref(buffer))
        try:
            self.BindBuffer(0x8892, buffer)
            self.BufferData(0x8892, vertices.nbytes, None, 0x88e4)
            self.check_error('DEM vertex buffer allocation')
            chunk_bytes = 32 * 1024**2
            for offset in range(0, vertices.nbytes, chunk_bytes):
                self.BufferSubData(0x8892, offset, min(chunk_bytes, vertices.nbytes - offset),
                                   vertices.ctypes.data + offset)
            self.Finish()
            self.check_error('DEM vertex upload')
        except Exception:
            self.DeleteBuffers(1, C.byref(buffer))
            self.BindBuffer(0x8892, self.buffer)
            raise
        self.clear_dem()
        self.dem_buffer = buffer
        self.dem_blocks = blocks
        self.dem_count = triangle_count

    def set_satellite(self, image):
        if image is None:
            layers = ()
        elif isinstance(image, tuple):
            layers = tuple(layer for layer in image if layer is not None)[:3]
        else:
            layers = (image,)
        for slot, unit in enumerate((0, 2, 3)):
            layer = layers[slot] if slot < len(layers) else None
            if layer is self.satellite_layers[slot]:
                continue
            tex = self.satellite_textures[slot]
            if tex.value:
                self.DeleteTextures(1, C.byref(tex))
                tex.value = 0
            self.satellite_layers[slot] = None
            if layer is None:
                continue
            self.GenTextures(1, C.byref(tex))
            self.ActiveTexture(0x84c0 + unit)
            self.BindTexture(0x0de1, tex)
            for parameter, value in ((0x2801, 0x2601), (0x2800, 0x2601), (0x2802, 0x812f), (0x2803, 0x812f)):
                self.TexParameteri(0x0de1, parameter, value)
            height, width = layer.pixels.shape[:2]
            self.TexImage2D(0x0de1, 0, 0x1908, width, height, 0, 0x1908, 0x1401, layer.pixels.ctypes.data)
            try:
                self.check_error('satellite texture upload')
            except RuntimeError:
                self.DeleteTextures(1, C.byref(tex))
                tex.value = 0
                raise
            self.satellite_layers[slot] = layer
        self.ActiveTexture(0x84c0)

    def close(self):
        self.clear_tile()
        self.clear_cave()
        if self.cave_program:
            self.DeleteProgram(self.cave_program)
        if self.mesh_program:
            self.DeleteProgram(self.mesh_program)
        if self.dem_program:
            self.DeleteProgram(self.dem_program)
        if self.dem_palette.value:
            self.DeleteTextures(1, C.byref(self.dem_palette))
        self.DeleteTextures(1, C.byref(self.palette))
        self.DeleteProgram(self.program)

    def set_palette(self, palette):
        self.palette_rgba = palette
        self.set_hidden_classes(self.hidden_classes)

    def set_hidden_classes(self, hidden):
        self.UseProgram(self.program)
        entries = bytearray(self.palette_rgba)
        for code in hidden:
            entries[4 * code + 3] = 0
        self.ActiveTexture(0x84c1)
        self.BindTexture(0x0de1, self.palette)
        self.TexSubImage2D(0x0de1, 0, 0, 0, 256, 1, 0x1908, 0x1401, bytes(entries))
        self.ActiveTexture(0x84c0)
        self.filter_classes = bool(hidden)
        self.hidden_classes = frozenset(hidden)
        self.Uniform1i(self.uniforms['filterClasses'], self.filter_classes)
        self.check_error('classification visibility update')

    def clear_frame(self, width, height):
        self.Viewport(0, 0, width, height)
        self.Clear(0x4000 | 0x0100)

    def draw(self, width, height, camera, mode=0, point_size=DEFAULT_POINT_SIZE, selected=None, pixel_ratio=1,
             *, faces=False, dem=False, clear=True, limit=None):
        if clear:
            self.clear_frame(width, height)
        if self.count and camera is not None:
            ground = (0., 0., 0.) if limit is None else (*limit[0], limit[1]**2)
            self.Enable(0x0b71)
            if dem and self.dem_buffer.value:
                self.BindBuffer(0x8892, self.dem_buffer)
                self.EnableVertexAttribArray(self.attributes[0][0])
                self.VertexAttribPointer(self.attributes[0][0], 3, 0x1406, 0, 20, C.c_void_p(0))
                self.EnableVertexAttribArray(self.attributes[1][0])
                self.VertexAttribPointer(self.attributes[1][0], 4, 0x1401, 1, 20, C.c_void_p(12))
                self.EnableVertexAttribArray(self.attributes[2][0])
                self.VertexAttribPointer(self.attributes[2][0], 1, 0x1406, 0, 20, C.c_void_p(16))
                self.ActiveTexture(0x84c4)
                self.BindTexture(0x0de1, self.dem_palette)
                self.ActiveTexture(0x84c0)
                self.UseProgram(self.dem_program)
                self.UniformMatrix4fv(self.dem_camera, 1, 0, camera.ctypes.data)
                self.Uniform3f(self.dem_ground_limit, *ground)
                self.Uniform3f(self.dem_depth_uniform, *self.dem_depth_params)
                sat_count = sum(1 for layer in self.satellite_layers if layer is not None)
                self.Uniform1i(self.dem_satellite_uniforms['satelliteCount'], sat_count)
                for slot, unit in enumerate((0, 2, 3)):
                    layer = self.satellite_layers[slot]
                    if layer is None:
                        break
                    self.ActiveTexture(0x84c0 + unit)
                    self.BindTexture(0x0de1, self.satellite_textures[slot])
                    self.Uniform3f(self.dem_satellite_uniforms[f'satelliteU{slot}'], *layer.uv[0])
                    self.Uniform3f(self.dem_satellite_uniforms[f'satelliteV{slot}'], *layer.uv[1])
                self.ActiveTexture(0x84c0)
                ranges = self.dem_blocks.visible_ranges(camera, limit)
                for first, count in ranges:
                    self.DrawArrays(0x0004, 3 * first, 3 * count)
                if selected is None:
                    return sum(count for _, count in ranges)
                faces = True  # Skip drawing points; draw only the selected point marker below.
            self.BindBuffer(0x8892, self.buffer)
            for location, size, kind, offset in self.attributes:
                self.EnableVertexAttribArray(location)
                self.VertexAttribPointer(location, size, kind, 0, VERTEX.itemsize, C.c_void_p(offset))
            self.ActiveTexture(0x84c1)
            self.BindTexture(0x0de1, self.palette)
            self.ActiveTexture(0x84c0)
            if faces and not dem:
                self.UseProgram(self.mesh_program)
                self.UniformMatrix4fv(self.mesh_camera, 1, 0, camera.ctypes.data)
                self.Uniform3f(self.mesh_ground_limit, *ground)
                count = sum(1 for layer in self.satellite_layers if layer is not None)
                self.Uniform1i(self.satellite_uniforms['satelliteCount'], count)
                for slot, unit in enumerate((0, 2, 3)):
                    layer = self.satellite_layers[slot]
                    if layer is None:
                        break
                    self.ActiveTexture(0x84c0 + unit)
                    self.BindTexture(0x0de1, self.satellite_textures[slot])
                    self.Uniform3f(self.satellite_uniforms[f'satelliteU{slot}'], *layer.uv[0])
                    self.Uniform3f(self.satellite_uniforms[f'satelliteV{slot}'], *layer.uv[1])
                self.ActiveTexture(0x84c0)
                self.BindBuffer(0x8893, self.mesh_buffer)
                ranges = self.mesh_blocks.visible_ranges(camera, limit)
                self.ShadeModel(0x1d00)  # GL_FLAT takes gl_Color from the last triangle vertex.
                for first, count in ranges:
                    self.DrawElements(0x0004, 3 * count, 0x1405, C.c_void_p(first * 12))
                self.ShadeModel(0x1d01)  # Restore GL_SMOOTH for other draws.
                if selected is None:
                    return sum(count for _, count in ranges)
            self.UseProgram(self.program)
            self.UniformMatrix4fv(self.uniforms['camera'], 1, 0, camera.ctypes.data)
            self.Uniform3f(self.uniforms['groundLimit'], *ground)
            self.Uniform1i(self.uniforms['filterClasses'], self.filter_classes and not faces)
            if not faces:
                self.Uniform1i(self.uniforms['mode'], mode)
                self.Uniform1i(self.uniforms['roundPoints'], point_size > 1)
                self.PointSize(point_size)
                ranges = self.blocks.visible_ranges(camera, limit)
                for first, count in ranges:
                    self.DrawArrays(0, first, count)
            if selected is not None:
                self.Disable(0x0b71)  # Keep the selected return visible in dense terrain.
                for marker_mode, size in [(3, 9), (4, 5)]:
                    self.Uniform1i(self.uniforms['mode'], marker_mode)
                    self.PointSize(size * pixel_ratio)
                    self.DrawArrays(0, selected, 1)
                self.Enable(0x0b71)
            return sum(count for _, count in ranges)
        return 0


class Camera:
    def __init__(self, info, aspect):
        bounds = info['bounds']
        self.set_reference(np.zeros(3), np.subtract(bounds[3:], bounds[:3]))
        self.scene_far = 0.
        self.fit_count = 0
        self.fit(aspect)

    def set_reference(self, center, extents):
        self.center, self.extents = center, extents
        self.radius = max(float(np.linalg.norm(extents)) / 2, .001)
        self.near = max(self.radius * .00005, .00001)

    def fit(self, aspect, top=False):
        self.fit_count += 1
        self.center_point = None
        self.yaw, self.pitch = (-math.pi/2, math.pi/2) if top else (-math.pi/4, .85)
        right, up, backward = self.axes()
        # tan(90° / 2) is 1, so a point's horizontal allowance equals its depth.
        half = self.extents / 2
        distance = max(np.abs(backward + axis) @ half
                       for axis in (right, -right, up * aspect, -up * aspect))
        self.position = self.center + backward * (distance * 1.15 + self.near)

    def vantage(self):
        return self.position

    def jump_to(self, point, distance):
        self.position = point + self.axes()[2] * distance
        self.center_point = None

    def axes(self):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        if abs(self.pitch) == math.pi / 2:
            cp = 0.
        return np.array([[-sy, cy, 0], [-sp*cy, -sp*sy, cp], [cp*cy, cp*sy, sp]])

    def rotate(self, yaw, pitch, *, pivot=None):
        if not (yaw or pitch):
            return
        previous_angles = self.yaw, self.pitch
        if pivot is not None:
            # Keep the pivot at the same screen position and distance.
            local_offset = self.axes() @ (self.position - pivot)
        self.yaw = math.remainder(self.yaw + yaw, math.tau)
        self.pitch = max(-math.pi/2, min(math.pi/2, self.pitch + pitch))
        if pivot is not None and (self.yaw, self.pitch) != previous_angles:
            self.position = pivot + local_offset @ self.axes()

    def navigate(self, forward, strafe, yaw, pitch, elapsed, *, horizontal=0, vertical=0, pivot=None):
        if not (forward or strafe or yaw or pitch or horizontal or vertical):
            return False
        self.rotate(yaw * elapsed * 1.2, pitch * elapsed * 1.0, pivot=pivot)
        if forward or strafe or horizontal or vertical:
            right, _, backward = self.axes()
            # Yaw retains the screen's horizontal forward direction at nadir.
            ground_forward = np.array([-math.cos(self.yaw), -math.sin(self.yaw), 0])
            direction = -forward * backward + strafe * right + horizontal * ground_forward
            direction[2] += vertical
            distance = self.movement_distance(backward)
            self.position += direction * (.85 * distance * elapsed / max(1, float(np.linalg.norm(direction))))
        return True

    def movement_distance(self, backward):
        if self.center_point is not None:
            offset = self.center_point - self.position
            if offset @ backward < 0:
                return float(np.linalg.norm(offset))
        outside = np.maximum(np.abs(self.position - self.center) - self.extents / 2, 0)
        return max(self.radius * .025 / .85, float(np.linalg.norm(outside)))

    def pan(self, dx, dy, width):
        right, up, backward = self.axes()
        distance = self.movement_distance(backward)
        self.position += (-dx * right + dy * up) * (2 * distance / width)

    def matrix(self, aspect):
        right, up, backward = self.axes()
        forward = -backward
        far = max(float(np.linalg.norm(self.position - self.center)) + self.radius + self.near,
                  self.scene_far, 2 * self.near)
        # clip.w is forward distance. Map near and far depths to -w and +w.
        depth_scale = (far + self.near) / (far - self.near)
        basis = np.array([right, up * aspect, forward * depth_scale, forward])
        offset = -basis @ self.position
        offset[2] -= 2 * far * self.near / (far - self.near)
        # CPU helpers use row vectors. Store the transposed matrix contiguously
        # so OpenGL reads those same coefficients in column-major order.
        return np.column_stack((basis, offset)).T.astype(np.float32, order='C')


def dimensions(sdl, window):
    width, height = C.c_int(), C.c_int()
    sdl.SDL_GL_GetDrawableSize(window, C.byref(width), C.byref(height))
    return max(width.value, 1), max(height.value, 1)


def report_preparation(path, cache_dir, progress=lambda count, total: None):
    path = point_cloud_path(path)
    start = perf_counter()
    packed, info, cached = prepare(path, cache_dir, progress)
    print(f'{"Cache lookup" if cached else "LAZ decode and cache write"}: '
          f'{perf_counter()-start:.3f} s | {info["count"]:,} points | '
          f'{info["count"] * VERTEX.itemsize / 1e6:.1f} MB', flush=True)
    start = perf_counter()
    vertices, blocks, indexed = prepare_spatial(packed, info, progress)
    print(f'{"Spatial cache lookup" if indexed else "Spatial cache build"}: '
          f'{perf_counter()-start:.3f} s', flush=True)
    return vertices, info, blocks


def coordinate_rows(camera, georef, point, center, eye):
    azimuth = 'Vertical view'
    if abs(math.cos(camera.pitch)) > 1e-10:
        forward = np.array([-math.cos(camera.yaw), -math.sin(camera.yaw), 0.])
        step = max(float(max(camera.extents[:2])) * .01, 1e-7)
        azimuth = georef.azimuth(eye, forward, step)
    inclination = round(-math.degrees(camera.pitch), 1)
    inclination_text = f'{inclination:+.1f}°' if inclination else '0.0°'
    point_label = 'Center point' if center else 'Cursor point'
    point_value = 'No point in view'
    if point is not None:
        point_value = georef.location(point)
    return ((point_label, point_value),
            ('Point elev.', georef.elevation(point) if point is not None else '—'),
            ('Vantage', georef.location(eye)),
            ('View azimuth', azimuth),
            ('View inclination', inclination_text),
            ('Vantage elev.', georef.elevation(eye)))


def benchmark_tile(renderer, width, height, packed, info, blocks, frames, point_size=DEFAULT_POINT_SIZE):
    start = perf_counter()
    renderer.upload(packed, info, blocks, count_classes=False)
    print(f'Memory-mapped read + GPU upload: {perf_counter()-start:.3f} s', flush=True)
    camera = Camera(info, width/height)
    start = perf_counter()
    first_count = renderer.draw(width, height, camera.matrix(width/height), point_size=point_size)
    renderer.Finish()
    renderer.check_error('first frame')
    print(f'First draw: {(perf_counter()-start)*1000:.1f} ms', flush=True)
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    renderer.ReadPixels(0, 0, width, height, 0x1908, 0x1401, pixels.ctypes.data)
    renderer.check_error('frame readback')
    colored = np.count_nonzero(pixels[:, :, 0] > 40)
    if not colored:
        raise RuntimeError('Full-resolution draw produced no visible terrain')
    print(f'{first_count:,} / {renderer.count:,} vertices submitted in the fitted view | '
          f'{colored:,} terrain pixels')
    for label, approach in [('Fitted', 1), ('Close-up', 8)]:
        camera.fit(width/height)
        distance = np.linalg.norm(camera.position) / approach
        # Keep the benchmark orbit above the tile even for a tall scan.
        distance = max(distance, (camera.extents[2] / 2 + camera.near) / math.sin(camera.pitch))
        times, counts = [], []
        for _ in range(frames):
            start = perf_counter()
            camera.yaw += .012
            camera.position = camera.axes()[2] * distance
            counts.append(renderer.draw(width, height, camera.matrix(width/height), point_size=point_size))
            renderer.Finish()
            times.append(perf_counter()-start)
        renderer.check_error('orbit benchmark')
        print(f'{label} | {len(times)} orbit frames at {width} × {height} | '
              f'{np.median(counts):,.0f} median vertices submitted | '
              f'{len(times)/sum(times):.1f} FPS, median {np.median(times)*1000:.1f} ms, '
              f'p95 {np.percentile(times,95)*1000:.1f} ms (no swap)', flush=True)
    print(f'Peak process RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f} MiB')
    return


def run_offscreen_benchmark(args):
    sdl, window, context = init_sdl(True)
    try:
        renderer = Renderer(sdl.SDL_GL_GetProcAddress)
        print('OpenGL renderer:', renderer.GetString(0x1f01).decode(), flush=True)
        packed, info, blocks = report_preparation(args.tile, args.cache_dir)
        benchmark_tile(renderer, *dimensions(sdl, window), packed, info, blocks, args.benchmark)
        renderer.close()
    finally:
        sdl.SDL_GL_DeleteContext(context)
        sdl.SDL_DestroyWindow(window)
        sdl.SDL_Quit()


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='yale viewer',
        description=__doc__,
    )
    parser.add_argument('tile', nargs='?', type=Path, help='Open one LAS/LAZ file instead of the local catalog')
    parser.add_argument('--cache-dir', type=Path, help='Override the startup folder’s generated cache location')
    parser.add_argument('--tile-dir', dest='tile_dirs', type=Path, action='append',
                        help='Source folder for startup discovery. May be repeated.')
    parser.add_argument('--prepare-only', action='store_true', help='Decode or verify cache without opening a window')
    parser.add_argument('--benchmark', type=int, metavar='FRAMES', help='Measure this many orbit draws and exit')
    parser.add_argument('--offscreen', action='store_true', help='Use an offscreen SDL context for a benchmark')
    parser.add_argument('--debug', action='store_true', help='Enable verbose debug logging to stdout')
    args = parser.parse_args(argv)
    if args.debug:
        from yale.debug import debug_log, set_debug
        set_debug(True)
        debug_log('viewer', 'Debug logging enabled')
    if (args.benchmark is not None and args.benchmark < 1) or (args.offscreen and not args.benchmark):
        parser.error('Benchmark frame count must be positive, and --offscreen requires --benchmark')
    if args.tile is None and (args.prepare_only or args.benchmark is not None):
        parser.error('Provide a LAS/LAZ file for --prepare-only or --benchmark.')
    try:
        if (args.prepare_only or args.offscreen) and args.cache_dir is None:
            global_content = read_settings(SETTINGS_PATH) if SETTINGS_PATH.is_file() else {}
            folder = (args.tile_dirs[0].expanduser().resolve() if args.tile_dirs else
                      default_folder(global_content, SETTINGS_PATH))
            args.cache_dir = folder_cache(folder)
        if args.prepare_only:
            report_preparation(args.tile, args.cache_dir)
            rss_divisor = 1024 * 1024 if sys.platform == 'darwin' else 1024
            print(f'Peak process RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/rss_divisor:.1f} MiB')
        elif args.offscreen:
            os.environ.setdefault('SDL_VIDEODRIVER', 'offscreen')
            run_offscreen_benchmark(args)
        else:
            from yale.qt_viewer import run_qt
            return run_qt(args)
    except (ValueError, OSError, RuntimeError) as error:
        print(f'YALE: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
