"""Qt window, controls, and event loop for the GPU point-cloud viewport."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from threading import Event
from time import perf_counter, time

import numpy as np

if find_spec('PySide6'):
    from PySide6.QtCore import (
        QEvent, QLibraryInfo, QObject, QPointF, QProcess, QProcessEnvironment, QRectF, QSignalBlocker, QSize, Qt,
        QTimer, Signal,
    )
    from PySide6.QtGui import (
        QAction, QColor, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPalette,
        QPen, QPixmap, QPolygonF, QSurfaceFormat,
    )
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
        QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QSpinBox, QSplitter, QSplitterHandle,
        QTableWidget, QTableWidgetItem,
        QToolButton, QVBoxLayout, QWidget,
    )
elif find_spec('PyQt6'):
    from PyQt6.QtCore import (
        QEvent, QLibraryInfo, QObject, QPointF, QProcess, QProcessEnvironment, QRectF, QSignalBlocker, QSize, Qt,
        QTimer, pyqtSignal as Signal,
    )
    from PyQt6.QtGui import (
        QAction, QColor, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPalette,
        QPen, QPixmap, QPolygonF, QSurfaceFormat,
    )
    from PyQt6.QtOpenGLWidgets import QOpenGLWidget
    from PyQt6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
        QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QSpinBox, QSplitter, QSplitterHandle,
        QTableWidget, QTableWidgetItem,
        QToolButton, QVBoxLayout, QWidget,
    )
else:
    raise RuntimeError('Install PySide6 or PyQt6 to run the Qt viewer.')

from yale.aws_credentials import ENV_KEYS, CredentialError, browser_command, selected_profile
from yale.coordinates import PointPicker, TileCoordinates, parse_wgs84
from yale.debug import DEBUG_PREFIX, debug_log, is_debug
from yale.downloads import (
    PAID_PROVIDER, PROVIDERS, contains_wgs84, covering_tiles, download_method, paid_estimate, paid_ledger,
    requester_pays_key, save_download_method, search_bounds,
)
from yale.full_resolution import packed_path
from yale.las_header import LAS_PATTERNS, point_cloud_path, source_version
from yale.lidar_classes import class_label, format_share, palette_with_overrides
from yale.local_tiles import crs_signature, remember_directories, startup_scene
from yale.minimap import overview_frame, view_footprint
from yale.native_viewer import DEFAULT_POINT_SIZE, Camera, Renderer, SETTINGS_PATH, VIEWER_DIR, benchmark_tile, coordinate_rows
from yale.point_scan import load_center_scan
from yale.settings_dialog import SettingsDialog
from yale.satellite import (
    GOOGLE_TILE_KEY, HORIZONTAL_UNIT_METERS, MAX_ZOOM, SATELLITE_PROVIDERS, TILE_SIZE,
    GoogleSatellite, GoogleXYZ, SatelliteCache, plan_atlas, satellite_options,
    save_satellite_options, zoom_for_distance,
)
from yale.spatial_tiles import Blocks, source_row_dtype, source_rows_path, spatial_path
from yale.cave_formats import (
    CAVE_FILE_DIALOG_FILTER, build_cave_passage_vertices, copy_cave_survey_to_folder,
    discover_all_project_surveys, is_any_cave_survey_path, load_cave_survey,
    remove_cave_survey_from_folder,
)
from yale.compass import (
    CAVE_LINE_VERTEX, FEET_TO_METERS, _auto_utm_crs, _normalize_crs_string,
    build_centerline_vertices, find_referencing_mak, pick_station,
    project_survey_to_scene, transform_xy,
)
from yale.sinkhole_colormaps import colormap_rgb
from yale.sinkholes import build_dem_mesh, cached_dem, dem_path, load_dem_data
from yale.tile_scene import ScenePicker, TileBounds, tile_contains_xy, tile_extents, tile_matrix
from yale.triangulation import available_cores, cached_mesh, mesh_path
from yale.viewer_config import (
    KeyBindingsSettings, center_pick_backend, default_folder, dem_folder, download_settings,
    ensure_folder_settings, folder_cache, hillshade_folder, load_folder_settings, mesh_settings,
    qgis_settings, read_settings, satellite_cache_tile_distances, sidebar_sections,
    sinkhole_settings, sinkholes_folder,
)


def map_source_rows(payload):
    total = payload['info']['count']
    payload['source_rows'] = np.memmap(
        source_rows_path(payload['vertices']), mode='r', dtype=source_row_dtype(total), shape=(total,))


class ViewerSettings:
    MAX_POINT_SIZE = 64
    LOOK = ('look_left', 'look_right', 'look_up', 'look_down')
    MOVEMENT = (
        'forward', 'backward', 'horizontal_forward', 'horizontal_backward',
        'strafe_left', 'strafe_right', 'rise', 'descend',
    ) + LOOK
    ACTIONS = MOVEMENT + ('fit_view', 'top_view', 'cycle_colors', 'ground_only',
                          'cycle_point_size', 'open_file', 'close')
    DEFAULT_SHORTCUTS = {
        'open_folder': 'Ctrl+Shift+O', 'copy_coordinate': 'Ctrl+C',
        'jump_to_point': 'Ctrl+K', 'toggle_orbit': 'Ctrl+R', 'toggle_faces': 'Ctrl+F',
        'build_dem': 'Ctrl+D', 'toggle_dem': 'Ctrl+E', 'build_hillshade': 'Ctrl+H',
        'toggle_satellite': 'Ctrl+G',
    }
    MODIFIER_KEYS = {
        Qt.Key.Key_Shift: Qt.KeyboardModifier.ShiftModifier,
        Qt.Key.Key_Control: Qt.KeyboardModifier.ControlModifier,
        Qt.Key.Key_Alt: Qt.KeyboardModifier.AltModifier,
        Qt.Key.Key_Meta: Qt.KeyboardModifier.MetaModifier,
    }

    def __init__(self, path, content=None, *, source=None):
        if content is None:
            content = read_settings(path) if Path(path).is_file() else {}
        label = path.name if source is None else str(source)
        self.shortcuts, self.by_chord = self.validate_shortcuts(content, label)

        try:
            self.palette = palette_with_overrides(content.get('class_colors', {}))
        except ValueError as error:
            raise ValueError(f'{label}: {error}') from error
        self.selection_radius = self.read_radius(content, label, 'selection_radius_px')
        self.navigation_center_radius = self.read_radius(content, label, 'navigation_center_radius_px')
        self.center_pick_backend = center_pick_backend(content, label)
        self.default_folder = default_folder(content, path)
        folder_base = Path(source) if source is not None and Path(source).is_absolute() else path
        self.dem_folder = dem_folder(content, folder_base)
        self.hillshade_folder = hillshade_folder(content, folder_base)
        self.sinkholes_folder = sinkholes_folder(content, folder_base)
        self.qgis_settings = qgis_settings(content, folder_base)
        self.point_size = content.get('point_size_px', DEFAULT_POINT_SIZE)
        if type(self.point_size) is not int or not 1 <= self.point_size <= self.MAX_POINT_SIZE:
            raise ValueError(f'{label}: point_size_px must be an integer from 1 to {self.MAX_POINT_SIZE}.')
        self.sidebar_sections = sidebar_sections(content, label)
        self.download_settings = download_settings(content, label)
        self.mesh_settings = mesh_settings(content, label)
        self.sinkhole_settings = sinkhole_settings(content, label)
        self.satellite_cache_tile_distances = satellite_cache_tile_distances(content, label)

    @classmethod
    def validate_shortcuts(cls, content, label):
        raw_keys = content.get('keys')
        if raw_keys is None:
            raw_keys = {}
        if not isinstance(raw_keys, dict):
            raise ValueError(f'{label} requires a keys mapping.')
        defaults = {**KeyBindingsSettings().model_dump(), **cls.DEFAULT_SHORTCUTS}
        unknown = raw_keys.keys() - set(cls.ACTIONS) - set(defaults)
        if unknown:
            raise ValueError(f'{label}: unknown {", ".join(sorted(map(str, unknown)))}.')
        shortcuts, by_chord = {}, {}
        for action, text in {**defaults, **raw_keys}.items():
            if not isinstance(text, str):
                raise ValueError(f'{label}: quote the key for {action}.')
            shortcut = QKeySequence.fromString(text, QKeySequence.SequenceFormat.PortableText)
            if (shortcut.count() != 1 or shortcut[0].key() in cls.MODIFIER_KEYS
                    or not shortcut.toString() or shortcut[0].key() == Qt.Key.Key_unknown):
                raise ValueError(f'{label}: {action} needs one valid key or shortcut.')
            chord = shortcut[0].toCombined()
            if chord in by_chord:
                raise ValueError(f'{label}: {action} and {by_chord[chord]} both use {text}.')
            shortcuts[action] = shortcut
            by_chord[chord] = action
        return shortcuts, by_chord

    @staticmethod
    def read_radius(content, source, key):
        label = source.name if isinstance(source, Path) else str(source)
        radius = content.get(key, 10)
        if type(radius) not in (int, float) or not 0 < radius <= sys.float_info.max:
            raise ValueError(f'{label}: {key} must be a finite positive number.')
        return float(radius)

    def label(self, *actions):
        return ' / '.join(self.shortcuts[action].toString(QKeySequence.SequenceFormat.NativeText)
                          for action in actions)


class TileLoader(QProcess):
    """Run a tile worker without blocking Qt and read its JSON messages."""
    progress = Signal(str)
    progress_counts = Signal(object, object)
    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, cache_dir, parent):
        super().__init__(parent)
        self.cache_dir = cache_dir
        self.setWorkingDirectory(str(VIEWER_DIR))
        self.result = None
        self.failure = None
        self.failure_type = None
        self.stderr_chunks = []
        self.closing = False
        self.readyReadStandardOutput.connect(self.read_messages)
        self.readyReadStandardError.connect(self.forward_stderr)
        self.finished.connect(self.finished_loading)
        self.errorOccurred.connect(self.process_error)

    def load(self, path=None, point_index=None, source_version=None, *, catalog=None, local_search=None):
        python = os.environ.get('POINT_CLOUD_PDAL_PYTHON') or sys.executable
        arguments = ['-m', 'yale.tile_worker']
        if path is not None:
            arguments.append(str(path))
        arguments.append(str(self.cache_dir.resolve()))
        if point_index is not None:
            arguments += ['--point-index', str(point_index), '--source-version', source_version]
        if catalog:
            arguments += ['--catalog', *map(str, catalog)]
        if local_search is not None:
            arguments += ['--local-search', json.dumps(local_search)]
        self.run_worker(python, arguments)

    def run_worker(self, python, arguments):
        self.result = self.failure = self.failure_type = None
        self.stderr_chunks.clear()
        debug_log('worker', f'Starting subprocess: {python} {" ".join(str(a) for a in arguments)}')
        self.start(python, arguments)

    def forward_stderr(self):
        text = bytes(self.readAllStandardError()).decode(errors='replace')
        if text:
            self.stderr_chunks.append(text)
            if is_debug() and DEBUG_PREFIX in text:
                for line in text.splitlines(keepends=True):
                    if line.startswith(DEBUG_PREFIX):
                        print(line, end='', file=sys.stdout, flush=True)
                    else:
                        print(line, end='', file=sys.stderr, flush=True)
            else:
                print(text, end='', file=sys.stderr, flush=True)

    def read_messages(self):
        while self.canReadLine():
            line = bytes(self.readLine()).strip()
            if not line:
                continue
            try:
                message = json.loads(line)
                if 'error' in message:
                    self.failure = message['error']
                    self.failure_type = message.get('error_type')
                elif 'stage' in message:
                    count, total = message['count'], message['total']
                    amount = f'{count:,} / {total:,}' if total else f'{count:,}'
                    self.progress.emit(f'{message["stage"]} · {amount}')
                    self.progress_counts.emit(count, total)
                else:
                    self.result = message
            except (ValueError, KeyError, TypeError):
                self.failure = 'The tile worker returned invalid metadata.'

    def finished_loading(self, code, exit_status):
        self.read_messages()
        self.forward_stderr()
        if self.closing:
            return
        if code == 0 and not self.failure and self.result is not None:
            self.ready.emit(self.result)
        else:
            details = ''.join(self.stderr_chunks).strip()
            self.failed.emit(self.failure or details or 'The worker stopped before returning a result.')

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart and not self.closing:
            self.failed.emit(self.errorString())

    def stop(self):
        self.closing = True
        if self.state() != QProcess.ProcessState.NotRunning:
            self.terminate()
            if not self.waitForFinished(500):
                self.kill()
                self.waitForFinished(500)


class AwsCredentialsPanel(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.busy = False
        self.environment_override = any(os.environ.get(key) for key in ENV_KEYS)
        self.profile_override = bool(os.environ.get('AWS_PROFILE') or os.environ.get('AWS_DEFAULT_PROFILE'))
        self.check_worker = TileLoader(VIEWER_DIR, self)
        self.check_worker.ready.connect(self.checked)
        self.check_worker.failed.connect(self.failed)
        self.browser = QProcess(self)
        self.browser.setStandardOutputFile(QProcess.nullDevice())
        self.browser.setStandardErrorFile(QProcess.nullDevice())
        self.browser.finished.connect(self.browser_finished)
        self.browser.errorOccurred.connect(self.browser_error)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('AWS_PAGER', '')
        environment.insert('AWS_CLI_AUTO_PROMPT', 'off')
        self.browser.setProcessEnvironment(environment)

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.profile = QLineEdit()
        form.addRow('AWS CLI profile', self.profile)
        self.method = QComboBox()
        self.method.addItem('AWS console', False)
        self.method.addItem('IAM Identity Center', True)
        form.addRow('Browser sign-in', self.method)
        self.status = QLabel('Choose an AWS CLI profile or sign in with your browser.')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        self.sign_in_button = QPushButton('Sign in in browser')
        self.sign_in_button.clicked.connect(self.sign_in)
        buttons.addWidget(self.sign_in_button)
        self.check_button = QPushButton('Use credentials')
        self.check_button.clicked.connect(self.check)
        buttons.addWidget(self.check_button)
        buttons.addStretch()
        try:
            self.profile.setText(selected_profile())
        except CredentialError as error:
            self.status.setText(str(error))
        if self.environment_override:
            self.status.setText('AWS credential variables are set and take precedence.')
        elif self.profile_override:
            self.status.setText('The AWS profile is set by the environment.')
        self.update_buttons()

    def update_buttons(self):
        self.profile.setEnabled(not (self.busy or self.environment_override or self.profile_override))
        self.method.setEnabled(not (self.busy or self.environment_override))
        self.sign_in_button.setEnabled(not (self.busy or self.environment_override))
        self.check_button.setEnabled(not self.busy)

    def sign_in(self):
        try:
            command = browser_command(self.profile.text(), self.method.currentData())
        except (CredentialError, OSError, RuntimeError) as error:
            self.failed(str(error))
            return
        self.busy = True
        self.update_buttons()
        self.status.setText('Complete sign-in in your browser.')
        self.browser.start(command[0], command[1:])
        self.browser.closeWriteChannel()

    def browser_error(self, error):
        if self.busy and error == QProcess.ProcessError.FailedToStart:
            self.failed('Could not start the AWS CLI.')

    def browser_finished(self, code, _status):
        if not self.busy:
            return
        if code == 0:
            self.check()
        else:
            self.failed('AWS browser sign-in failed. Console sign-in requires AWS CLI v2.32 or later. '
                        'For IAM Identity Center, configure the profile with aws configure sso first. '
                        'Run the sign-in command in a terminal if the AWS CLI needs additional input.')

    def check(self):
        self.busy = True
        self.update_buttons()
        self.status.setText('Checking the AWS credential source…')
        self.check_worker.run_worker(sys.executable, [
            '-m', 'yale.aws_credentials', f'--profile={self.profile.text()}', '--save-profile',
        ])

    def checked(self, result):
        self.busy = False
        self.update_buttons()
        expires = result['expires']
        text = f'Credentials available from {result["source"]}.'
        if expires:
            text += f' Current session expires {expires}.'
        self.status.setText(text)

    def failed(self, message):
        self.busy = False
        self.update_buttons()
        self.status.setText(message)

    def stop(self):
        self.busy = False
        self.check_worker.stop()
        if self.browser.state() != QProcess.ProcessState.NotRunning:
            self.browser.terminate()
            if not self.browser.waitForFinished(500):
                self.browser.kill()
                self.browser.waitForFinished(500)

def paid_cost_text(tiles):
    sizes = [tile['size'] for tile in tiles]
    estimate = paid_estimate(tiles)
    return (f'Estimated AWS charges · ${estimate:,.6f} for up to {sum(sizes) / 1024**2:,.1f} MiB, '
            'including size checks. Actual charges depend on AWS billing.')


def log_download_errors(operation, errors):
    for error in errors:
        print(f'YALE download ({operation}): {error}', file=sys.stderr, flush=True)


def show_download_error_dialog(parent, window, title, message, *, is_credential_error=False):
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning if is_credential_error else QMessageBox.Icon.Critical)
    box.setWindowTitle('AWS sign-in required' if is_credential_error else title)
    box.setText(message)
    open_settings = None
    if is_credential_error:
        box.setInformativeText(
            'Open Download options to sign in to AWS, choose a different profile, '
            'or switch to the free USGS National Map provider.'
        )
        open_settings = box.addButton('Open AWS settings…', QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Close)
        box.setDefaultButton(open_settings)
    else:
        box.addButton(QMessageBox.StandardButton.Ok)
    box.exec()
    if open_settings is not None and box.clickedButton() is open_settings:
        window.choose_settings(initial_group='Point Cloud Downloads')


def download_tile_items(tile, checked):
    name = QTableWidgetItem(tile['name'])
    name.setToolTip(tile['title'] or tile['name'])
    name.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
    name.setCheckState(checked)
    size = QTableWidgetItem('Unknown' if tile['size'] is None else f'{tile["size"] / 1024**2:,.1f} MiB')
    size.setFlags(Qt.ItemFlag.ItemIsEnabled)
    return name, size


class DownloadDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle('Download point clouds')
        self.resize(730, 520)
        self.worker = TileLoader(VIEWER_DIR, self)
        self.worker.progress.connect(self.show_status)
        self.worker.progress_counts.connect(self.update_progress)
        self.worker.ready.connect(self.worker_finished)
        self.worker.failed.connect(self.failed)
        self.operation = None
        self.cancelling = False
        self.tiles = []
        self.paths = []

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.method_label = QLabel()
        options = QPushButton('Options…')
        options.clicked.connect(lambda: window.choose_settings(initial_group='Point Cloud Downloads'))
        method_row = QHBoxLayout()
        method_row.addWidget(self.method_label, 1)
        method_row.addWidget(options)
        form.addRow('Method', method_row)
        self.center = QLineEdit()
        self.center.setPlaceholderText('Latitude, longitude')
        self.center.returnPressed.connect(self.search)
        self.use_view = QPushButton('Use view center')
        self.use_view.clicked.connect(self.fill_center)
        location = QHBoxLayout()
        location.addWidget(self.center, 1)
        location.addWidget(self.use_view)
        form.addRow('WGS 84 center', location)
        self.distance = QDoubleSpinBox()
        self.distance.setRange(.01, 50.)
        self.distance.setValue(1.)
        self.distance.setSuffix(' km')
        self.distance.setToolTip('Distance from the center to each side of the search area')
        form.addRow('Search distance', self.distance)
        self.directory = QLineEdit(str(window.tile_directories[0]))
        self.browse = QPushButton('Browse…')
        self.browse.clicked.connect(self.choose_directory)
        folder = QHBoxLayout()
        folder.addWidget(self.directory, 1)
        folder.addWidget(self.browse)
        form.addRow('Save to', folder)
        self.object_key = QLineEdit()
        self.object_key.setPlaceholderText('Projects/…/tile.laz')
        self.object_limit = QDoubleSpinBox()
        self.object_limit.setRange(.01, 100000.)
        self.object_limit.setValue(256.)
        self.object_limit.setSuffix(' MiB max')
        self.add_key = QPushButton('Add to list')
        self.add_key.clicked.connect(self.add_s3_key)
        self.object_row = QWidget()
        object_layout = QHBoxLayout(self.object_row)
        object_layout.setContentsMargins(0, 0, 0, 0)
        object_layout.addWidget(self.object_key, 1)
        object_layout.addWidget(self.object_limit)
        object_layout.addWidget(self.add_key)
        self.form = form
        form.addRow('Exact S3 object key', self.object_row)

        self.search_button = QPushButton('Search')
        self.search_button.clicked.connect(self.search)
        layout.addWidget(self.search_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.results = QTableWidget(0, 2)
        self.results.setHorizontalHeaderLabels(['Tile', 'Size'])
        self.results.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.results.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.results.verticalHeader().hide()
        self.results.itemChanged.connect(self.update_buttons)
        layout.addWidget(self.results, 1)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)

        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.download_button = QPushButton('Download checked tiles')
        self.download_button.clicked.connect(self.download)
        actions.addWidget(self.download_button)
        self.open_button = QPushButton('Open downloaded tiles')
        self.open_button.clicked.connect(self.open_downloads)
        actions.addWidget(self.open_button)
        actions.addStretch()
        self.cancel_button = QPushButton('Cancel operation')
        self.cancel_button.clicked.connect(self.cancel)
        actions.addWidget(self.cancel_button)
        close = QPushButton('Close')
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        self.set_method(window.download_provider)

    def fill_center(self):
        view = self.window.viewport
        if self.window.georef is None:
            self.show_status('Enter a latitude and longitude to search.')
            return
        target = view.camera.center_point
        if target is None:
            target = view.camera.vantage()
        lonlat = self.window.georef.lonlat(target)
        if lonlat is None:
            self.show_status('The current view has no WGS 84 coordinates.')
            return
        lon, lat = lonlat
        self.center.setText(f'{lat:.7f}, {lon:.7f}')
        self.show_status('')

    def choose_directory(self):
        path = QFileDialog.getExistingDirectory(self, 'Save downloaded tiles to', self.directory.text())
        if path:
            self.directory.setText(path)

    def show_status(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def clear_results(self):
        self.tiles = []
        self.results.setRowCount(0)
        self.update_buttons()

    def set_method(self, method):
        if self.operation is None:
            self.provider = method
            self.method_label.setText(PROVIDERS[method].label)
            self.form.setRowVisible(self.object_row, method == PAID_PROVIDER)
            self.clear_results()

    def add_s3_key(self):
        try:
            key = requester_pays_key(self.object_key.text().strip())
        except ValueError as error:
            self.show_status(str(error))
            return
        size = round(self.object_limit.value() * 1024**2)
        tile = dict(name=key.rsplit('/', 1)[-1], locator=key, size=size, title=key, bounds=None)
        with QSignalBlocker(self.results):
            row = next((row for row, existing in enumerate(self.tiles) if existing['locator'] == key), None)
            if row is None:
                row = len(self.tiles)
                self.tiles.append(tile)
                self.results.setRowCount(len(self.tiles))
            else:
                self.tiles[row] = tile
            name, amount = download_tile_items(tile, Qt.CheckState.Checked)
            amount.setText(f'{size / 1024**2:,.2f} MiB max')
            self.results.setItem(row, 0, name)
            self.results.setItem(row, 1, amount)
        self.update_buttons()
        self.show_status('S3 will check the actual size before transferring this file.')

    def update_buttons(self):
        busy = self.operation is not None
        for control in (self.center, self.distance, self.use_view, self.search_button,
                        self.directory, self.browse, self.results, self.object_row):
            control.setEnabled(not busy)
        checked = any(self.results.item(row, 0).checkState() == Qt.CheckState.Checked
                      for row in range(len(self.tiles)))
        self.download_button.setEnabled(not busy and checked)
        self.open_button.setEnabled(not busy and bool(self.paths))
        self.cancel_button.setEnabled(busy and not self.cancelling)

    def run(self, operation, values, message):
        self.operation = operation
        self.cancelling = False
        self.progress.setRange(0, 0)
        self.progress.show()
        self.show_status(message)
        self.update_buttons()
        self.worker.run_worker(sys.executable, [
            '-m', 'yale.downloads', self.provider, operation, *values,
        ])

    def search(self):
        if self.operation is not None:
            return
        try:
            lon, lat = parse_wgs84(self.center.text())
        except ValueError as error:
            self.show_status(str(error))
            return
        self.clear_results()
        self.run('search', [json.dumps(search_bounds(lon, lat, self.distance.value()))],
                 'Searching for point clouds…')

    def download(self):
        if self.operation is not None:
            return
        directory = self.directory.text().strip()
        if not directory:
            self.show_status('Choose a folder for downloads.')
            return
        selected = [tile for row, tile in enumerate(self.tiles)
                    if self.results.item(row, 0).checkState() == Qt.CheckState.Checked]
        if selected:
            try:
                destination = Path(directory).expanduser().resolve()
            except (OSError, RuntimeError, ValueError) as error:
                self.show_status(f'Could not use the download folder. {error}')
                return
            if self.provider == PAID_PROVIDER:
                try:
                    estimate = paid_cost_text(selected)
                except (OSError, sqlite3.Error):
                    self.show_status('Could not read the AWS usage ledger.')
                    return
                answer = QMessageBox.question(self, 'Approve AWS download?', estimate,
                                              QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                              QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    return
            self.paths = []
            self.run('download', [str(destination), *(json.dumps(tile) for tile in selected)], 'Starting downloads…')

    def update_progress(self, received, total):
        if total:
            self.progress.setRange(0, 1000)
            self.progress.setValue(min(1000, received * 1000 // total))
        else:
            self.progress.setRange(0, 0)

    def cancel(self):
        if self.operation is not None and not self.cancelling:
            self.cancelling = True
            self.show_status('Cancelling…')
            self.update_buttons()
            self.worker.terminate()

    def reject(self):
        self.cancel()
        super().reject()

    def worker_finished(self, payload):
        errors = []
        if 'tiles' in payload:
            with QSignalBlocker(self.results):
                self.tiles = payload['tiles']
                self.results.setRowCount(len(self.tiles))
                for row, tile in enumerate(self.tiles):
                    name, size = download_tile_items(tile, Qt.CheckState.Unchecked)
                    self.results.setItem(row, 0, name)
                    self.results.setItem(row, 1, size)
            message = (f'{len(self.tiles):,} tiles found. Check the tiles you want.'
                       if self.tiles else 'No downloadable tiles found in this area.')
            if payload['truncated']:
                message += ' Reduce the search distance for a complete list.'
        else:
            self.paths = [Path(path) for path in payload['paths']]
            self.window.remember_tile_directories(self.paths)
            errors = payload['errors']
            message = 'Cancelled. ' if payload.get('cancelled') else ''
            message += f'{len(self.paths):,} tiles available locally.'
            if errors:
                log_download_errors(self.provider, errors)
                message += f' {len(errors):,} failed. See terminal for details.'
        self.end_operation(message)
        if errors:
            self.status.setToolTip('\n'.join(errors))

    def failed(self, error):
        if self.cancelling:
            self.end_operation('Operation cancelled.')
            return
        operation = self.operation
        is_credential_error = self.worker.failure_type == 'CredentialError'
        log_download_errors(f'{self.provider} {operation}', [error])
        if is_credential_error:
            self.end_operation(error)
            show_download_error_dialog(
                self, self.window, 'AWS sign-in required', error, is_credential_error=True
            )
            return
        message = 'Tile search failed.' if operation == 'search' else 'Download failed.'
        self.end_operation(f'{message} See terminal for details.')
        self.status.setToolTip(error)

    def end_operation(self, message):
        self.operation = None
        self.cancelling = False
        self.progress.hide()
        self.show_status(message)
        if self.provider != self.window.download_provider:
            self.set_method(self.window.download_provider)
        else:
            self.update_buttons()

    def open_downloads(self):
        if self.window.loading:
            self.show_status('Wait for the current tiles to finish opening.')
        elif self.paths:
            self.window.open_files(self.paths)
            self.hide()


def nearest_tile_xy(tiles, xy):
    """Return the closest XY point to `xy` on any loaded tile's bounds."""
    best = None
    best_distance = np.inf
    for tile in tiles.values():
        center = tile['shift'][:2]
        half = tile['extents'][:2] / 2
        clamped = np.clip(xy, center - half, center + half)
        delta = xy - clamped
        distance = float(delta @ delta)
        if distance < best_distance:
            best_distance = distance
            best = clamped
    return best


def haversine_km(lon1, lat1, lon2, lat2):
    """Return great-circle distance in kilometers between two WGS 84 points."""
    lon1, lat1, lon2, lat2 = map(math.radians, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def jump_distance_km(tiles, georef, lon, lat, xy):
    """Return distance in km from the nearest loaded tile edge to (lon, lat)."""
    nearest = nearest_tile_xy(tiles, xy)
    if nearest is None:
        return None
    origin = georef.lonlat(nearest)
    if origin is None:
        return None
    return haversine_km(origin[0], origin[1], lon, lat)


def format_distance_km(distance_km):
    return f'{distance_km:.2f} km' if distance_km < 1 else f'{distance_km:,.1f} km'


class NavigationDownloads:
    def __init__(self, window, cache_dir):
        self.window = window
        self.timer = QTimer(window, singleShot=True, interval=350)
        self.timer.timeout.connect(self.lookup)
        self.worker = TileLoader(cache_dir, window)
        self.worker.ready.connect(self.received)
        self.worker.failed.connect(self.failed)
        self.worker.progress.connect(self.show_progress)
        self.catalog = TileLoader(cache_dir, window)
        self.catalog.ready.connect(self.catalog_ready)
        self.catalog.failed.connect(self.failed)
        self.local = TileLoader(cache_dir, window)
        self.local.ready.connect(self.local_ready)
        self.local.failed.connect(self.local_failed)
        self.scene = self.request_scene = None
        self.previous = self.last_lookup = None
        self.ignored = set()
        self.phase = None
        self.jump_target = self.pending_jump = None

    def uncovered_position(self):
        view = self.window.viewport
        if self.window.loading or not view.tiles or not self.window.scene_crs[0]:
            return None
        return None if view.covered_by_tile else view.camera.vantage()

    def observe(self):
        view = self.window.viewport
        xy = view.camera.vantage()[:2].copy()
        if self.scene is not view.tiles:
            self.scene = view.tiles
            self.previous, self.last_lookup = xy, None
            self.ignored.clear()
            self.jump_target = self.pending_jump = None
            self.timer.stop()
            return
        moved = np.any(xy != self.previous)
        self.previous = xy
        if self.uncovered_position() is None:
            self.timer.stop()
            self.last_lookup = None
        elif moved and self.phase is None and not self.timer.isActive():
            if self.last_lookup is None or np.linalg.norm(xy - self.last_lookup) >= view.tile_edge / 4:
                self.timer.start()

    def lookup(self):
        eye = self.uncovered_position()
        if eye is None or self.phase is not None:
            return
        self.last_lookup = eye[:2].copy()
        self.local_position = self.last_lookup
        self.request_scene = self.window.viewport.tiles
        self.local_lookup(eye[:2] + self.window.georef.origin[:2], 'Checking for a local tile…')

    def lookup_jump(self, label, lon, lat, xy, distance_km):
        self.timer.stop()
        if self.phase in ('download', 'catalog', 'prompt'):
            self.window.show_toast('A tile download is already in progress.')
            return
        if self.phase is not None:
            self.pending_jump = (label, lon, lat, xy, distance_km)
            self.window.statusBar().showMessage('Looking for a tile at the target location…')
            return
        self.jump_target = {
            'label': label,
            'lon': lon,
            'lat': lat,
            'xy': xy,
            'distance_km': distance_km,
        }
        self.request_scene = self.window.viewport.tiles
        if xy is None:
            self.remote_lookup_coords(lon, lat, 'Looking for a tile at the target location…')
        else:
            self.local_lookup(xy + self.window.georef.origin[:2], 'Checking for a local tile…')

    def local_lookup(self, world_xy, status):
        directories = set(map(str, self.window.tile_directories))
        directories.update(str(Path(path).parent) for path in self.request_scene)
        self.phase = 'local'
        self.window.statusBar().showMessage(status)
        self.local.load(local_search={
            'directories': sorted(directories),
            'xy': world_xy.tolist(),
            'crs': self.window.scene_crs,
            'include_remembered': False,
        })

    def local_ready(self, payload):
        self.phase = None
        if not self.current_scene():
            self.jump_target = self.pending_jump = None
            return
        if self.pending_jump is not None:
            pending = self.pending_jump
            self.pending_jump = None
            self.lookup_jump(*pending)
            return
        if self.jump_target is not None:
            target = self.jump_target
            world_xy = target['xy'] + self.window.georef.origin[:2]
            matches = [
                entry for entry in payload['tiles']
                if entry['path'] not in self.request_scene
                and entry['info']['bounds'][0] <= world_xy[0] <= entry['info']['bounds'][3]
                and entry['info']['bounds'][1] <= world_xy[1] <= entry['info']['bounds'][4]
            ]
            if matches:
                self.jump_target = None
                self.window.append_local_tiles(matches, [])
                self.window.jump_to_xy(target['xy'])
            else:
                self.remote_lookup_coords(
                    target['lon'], target['lat'], 'Looking for a tile at the target location…')
            return
        eye = self.uncovered_position()
        if eye is None:
            self.window.update_tile_status()
            return
        world_xy = eye[:2] + self.window.georef.origin[:2]
        matches = []
        for entry in payload['tiles']:
            xmin, ymin, _, xmax, ymax, _ = entry['info']['bounds']
            if entry['path'] not in self.request_scene and xmin <= world_xy[0] <= xmax and ymin <= world_xy[1] <= ymax:
                matches.append(entry)
        if matches:
            self.window.append_local_tiles(matches, [])
        elif np.linalg.norm(eye[:2] - self.local_position) > max(1., self.window.viewport.tile_edge * .02):
            self.timer.start()
        else:
            self.remote_lookup(eye)

    def local_failed(self, message):
        log_download_errors('local tile index', [message])
        self.local_ready({'tiles': []})

    def remote_lookup(self, eye):
        lonlat = self.window.georef.lonlat(eye)
        if lonlat is None:
            self.window.update_tile_status()
            return
        self.remote_lookup_coords(*lonlat, 'Looking for a tile at the camera location…')

    def remote_lookup_coords(self, lon, lat, status):
        self.query = search_bounds(lon, lat, .02)
        self.provider = self.window.download_provider
        self.phase = 'search'
        self.window.statusBar().showMessage(status)
        self.run('search', json.dumps(self.query))

    def run(self, operation, *args):
        self.worker.run_worker(sys.executable, ['-m', 'yale.downloads', self.provider, operation, *args])

    def current_scene(self):
        tiles = self.window.viewport.tiles
        if self.window.loading or tiles is not self.request_scene:
            return False
        return bool(tiles) or self.jump_target is not None or self.pending_jump is not None

    def received(self, payload):
        if 'paths' in payload:
            log_download_errors(self.provider, payload['errors'])
            self.window.remember_tile_directories(map(Path, payload['paths']))
        if not self.current_scene():
            self.phase = None
            self.jump_target = self.pending_jump = None
            return
        if self.phase == 'search' and self.pending_jump is not None:
            self.phase = None
            pending = self.pending_jump
            self.pending_jump = None
            self.lookup_jump(*pending)
            return
        if self.phase == 'search':
            if self.provider == self.window.download_provider:
                self.offer(payload['tiles'])
            else:
                self.phase = None
                self.jump_target = None
        elif payload['paths']:
            self.phase = 'catalog'
            paths = list(map(Path, payload['paths']))
            self.completed = payload['completed']
            self.download_errors = payload['errors']
            self.window.statusBar().showMessage(f'Checking {len(paths):,} downloaded tiles…')
            self.catalog.load(paths[0], catalog=paths)
        else:
            self.phase = None
            self.jump_target = None
            if payload['errors']:
                self.window.statusBar().showMessage('Tile download failed. See terminal for details.', 7000)
            else:
                self.window.update_tile_status()

    def offer(self, results):
        if self.jump_target is not None:
            target = self.jump_target
            position = (target['lon'], target['lat'])
            opened = {tile['info']['name'] for tile in self.request_scene.values()}
            tiles = covering_tiles(results, position, self.query, opened, frozenset())
            if not tiles:
                self.phase = None
                self.jump_target = None
                self.window.show_toast('No downloadable tile covers this location.')
                return
            self.phase = 'prompt'
            noun = 'tile' if len(tiles) == 1 else 'tiles'
            if not self.request_scene:
                message = f"No point cloud is open. Download {noun} covering {target['label']}?"
            elif target['distance_km'] is None:
                message = f"{target['label']} is outside the currently downloaded tiles. Download {noun}?"
            else:
                distance_text = format_distance_km(target['distance_km'])
                message = (
                    f"{target['label']} is outside the currently downloaded tiles "
                    f"by {distance_text}. Download {noun}?"
                )
            selected = self.confirm(tiles, message=message)
            if not self.current_scene():
                self.phase = None
                self.jump_target = None
                return
            if not selected:
                self.phase = None
                self.jump_target = None
                self.window.update_tile_status()
                return
            directory = str(self.window.tile_directories[0])
            self.phase = 'download'
            self.window.statusBar().showMessage(f'Downloading {len(selected):,} tiles…')
            self.run('download', directory, *(json.dumps(tile) for tile in selected))
            return
        eye = self.uncovered_position()
        position = self.window.georef.lonlat(eye) if eye is not None else None
        if position is None:
            self.phase = None
            self.window.update_tile_status()
            return
        opened = {tile['info']['name'] for tile in self.request_scene.values()}
        tiles = covering_tiles(results, position, self.query, opened, self.ignored)
        if not tiles:
            self.phase = None
            if not any(contains_wgs84(box, *position) for box in self.query):
                self.timer.start()
            else:
                self.window.statusBar().showMessage('No new downloadable tile covers this location.', 5000)
            return
        self.phase = 'prompt'
        selected = self.confirm(tiles)
        if not self.current_scene():
            self.phase = None
            return
        selected_ids = {tile['locator'] for tile in selected}
        self.ignored.update(tile['locator'] for tile in tiles if tile['locator'] not in selected_ids)
        if not selected:
            self.phase = None
            self.window.update_tile_status()
            return
        directory = str(self.window.tile_directories[0])
        self.phase = 'download'
        self.window.statusBar().showMessage(f'Downloading {len(selected):,} tiles…')
        self.run('download', directory, *(json.dumps(tile) for tile in selected))

    def confirm(self, tiles, message=None):
        prompt = QDialog(self.window)
        prompt.setWindowTitle('Download tile?' if len(tiles) == 1 else 'Download tiles?')
        layout = QVBoxLayout(prompt)
        if message:
            info = QLabel(message)
            info.setWordWrap(True)
            layout.addWidget(info)
        layout.addWidget(QLabel(PROVIDERS[self.provider].label))
        table = QTableWidget(len(tiles), 2)
        table.setHorizontalHeaderLabels(['Tile', 'Size'])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        table.verticalHeader().hide()
        for row, tile in enumerate(tiles):
            name, size = download_tile_items(tile, Qt.CheckState.Checked)
            table.setItem(row, 0, name)
            table.setItem(row, 1, size)
        layout.addWidget(table)
        cost = QLabel()
        cost.setWordWrap(True)
        if self.provider == PAID_PROVIDER:
            layout.addWidget(cost)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No)
        yes = buttons.button(QDialogButtonBox.StandardButton.Yes)
        yes.setDefault(True)
        buttons.accepted.connect(prompt.accept)
        buttons.rejected.connect(prompt.reject)
        layout.addWidget(buttons)

        def checked_tiles():
            return [tile for row, tile in enumerate(tiles)
                    if table.item(row, 0).checkState() == Qt.CheckState.Checked]

        def update_confirmation():
            selected = checked_tiles()
            yes.setEnabled(bool(selected))
            if self.provider == PAID_PROVIDER:
                try:
                    cost.setText(paid_cost_text(selected) if selected else '')
                except (OSError, sqlite3.Error):
                    cost.setText('Could not read the AWS usage ledger.')
                    yes.setEnabled(False)

        table.itemChanged.connect(update_confirmation)
        update_confirmation()
        yes.setFocus()
        base_height = 180 if message else 150
        prompt.resize(650, base_height + min(len(tiles), 10) * table.verticalHeader().defaultSectionSize())
        selected = checked_tiles() if prompt.exec() == QDialog.DialogCode.Accepted else []
        prompt.deleteLater()
        return selected

    def catalog_ready(self, payload):
        log_download_errors('checking downloaded tiles', payload['errors'])
        self.phase = None
        valid = self.current_scene()
        target = self.jump_target
        self.jump_target = None
        if not valid:
            return
        self.ignored.update(self.completed[entry['path']] for entry in payload['tiles'])
        errors = self.download_errors + payload['errors']
        if self.request_scene:
            self.window.append_local_tiles(payload['tiles'], errors)
            if target is not None:
                self.window.jump_to_xy(target['xy'])
        else:
            lonlat = (target['lon'], target['lat']) if target is not None else None
            self.window.open_downloaded_tiles(payload['tiles'], errors, jump_lonlat=lonlat)

    def show_progress(self, message):
        if self.current_scene():
            self.window.statusBar().showMessage(message)

    def failed(self, message):
        phase = self.phase
        is_credential_error = self.worker.failure_type == 'CredentialError'
        log_download_errors(f'{self.provider} {phase}', [message])
        self.phase = None
        if not self.current_scene():
            self.jump_target = self.pending_jump = None
            return
        if is_credential_error:
            self.pending_jump = None
            self.jump_target = None
            self.window.statusBar().showMessage('AWS sign-in required to download tiles.', 7000)
            show_download_error_dialog(
                self.window, self.window, 'AWS sign-in required', message, is_credential_error=True
            )
            return
        if phase == 'search' and self.pending_jump is not None:
            pending = self.pending_jump
            self.pending_jump = None
            self.lookup_jump(*pending)
            return
        was_jump = self.jump_target is not None
        self.jump_target = None
        summary = {
            'search': 'Tile search failed.',
            'catalog': 'Downloaded tiles could not be opened.',
        }.get(phase, 'Tile download failed.')
        self.window.statusBar().showMessage(f'{summary} See terminal for details.', 7000)
        if was_jump:
            self.window.show_toast(summary)

    def stop(self):
        self.timer.stop()
        self.worker.stop()
        self.catalog.stop()
        self.local.stop()


def decode_satellite_tile(data):
    image = QImage.fromData(data)
    if image.size() != QSize(TILE_SIZE, TILE_SIZE):
        raise ValueError('Google Maps returned an unreadable satellite tile.')
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    pixels = image.constBits()
    if hasattr(pixels, 'setsize'):
        pixels.setsize(image.sizeInBytes())
    return np.frombuffer(pixels, dtype=np.uint8).reshape(TILE_SIZE, TILE_SIZE, 4).copy()


class SatelliteOverlay(QObject):
    job_ready = Signal()

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.view = window.viewport
        self.label = QLabel()
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.hide()
        window.statusBar().addPermanentWidget(self.label)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.timer = QTimer(window, interval=150)
        self.timer.timeout.connect(self.poll)
        self.job_ready.connect(self.poll)
        self.job = self.client = self.scene = None
        self.failed = set()
        self.cache = SatelliteCache(self.view.keys.satellite_cache_tile_distances)
        self.view_generation = 0
        self.base_plans = {}
        self.planned = {}
        self.layer_textures = {}
        self.max_zoom_by_path = {}
        self.tile_latitudes = {}
        self.tile_coords = {}
        self.view.view_changed.connect(self.on_view_changed)

    def _notify_job_ready(self, _future):
        try:
            self.job_ready.emit()
        except RuntimeError:
            pass

    def _close_client(self):
        if self.client is not None:
            close = getattr(self.client, 'close', None)
            if callable(close):
                close()
            self.client = None

    def _close_tile_coords(self):
        for coords in self.tile_coords.values():
            coords.close()
        self.tile_coords.clear()

    def tile_coordinates(self, path, payload):
        coords = self.tile_coords.get(path)
        if coords is None:
            coords = TileCoordinates(payload['info'], payload['srs'])
            self.tile_coords[path] = coords
        return coords

    def camera_xy(self):
        return None if self.view.camera is None else self.view.camera.position[:2]

    def on_view_changed(self):
        self.view_generation += 1
        self.prune_cache()

    def prune_cache(self):
        if not self.cache.entries:
            return
        if self.scene is not self.view.tiles:
            self.cache.clear()
            return
        self.cache.prune(self.camera_xy())

    def tile_latitude(self, path, payload):
        lat = self.tile_latitudes.get(path)
        if lat is None:
            center = self.tile_coordinates(path, payload).lonlat(np.zeros(2))
            lat = 40.0 if center is None else float(center[1])
            self.tile_latitudes[path] = lat
        return lat

    def plans_for(self, path, payload, tile):
        cached = self.planned.get(path)
        if cached is not None and cached[0] == self.view_generation:
            return cached[1], cached[2], cached[3]
        max_zoom = self.max_zoom_by_path.get(path, MAX_ZOOM)
        info = payload['info']
        lonlat = self.tile_coordinates(path, payload).lonlat
        base_plan = self.base_plans.get(path)
        if base_plan is None or base_plan.zoom > max_zoom:
            base_plan = plan_atlas(info, lonlat, max_zoom=max_zoom)
            self.base_plans[path] = base_plan
        camera = self.view.camera
        unit = payload['srs'].get('units', {}).get('horizontal')
        meters_per_unit = HORIZONTAL_UNIT_METERS.get(unit, 1.0)
        if camera is not None:
            focus_scene = tile['shift'] if camera.center_point is None else camera.center_point
            focus_xy = focus_scene[:2] - tile['shift'][:2]
            lower_xy = np.subtract(info['bounds'][:2], info['origin'][:2])
            upper_xy = np.subtract(info['bounds'][3:5], info['origin'][:2])
            clamped_xy = np.clip(focus_xy, lower_xy, upper_xy)
            nearest_scene = np.array([
                tile['shift'][0] + clamped_xy[0],
                tile['shift'][1] + clamped_xy[1],
                focus_scene[2],
            ])
            distance_m = float(np.linalg.norm(camera.vantage() - nearest_scene)) * meters_per_unit
        else:
            distance_m = None
            focus_xy = None
        lat_deg = self.tile_latitude(path, payload)
        target_zoom = zoom_for_distance(distance_m, self.view.pixel_size()[0], lat_deg, max_zoom=max_zoom)
        plans = [base_plan]
        if focus_xy is not None and target_zoom > base_plan.zoom:
            detail_plan = plan_atlas(info, lonlat, max_zoom=max_zoom,
                                     focus_xy=focus_xy, target_zoom=target_zoom)
            if detail_plan.zoom - base_plan.zoom >= 3:
                mid_zoom = (base_plan.zoom + detail_plan.zoom) // 2
                mid_plan = plan_atlas(info, lonlat, max_zoom=max_zoom,
                                      focus_xy=focus_xy, target_zoom=mid_zoom)
                if self.plan_key(mid_plan) != self.plan_key(base_plan):
                    plans.append(mid_plan)
            if self.plan_key(detail_plan) != self.plan_key(plans[-1]):
                plans.append(detail_plan)
        sort_dist = float('inf') if distance_m is None else distance_m
        self.planned[path] = (self.view_generation, tuple(plans), focus_xy, sort_dist)
        return tuple(plans), focus_xy, sort_dist

    @staticmethod
    def plan_key(plan):
        return (plan.zoom, plan.x, plan.y, plan.columns, plan.rows)

    def build_client(self):
        method = self.window.viewport.keys.download_settings['satellite_method']
        options = satellite_options(method_override=method)
        if options['method'] == 'tile_api':
            if not options['api_key']:
                self.window.statusBar().showMessage(
                    'Add a Google Maps API key in File → Settings… (Google Maps Tiles)', 7000)
                return None
            return GoogleSatellite(options['api_key'], decode_satellite_tile)
        return GoogleXYZ(decode_satellite_tile)

    def reload_options(self):
        if not self.view.satellite_enabled:
            self.cache.clear()
            return
        self.reset()
        self._close_client()
        self.cache.clear()
        self.base_plans.clear()
        self.max_zoom_by_path.clear()
        self.client = self.build_client()
        if self.client is not None:
            self.poll()
        self.view.update()

    def set_enabled(self, enabled):
        if enabled:
            self._close_client()
            self.client = self.build_client()
            if self.client is None:
                self.window.satellite_action.setChecked(False)
                return
            self.view.satellite_enabled = True
            self.prune_cache()
            if not self.view.show_faces and not self.view.show_dem:
                target = self.window.mesh_target()
                tile = self.view.tiles.get(target, {}) if target is not None else {}
                if tile.get('mesh') is None and tile.get('dem') is not None:
                    self.window.toggle_dem()
                else:
                    self.window.toggle_faces()
            if not self.view.drawn_faces and not self.view.drawn_dems:
                self.window.statusBar().showMessage('Build a triangulation or DEM to display satellite imagery.', 6000)
            self.timer.start()
            self.poll()
        else:
            self.timer.stop()
            self.reset()
            self._close_client()
            self.view.satellite_enabled = False
        self.view.update()

    def reset(self):
        if self.job is not None:
            self.job[3].set()
            self.job[0].cancel()
            self.job = None
        self.view.satellite_images.clear()
        self.layer_textures.clear()
        self.planned.clear()
        self.failed.clear()
        self.label.hide()

    def poll(self):
        if not self.view.satellite_enabled or self.client is None:
            return
        view = self.view
        if self.scene is not view.tiles:
            self.reset()
            self.cache.clear()
            self.base_plans.clear()
            self.max_zoom_by_path.clear()
            self.tile_latitudes.clear()
            self._close_tile_coords()
            self.scene = view.tiles
            view.update()
        camera_xy = self.camera_xy()
        self.cache.prune(camera_xy)
        paths = view.satellite_faces if (view.show_faces or view.show_dem) else ()
        now = time()
        changed = False
        for path in tuple(view.satellite_images):
            if path not in paths:
                del view.satellite_images[path]
                changed = True
        for (path, key), image in tuple(self.layer_textures.items()):
            if path not in paths:
                del self.layer_textures[(path, key)]
            elif image.expires <= now:
                del self.layer_textures[(path, key)]
                self.failed.add(path)
                self.window.statusBar().showMessage('Satellite imagery expired. Toggle the overlay to reload.', 6000)
                changed = True
        self.failed.intersection_update(paths)
        if self.job is not None:
            future, scene, path, cancel, requested_plan = self.job
            if path not in paths:
                cancel.set()
            if future.done():
                self.job = None
                if not cancel.is_set() and scene is view.tiles and path in paths:
                    try:
                        image = future.result()
                    except ValueError as error:
                        self.failed.add(path)
                        message = str(error) if type(error) is ValueError else 'Google Maps returned invalid satellite data.'
                        self.window.statusBar().showMessage(message, 7000)
                    except (KeyError, TypeError, OverflowError):
                        self.failed.add(path)
                        self.window.statusBar().showMessage('Google Maps returned invalid satellite data.', 7000)
                    else:
                        if image is not None:
                            if image.expires <= time():
                                self.failed.add(path)
                            else:
                                actual_key = self.plan_key(image.plan if image.plan is not None else requested_plan)
                                self.layer_textures[(path, actual_key)] = image
                                known_max = self.max_zoom_by_path.get(path, MAX_ZOOM)
                                new_max = known_max
                                if image.zoom < requested_plan.zoom:
                                    new_max = min(new_max, image.zoom)
                                if image.max_zoom is not None:
                                    new_max = min(new_max, image.max_zoom)
                                if new_max < known_max:
                                    self.max_zoom_by_path[path] = new_max
                                    self.planned.pop(path, None)
                                changed = True
        missing = []
        for path in paths:
            if path in self.failed:
                continue
            payload = view.tile_payload(path)
            tile = view.tiles.get(path)
            if payload is None or tile is None:
                continue
            try:
                plans, focus_xy, sort_dist = self.plans_for(path, payload, tile)
            except ValueError as error:
                self.failed.add(path)
                self.window.statusBar().showMessage(str(error), 7000)
                continue
            active_layers = []
            for plan in plans:
                key = self.plan_key(plan)
                tex = self.layer_textures.get((path, key))
                if tex is None:
                    tex = self.cache.assemble_cached(plan, camera_xy)
                    if tex is not None:
                        self.layer_textures[(path, key)] = tex
                if tex is not None:
                    active_layers.append(tex)
                else:
                    missing.append((plan, path, focus_xy, payload, tile, sort_dist))
            # Order finest-to-coarsest so the shader picks the highest-res layer covering each fragment.
            layers = tuple(reversed(active_layers))
            if layers:
                if view.satellite_images.get(path) != layers:
                    view.satellite_images[path] = layers
                    changed = True
            elif path in view.satellite_images:
                del view.satellite_images[path]
                changed = True
        if self.job is None and missing:
            # Fetch base layers first (closest tile first) so the screen is covered before sharpening.
            missing.sort(key=lambda item: (item[0].zoom, item[5]))
            plan, path, focus_xy, payload, tile, _ = missing[0]
            cancel = Event()
            future = self.worker.submit(
                self.client.texture, payload['info'], payload['srs'], cancel,
                plan=plan, tile_cache=self.cache, tile_shift_xy=tile['shift'][:2],
                camera_xy=camera_xy, focus_xy=focus_xy,
            )
            future.add_done_callback(self._notify_job_ready)
            self.job = future, view.tiles, path, cancel, plan
            self.window.statusBar().showMessage('Loading Google satellite imagery…', 5000)
        credits = sorted({
            layer.attribution
            for layers in view.satellite_images.values()
            for layer in (layers if isinstance(layers, tuple) else (layers,))
        })
        if credits:
            self.label.setText('Google Maps · ' + ' · '.join(credits))
            self.label.setToolTip(self.label.text())
            self.label.show()
        else:
            self.label.hide()
        if changed:
            view.update()

    def close(self):
        self.timer.stop()
        self.reset()
        self._close_client()
        self._close_tile_coords()
        self.cache.clear()
        self.worker.shutdown(wait=False, cancel_futures=True)


class TileOverview(QWidget):
    tile_menu_requested = Signal(object, object)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(144)
        self.extents = self.matrix = self.eye = None
        self.tiles = {}
        self.in_view = ()
        self.ground_radius = None
        self.cave_segments_xy = None
        self.projected_map = self.map_background = None

    def set_cave_segments(self, segments_xy):
        self.cave_segments_xy = segments_xy
        self.update()

    def set_tiles(self, tiles):
        self.tiles = tiles
        self.projected_map = self.map_background = None
        if not tiles:
            self.matrix = self.eye = None
            self.in_view = ()
            self.update()
            return
        self.in_view = tuple(path for path in self.in_view if path in tiles)
        lower = np.min([tile['shift'] - tile['extents']/2 for tile in tiles.values()], axis=0)
        upper = np.max([tile['shift'] + tile['extents']/2 for tile in tiles.values()], axis=0)
        self.map_center = (upper + lower) / 2
        self.extents = upper - lower

    def set_view(self, camera, matrix, in_view, ground_radius=None):
        self.matrix, self.eye = matrix, camera.vantage()[:2].copy()
        self.in_view = in_view
        self.ground_radius = ground_radius
        self.update()

    def map_geometry(self):
        size = min(self.height() - 8, self.width() // 2)
        map_x = self.width() - size - 4
        center, scale = overview_frame(self.extents, self.eye - self.map_center[:2], size)
        center += self.map_center[:2]
        factor = scale * size / 2
        key = (self.width(), self.height(), self.devicePixelRatioF(), *center, factor)
        if self.projected_map is not None and self.projected_map[0] == key:
            return self.projected_map[1:]

        def project(x, y):
            return QPointF(map_x + size/2 + (x-center[0])*factor,
                           self.height()/2 - (y-center[1])*factor)

        boxes = {}
        for path, tile in self.tiles.items():
            x, y = tile['shift'][:2]
            half_x, half_y = tile['extents'][:2] / 2
            boxes[path] = QRectF(project(x - half_x, y + half_y), project(x + half_x, y - half_y))
        self.projected_map = key, project, factor, boxes
        self.map_background = None
        return project, factor, boxes

    def contextMenuEvent(self, event):
        if self.eye is not None and self.tiles:
            _, _, boxes = self.map_geometry()
            cursor = QPointF(event.pos())
            paths = tuple(path for path, box in reversed(boxes.items()) if box.contains(cursor))
            if paths:
                event.accept()
                self.tile_menu_requested.emit(paths, event.globalPos())
                return
        event.ignore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor('#a0b3bc'))
        painter.drawText(4, 20, 'Up = +Y')
        for y, label, color in [(45, 'Opened tiles', '#626d76'), (68, 'In view', '#4ade80'),
                                (91, 'Vantage point', '#ffc85c')]:
            painter.fillRect(4, y-10, 10, 10, QColor(color))
            painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
            painter.drawText(23, y, label)
        if self.matrix is None or not self.tiles:
            return
        project, factor, boxes = self.map_geometry()
        if self.map_background is None:
            dpr = self.devicePixelRatioF()
            self.map_background = QPixmap(round(self.width() * dpr), round(self.height() * dpr))
            self.map_background.setDevicePixelRatio(dpr)
            self.map_background.fill(Qt.GlobalColor.transparent)
            background = QPainter(self.map_background)
            background.setRenderHint(QPainter.RenderHint.Antialiasing)
            background.setBrush(QColor('#626d76'))
            background.setPen(QPen(QColor('#16232b'), 1))
            background.drawRects(list(boxes.values()))
            background.end()
        painter.drawPixmap(0, 0, self.map_background)
        painter.save()
        if self.ground_radius is not None:
            limit = QPainterPath()
            radius = self.ground_radius * factor
            limit.addEllipse(project(*self.eye), radius, radius)
            painter.setClipPath(limit)
        for path in self.in_view:
            tile = self.tiles[path]
            shift = tile['shift']
            footprint = view_footprint(tile_matrix(self.matrix, shift), tile['extents'])
            if footprint:
                painter.setPen(QPen(QColor('#b0ffbd'), 1))
                painter.setBrush(QColor('#4ade80'))
                painter.drawPolygon(QPolygonF([project(x + shift[0], y + shift[1]) for x, y in footprint]))
        painter.restore()
        if self.cave_segments_xy is not None and len(self.cave_segments_xy):
            painter.save()
            painter.setPen(QPen(QColor('#00d4ff'), 1.25))
            # Downsample very dense surveys slightly in the small overview widget if needed.
            segs = self.cave_segments_xy
            for x0, y0, x1, y1 in segs:
                painter.drawLine(project(float(x0), float(y0)), project(float(x1), float(y1)))
            painter.restore()
        marker = project(*self.eye)
        painter.setPen(QPen(QColor('#111b22'), 1))
        painter.setBrush(QColor('#ffc85c'))
        painter.drawPolygon(QPolygonF([marker + QPointF(x, y)
                                      for x, y in [(0, -5), (5, 0), (0, 5), (-5, 0)]]))


def copy_icon(color):
    pixmap = QPixmap(54, 54)
    pixmap.setDevicePixelRatio(3)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    back = QPainterPath(QPointF(5.5, 5.5))
    back.lineTo(5.5, 3.5)
    back.quadTo(5.5, 1.5, 7.5, 1.5)
    back.lineTo(14.5, 1.5)
    back.quadTo(16.5, 1.5, 16.5, 3.5)
    back.lineTo(16.5, 10.5)
    back.quadTo(16.5, 12.5, 14.5, 12.5)
    back.lineTo(12.5, 12.5)
    painter.drawPath(back)
    painter.drawRoundedRect(QRectF(1.5, 5.5, 11, 11), 2, 2)
    painter.end()
    return QIcon(pixmap)


class SidebarSection(QFrame):
    def __init__(self, title):
        super().__init__()
        self.title = title
        self.setObjectName('sidebarSection')
        self.setStyleSheet('QFrame#sidebarSection { border: 1px solid palette(alternate-base); border-radius: 4px; }')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(2)

        heading = QHBoxLayout()
        heading.setSpacing(4)
        self.toggle = QToolButton()
        self.toggle.setCheckable(True)
        self.toggle.setAutoRaise(True)
        self.toggle.setFixedSize(22, 22)
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.toggle.toggled.connect(self.update_expansion)
        heading.addWidget(self.toggle)
        label = QLabel(title)
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        heading.addWidget(label, 1)
        layout.addLayout(heading)

        self.body = QWidget()
        layout.addWidget(self.body)
        self.set_expanded(True)

    def set_expanded(self, expanded):
        self.toggle.setChecked(expanded)

    def update_expansion(self, expanded):
        self.body.setVisible(expanded)
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        action = 'Collapse' if expanded else 'Expand'
        self.toggle.setToolTip(f'{action} {self.title}')
        self.toggle.setAccessibleName(self.toggle.toolTip())


class ElidedLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text):
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.update_text()

    def update_text(self):
        self.setText(self.fontMetrics().elidedText(self.toolTip(), Qt.TextElideMode.ElideMiddle,
                                                   self.contentsRect().width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_text()


class Sidebar(QScrollArea):
    hidden_changed = Signal(object)
    coordinate_copied = Signal(str)
    field_value_copied = Signal(str)
    jump_requested = Signal(str)
    cave_toggled = Signal(object, bool)
    cave_fit_requested = Signal(object)
    cave_remove_requested = Signal(object)

    def __init__(self, keys):
        super().__init__()
        self.palette_rgba = keys.palette
        self.setWidgetResizable(True)
        self.setMinimumWidth(300)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        body = QWidget()
        layout = QVBoxLayout(body)
        self.body_layout = layout
        self.setWidget(body)

        classes = SidebarSection('Classifications')
        class_layout = QVBoxLayout(classes.body)
        self.mode = 'Classification'
        self.mode_label = QLabel(self.mode)
        class_layout.addWidget(self.mode_label)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['Class', 'Points', '% of tile'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setFixedHeight(54)
        self.table.itemChanged.connect(self.class_changed)
        self.table.cellClicked.connect(self.class_clicked)
        class_layout.addWidget(self.table)
        point_options = QFormLayout()
        point_options.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.point_size = QSpinBox()
        self.point_size.setRange(1, keys.MAX_POINT_SIZE)
        self.point_size.setValue(keys.point_size)
        self.point_size.setSuffix(' px')
        point_options.addRow('Point diameter', self.point_size)
        class_layout.addLayout(point_options)

        overview = SidebarSection('Tile overview')
        map_layout = QVBoxLayout(overview.body)
        self.overview = TileOverview()
        map_layout.addWidget(self.overview)
        self.fps_label = QLabel('FPS —')
        map_layout.addWidget(self.fps_label)

        coordinates = SidebarSection('Coordinates')
        self.coordinate_layout = QFormLayout(coordinates.body)
        self.coordinate_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.coordinate_names = [QLabel(name) for name in (
            'Center point', 'Point elev.', 'Vantage', 'View azimuth', 'View inclination', 'Vantage elev.')]
        self.coordinate_values = [QLabel('—') for _ in self.coordinate_names]
        for name, value in zip(self.coordinate_names, self.coordinate_values):
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            value.setWordWrap(True)
            self.coordinate_layout.addRow(name, value)

        self.jump_section = SidebarSection('Jump to point')
        jump_layout = QVBoxLayout(self.jump_section.body)
        self.jump_hint = QLabel(f'WGS 84 latitude, longitude  ·  {keys.label("jump_to_point")}')
        self.jump_hint.setWordWrap(True)
        jump_layout.addWidget(self.jump_hint)
        self.jump_input = QLineEdit()
        self.jump_input.setAccessibleName('Jump to WGS 84 coordinate')
        self.jump_input.setPlaceholderText('32.0822, -104.6850')
        self.jump_input.returnPressed.connect(self.submit_jump)
        jump_layout.addWidget(self.jump_input)

        self.selection = SidebarSection('Selected point')
        selection_layout = QVBoxLayout(self.selection.body)
        self._copy_shortcut_label = keys.label('copy_coordinate')
        self._station_name = None
        self._coordinate_text = None
        icon = copy_icon(self.palette().color(QPalette.ColorRole.ButtonText))

        self.station_row = QWidget()
        station_row_layout = QHBoxLayout(self.station_row)
        station_row_layout.setContentsMargins(0, 0, 0, 0)
        station_row_layout.addWidget(QLabel('Station'))
        self.selected_station = QLabel()
        self.selected_station.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.selected_station.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.selected_station.setWordWrap(True)
        self.selected_station.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        station_row_layout.addWidget(self.selected_station, 1)
        self.copy_station_button = QToolButton()
        self.copy_station_button.setIcon(icon)
        self.copy_station_button.setIconSize(QSize(18, 18))
        self.copy_station_button.setAutoRaise(True)
        self.copy_station_button.setToolTip(f'Copy station name ({self._copy_shortcut_label})')
        self.copy_station_button.setAccessibleName('Copy station name')
        self.copy_station_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.copy_station_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_station_button.clicked.connect(self.copy_station)
        station_row_layout.addWidget(self.copy_station_button)
        self.station_row.hide()
        selection_layout.addWidget(self.station_row)

        self.coordinate_row = QWidget()
        coordinate_row_layout = QHBoxLayout(self.coordinate_row)
        coordinate_row_layout.setContentsMargins(0, 0, 0, 0)
        coordinate_row_layout.addWidget(QLabel('WGS 84'))
        self.selected_coordinate = QLabel()
        self.selected_coordinate.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.selected_coordinate.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.selected_coordinate.setWordWrap(True)
        self.selected_coordinate.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        coordinate_row_layout.addWidget(self.selected_coordinate, 1)
        self.copy_coordinate_action = QAction('Copy selected value', self)
        self.copy_coordinate_action.setShortcut(keys.shortcuts['copy_coordinate'])
        self.copy_coordinate_action.setAutoRepeat(False)
        self.copy_coordinate_action.setEnabled(False)
        self.copy_coordinate_action.triggered.connect(self.copy_selected_shortcut)
        self.copy_coordinate_button = QToolButton()
        self.copy_coordinate_button.setIcon(icon)
        self.copy_coordinate_button.setIconSize(QSize(18, 18))
        self.copy_coordinate_button.setAutoRaise(True)
        self.copy_coordinate_button.setEnabled(False)
        self.copy_coordinate_button.setToolTip(f'Copy WGS 84 coordinate ({self._copy_shortcut_label})')
        self.copy_coordinate_button.setAccessibleName('Copy WGS 84 coordinate')
        self.copy_coordinate_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.copy_coordinate_button.clicked.connect(self.copy_coordinate)
        coordinate_row_layout.addWidget(self.copy_coordinate_button)
        selection_layout.addWidget(self.coordinate_row)
        self.selection_status = QLabel()
        self.selection_status.setTextFormat(Qt.TextFormat.PlainText)
        self.selection_status.setWordWrap(True)
        selection_layout.addWidget(self.selection_status)
        self.point_fields = QTableWidget(0, 2)
        self.point_fields.setHorizontalHeaderLabels(['Field', 'Value'])
        self.point_fields.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.point_fields.verticalHeader().hide()
        self.point_fields.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.point_fields.setFixedHeight(238)
        self.point_fields.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.point_fields.customContextMenuRequested.connect(self.show_point_field_menu)
        selection_layout.addWidget(self.point_fields)
        self.selection.hide()

        triangulation = SidebarSection('Triangulation')
        mesh_layout = QVBoxLayout(triangulation.body)
        mesh_options = QFormLayout()
        mesh_options.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.mesh_cores = QSpinBox()
        cores = available_cores()
        self.mesh_cores.setRange(1, cores)
        self.mesh_cores.setValue(min(4, cores))
        self.mesh_cores.setToolTip('Number of CPU workers used for the next triangulation build')
        mesh_options.addRow('Number of cores', self.mesh_cores)
        mesh_layout.addLayout(mesh_options)
        self.build_mesh_button = QPushButton('Build triangulation')
        self.build_mesh_button.setEnabled(False)
        self.build_mesh_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        mesh_layout.addWidget(self.build_mesh_button)
        self.mesh_status = QLabel('Open a point cloud to build a triangulation.')
        self.mesh_status.setTextFormat(Qt.TextFormat.PlainText)
        self.mesh_status.setWordWrap(True)
        self.mesh_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.mesh_tile = ElidedLabel()
        self.mesh_tile.hide()
        mesh_layout.addWidget(self.mesh_tile)
        mesh_layout.addWidget(self.mesh_status)
        self.mesh_progress = QProgressBar()
        self.mesh_progress.hide()
        mesh_layout.addWidget(self.mesh_progress)
        self.faces_hint = QLabel(f'{keys.label("toggle_faces")}  ·  Points / faces')
        mesh_layout.addWidget(self.faces_hint)

        sinkholes = SidebarSection('Sinkhole extraction')
        dem_layout = QVBoxLayout(sinkholes.body)
        self.build_dem_button = QPushButton(f'Build DEM ({keys.label("build_dem")})')
        self.build_dem_button.setEnabled(False)
        self.build_dem_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        dem_layout.addWidget(self.build_dem_button)
        export_noun = ('hillshade && sinkholes'
                       if (keys.hillshade_folder is not None and keys.sinkholes_folder is not None)
                       else ('sinkholes' if keys.sinkholes_folder is not None else 'hillshade'))
        self.build_hillshade_button = QPushButton(f'Build {export_noun} ({keys.label("build_hillshade")})')
        self.build_hillshade_button.setEnabled(False)
        self.build_hillshade_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        dem_layout.addWidget(self.build_hillshade_button)
        self.dem_tile = ElidedLabel()
        self.dem_tile.hide()
        dem_layout.addWidget(self.dem_tile)
        self.dem_status = QLabel('Open a point cloud to extract sinkholes.')
        self.dem_status.setTextFormat(Qt.TextFormat.PlainText)
        self.dem_status.setWordWrap(True)
        self.dem_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        dem_layout.addWidget(self.dem_status)
        self.dem_progress = QProgressBar()
        self.dem_progress.hide()
        dem_layout.addWidget(self.dem_progress)
        self.dem_hint = QLabel(f'{keys.label("toggle_dem")}  ·  Points / DEM')
        dem_layout.addWidget(self.dem_hint)

        cave_section = SidebarSection('Cave surveys')
        cave_layout = QVBoxLayout(cave_section.body)
        self.add_cave_button = QPushButton('Add cave survey…')
        self.add_cave_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        cave_layout.addWidget(self.add_cave_button)
        self.cave_list_container = QWidget()
        self.cave_list_layout = QVBoxLayout(self.cave_list_container)
        self.cave_list_layout.setContentsMargins(0, 2, 0, 2)
        self.cave_list_layout.setSpacing(3)
        self.cave_list_container.hide()
        cave_layout.addWidget(self.cave_list_container)
        self.cave_xray_checkbox = QCheckBox('X-ray through terrain')
        self.cave_xray_checkbox.setChecked(True)
        self.cave_xray_checkbox.setEnabled(False)
        self.cave_xray_checkbox.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        cave_layout.addWidget(self.cave_xray_checkbox)
        self.cave_passages_checkbox = QCheckBox('Passage walls (LRUD)')
        self.cave_passages_checkbox.setChecked(False)
        self.cave_passages_checkbox.setEnabled(False)
        self.cave_passages_checkbox.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        cave_layout.addWidget(self.cave_passages_checkbox)
        self.cave_hide_surface_checkbox = QCheckBox('Hide surface (cave only)')
        self.cave_hide_surface_checkbox.setChecked(False)
        self.cave_hide_surface_checkbox.setEnabled(False)
        self.cave_hide_surface_checkbox.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        cave_layout.addWidget(self.cave_hide_surface_checkbox)
        self.cave_status = QLabel('No cave surveys in project (.mak, .plt, .3d, .lox, .wpj, .kml, .kmz, .geojson).')
        self.cave_status.setTextFormat(Qt.TextFormat.PlainText)
        self.cave_status.setWordWrap(True)
        self.cave_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        cave_layout.addWidget(self.cave_status)

        navigation = SidebarSection('Navigation')
        control_layout = QFormLayout(navigation.body)
        control_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.orbit_checkbox = QCheckBox('Orbit with arrows')
        self.orbit_checkbox.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.orbit_checkbox.setToolTip('Rotate around the center point')
        self.orbit_key_label = QLabel(keys.label('toggle_orbit'))
        control_layout.addRow(self.orbit_key_label, self.orbit_checkbox)
        self.nav_shortcut_labels = []
        for formatter, action in [
            (lambda k: k.label('forward', 'backward') + ' or wheel', 'Forward / back along view'),
            (lambda k: k.label('horizontal_forward', 'horizontal_backward'), 'Horizontal forward / back'),
            (lambda k: k.label('strafe_left', 'strafe_right'), 'Strafe left / right'),
            (lambda k: k.label('rise', 'descend'), 'Move up / down'),
            (lambda k: k.label('look_left', 'look_right'), 'Look left / right'),
            (lambda k: k.label('look_up', 'look_down'), 'Look up / down'),
            (lambda _: 'Left drag / right drag', 'Look around / pan'),
            (lambda _: 'Left click', 'Inspect a point'),
            (lambda k: k.label('copy_coordinate'), 'Copy selected coordinate'),
            (lambda k: k.label('fit_view', 'top_view'), 'Fit / top view'),
            (lambda k: k.label('cycle_colors', 'ground_only'), 'Color / ground only'),
            (lambda k: k.label('cycle_point_size'), 'Cycle point diameter presets'),
            (lambda k: k.label('open_file'), 'Open point cloud'),
            (lambda k: k.label('open_folder'), 'Open folder'),
            (lambda k: k.label('close'), 'Close'),
        ]:
            key_label, action_label = QLabel(formatter(keys)), QLabel(action)
            key_label.setWordWrap(True)
            action_label.setWordWrap(True)
            control_layout.addRow(key_label, action_label)
            self.nav_shortcut_labels.append((key_label, formatter))
        self.sections = {
            'classifications': classes,
            'tile_overview': overview,
            'coordinates': coordinates,
            'jump_to_point': self.jump_section,
            'selected_point': self.selection,
            'triangulation': triangulation,
            'sinkhole_extraction': sinkholes,
            'cave_surveys': cave_section,
            'navigation': navigation,
        }
        for section, expanded in keys.sidebar_sections:
            panel = self.sections[section]
            panel.set_expanded(expanded)
            layout.addWidget(panel)
        layout.addStretch()
        self.hidden, self.before_ground = set(), None

    def apply_settings(self, keys):
        self.palette_rgba = keys.palette
        self._copy_shortcut_label = keys.label('copy_coordinate')
        self.copy_coordinate_action.setShortcut(keys.shortcuts['copy_coordinate'])
        self.copy_station_button.setToolTip(f'Copy station name ({self._copy_shortcut_label})')
        self.copy_coordinate_button.setToolTip(
            'Copy WGS 84 coordinate' if self._station_name is not None
            else f'Copy WGS 84 coordinate ({self._copy_shortcut_label})'
        )
        self.jump_hint.setText(f'WGS 84 latitude, longitude  ·  {keys.label("jump_to_point")}')
        self.faces_hint.setText(f'{keys.label("toggle_faces")}  ·  Points / faces')
        self.dem_hint.setText(f'{keys.label("toggle_dem")}  ·  Points / DEM')
        self.orbit_key_label.setText(keys.label('toggle_orbit'))
        for label_widget, formatter in self.nav_shortcut_labels:
            label_widget.setText(formatter(keys))
        for index, (section, expanded) in enumerate(keys.sidebar_sections):
            panel = self.sections[section]
            panel.set_expanded(expanded)
            self.body_layout.insertWidget(index, panel)
        self.refresh_class_swatches()

    def refresh_class_swatches(self):
        with QSignalBlocker(self.table):
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                if item is None:
                    continue
                code = item.data(Qt.ItemDataRole.UserRole)
                if code is None:
                    continue
                swatch = QPixmap(12, 12)
                swatch.fill(QColor(*self.palette_rgba[4*code:4*code+3]))
                item.setIcon(QIcon(swatch))

    def set_classes(self, counts, *, reset=True):
        if reset:
            self.hidden, self.before_ground = set(), None
        visible = np.flatnonzero(counts)
        total = int(counts.sum())
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(visible))
            for row, code in enumerate(visible):
                code, count = int(code), int(counts[code])
                item = QTableWidgetItem(class_label(code))
                item.setData(Qt.ItemDataRole.UserRole, code)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked if code in self.hidden else Qt.CheckState.Checked)
                swatch = QPixmap(12, 12)
                swatch.fill(QColor(*self.palette_rgba[4*code:4*code+3]))
                item.setIcon(QIcon(swatch))
                self.table.setItem(row, 0, item)
                for column, text in [(1, f'{count:,}'), (2, format_share(count, total))]:
                    metric = QTableWidgetItem(text)
                    metric.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    metric.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(row, column, metric)
        self.table.setFixedHeight(30 + 30 * min(visible.size, 5))
        self.set_mode(self.mode)

    def set_mode(self, mode):
        self.mode = mode
        suffix = ' · Ground only' if self.before_ground is not None else ''
        self.mode_label.setText(mode + suffix)

    def class_clicked(self, row, column):
        if column != 0:
            item = self.table.item(row, 0)
            item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked
                               else Qt.CheckState.Checked)

    def class_changed(self, item):
        if item.column() != 0:
            return
        code = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self.hidden.discard(code)
        else:
            self.hidden.add(code)
        self.before_ground = None
        self.set_mode(self.mode)
        self.hidden_changed.emit(frozenset(self.hidden))

    def toggle_ground(self):
        if self.before_ground is None:
            self.before_ground = self.hidden
            self.hidden = set(range(256)) - {2}
        else:
            self.hidden, self.before_ground = self.before_ground, None
        with QSignalBlocker(self.table):
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                hidden = item.data(Qt.ItemDataRole.UserRole) in self.hidden
                item.setCheckState(Qt.CheckState.Unchecked if hidden else Qt.CheckState.Checked)
        self.set_mode(self.mode)
        self.hidden_changed.emit(frozenset(self.hidden))

    def show_coordinates(self, rows):
        for (name, value), name_label, value_label in zip(rows, self.coordinate_names, self.coordinate_values):
            if name_label.text() != name:
                name_label.setText(name)
            if value_label.text() != value:
                value_label.setText(value)

    def show_mesh_status(self, message):
        self.mesh_status.setText(message)
        self.mesh_status.setToolTip(message)

    def show_dem_status(self, message):
        self.dem_status.setText(message)
        self.dem_status.setToolTip(message)

    def copy_station(self):
        if self._station_name is None:
            return
        QApplication.clipboard().setText(self._station_name)
        self.coordinate_copied.emit(self._station_name)

    def copy_coordinate(self):
        if self._coordinate_text is None:
            return
        QApplication.clipboard().setText(self._coordinate_text)
        self.coordinate_copied.emit(self._coordinate_text)

    def copy_selected_shortcut(self):
        if self._station_name is not None:
            self.copy_station()
        elif self._coordinate_text is not None:
            self.copy_coordinate()

    def show_point_field_menu(self, position):
        item = self.point_fields.itemAt(position)
        if item is None:
            return
        row = item.row()
        field_item = self.point_fields.item(row, 0)
        value_item = self.point_fields.item(row, 1)
        if value_item is None:
            return
        value = value_item.text()
        field = field_item.text() if field_item is not None else ''
        menu = QMenu(self.point_fields)
        preview = value if len(value) <= 36 else value[:33] + '…'
        copy_val = menu.addAction(f'Copy value ({preview})')
        copy_row = menu.addAction(f'Copy "{field}: {preview}"') if field else None
        chosen = menu.exec(self.point_fields.viewport().mapToGlobal(position))
        if chosen is copy_val:
            QApplication.clipboard().setText(value)
            self.field_value_copied.emit(value)
        elif copy_row is not None and chosen is copy_row:
            text = f'{field}: {value}'
            QApplication.clipboard().setText(text)
            self.field_value_copied.emit(text)

    def set_cave_surveys(self, entries):
        while self.cave_list_layout.count():
            child = self.cave_list_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.deleteLater()
        self.cave_list_container.setVisible(bool(entries))
        for entry in entries:
            path = entry['path']
            survey = entry['survey']
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)
            checkbox = QCheckBox(survey.name or path.name)
            checkbox.setChecked(entry['visible'])
            checkbox.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            km = survey.total_length_m / 1000.0
            miles = survey.total_length_m / 1609.344
            checkbox.setToolTip(
                f'{path.name}\n'
                f'{len(survey.station_names):,} stations · {len(survey.segment_indices):,} shots · '
                f'{km:.2f} km ({miles:.2f} mi)\n'
                f'{survey.loop_count:,} loops · RMS {survey.rms_residual_m:.2f} m'
            )
            checkbox.toggled.connect(lambda checked, p=path: self.cave_toggled.emit(p, checked))
            row_layout.addWidget(checkbox, 1)
            fit_btn = QToolButton()
            fit_btn.setText('Fit')
            fit_btn.setToolTip(f'Fit view to {survey.name or path.name}')
            fit_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            fit_btn.clicked.connect(lambda _checked=False, p=path: self.cave_fit_requested.emit(p))
            row_layout.addWidget(fit_btn)
            remove_btn = QToolButton()
            remove_btn.setText('×')
            remove_btn.setToolTip(f'Remove {path.name} from project')
            remove_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            remove_btn.clicked.connect(lambda _checked=False, p=path: self.cave_remove_requested.emit(p))
            row_layout.addWidget(remove_btn)
            self.cave_list_layout.addWidget(row)

    def focus_jump(self):
        self.jump_section.set_expanded(True)
        self.jump_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.jump_input.selectAll()
        self.ensureWidgetVisible(self.jump_input)

    def submit_jump(self):
        coordinate = self.jump_input.text().strip()
        self.jump_input.clear()
        if coordinate:
            self.jump_requested.emit(coordinate)

    def show_selection(self, message=None, fields=(), coordinate=None, station=None):
        self.selection.setVisible(message is not None)
        self._station_name = station
        self._coordinate_text = coordinate
        self.station_row.setVisible(bool(fields) and station is not None)
        if station is not None:
            self.selected_station.setText(station)
        self.coordinate_row.setVisible(bool(fields))
        self.selected_coordinate.setText(coordinate or 'Unavailable')
        self.copy_coordinate_button.setEnabled(coordinate is not None)
        self.copy_coordinate_button.setToolTip(
            'Copy WGS 84 coordinate' if station is not None
            else f'Copy WGS 84 coordinate ({self._copy_shortcut_label})'
        )
        if coordinate is None:
            self.copy_coordinate_button.unsetCursor()
        else:
            self.copy_coordinate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_coordinate_action.setEnabled(station is not None or coordinate is not None)
        self.selection_status.setText(message or '')
        self.point_fields.setVisible(bool(fields))
        self.point_fields.setRowCount(len(fields))
        for row, (name, value) in enumerate(fields):
            for column, text in enumerate((name, str(value))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.point_fields.setItem(row, column, item)
        if message is not None:
            self.point_fields.scrollToTop()
            self.widget().layout().activate()
            self.ensureWidgetVisible(self.selection, 0, 8)


class YaleViewport(QOpenGLWidget):
    view_changed = Signal()
    tile_ready = Signal(object, object)
    load_failed = Signal(str)
    color_changed = Signal(str)
    ground_requested = Signal()
    benchmark_finished = Signal(int)
    point_clicked = Signal(object)
    satellite_failed = Signal(str, str)
    mesh_failed = Signal(str, str)
    dem_failed = Signal(str, str)
    point_size_changed = Signal(int)
    residents_changed = Signal()
    neighbor_failed = Signal(str, str)

    def __init__(self, keys, benchmark_frames=None):
        super().__init__()
        self.keys = keys
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.renderer = self.camera = self.tile = self.pending = None
        self.tiles = {}
        self.neighbors = {}
        self.neighbor_renderers = {}
        self.scene_bounds = None
        self.wanted_tiles = ()
        self.drawn_tiles = ()
        self.failed_tiles = set()
        self.selected_path = None
        self.drawn_faces = frozenset()
        self.drawn_dems = frozenset()
        self.satellite_enabled = False
        self.satellite_images = {}
        self.satellite_faces = ()
        self.show_faces = False
        self.show_dem = False
        self.cave_line_vertices = None
        self.cave_passage_vertices = None
        self.cave_bounds = None
        self.cave_dirty = False
        self.cave_visible = True
        self.cave_xray = True
        self.cave_passages = False
        self.hide_surface = False
        self.selected_cave_xyz = None
        self.held = {}
        self.orbit_enabled = False
        self.orbit_pivot = None
        self.pointer = self.drag_origin = None
        self.left_press = self.selected_vertex = None
        self.mode, self.point_size = 1, keys.point_size
        self.hidden = frozenset()
        self.benchmark_frames = benchmark_frames
        self.frame_timer = QTimer(self, interval=8)
        self.frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self.move)
        self.last_move = 0.
        self.frame_painted = False
        self._paint_deferred = False
        self._paint_pending = False
        self.presented_frames = deque(maxlen=512)
        if not benchmark_frames:
            self.frameSwapped.connect(self.record_presented_frame)

    def initializeGL(self):
        try:
            context = self.context()
            if context.isOpenGLES():
                raise RuntimeError('The viewer needs a desktop OpenGL context.')
            self.renderer = Renderer(lambda name: int(context.getProcAddress(name) or 0),
                                     palette=self.keys.palette)
            context.aboutToBeDestroyed.connect(self.cleanup_gl)
            print('OpenGL renderer:', self.renderer.GetString(0x1f01).decode(), flush=True)
            if self.tile is not None and self.pending is None:
                self.pending = self.tile
            if self.cave_line_vertices is not None:
                self.cave_dirty = True
        except (RuntimeError, TypeError) as error:
            self.load_failed.emit(str(error))
            if self.benchmark_frames:
                self.benchmark_finished.emit(1)

    def cleanup_gl(self):
        if self.renderer is not None:
            self.makeCurrent()
            self.release_neighbors()
            self.renderer.close()
            self.renderer = None
            self.doneCurrent()

    def release_neighbors(self):
        for renderer in self.neighbor_renderers.values():
            renderer.close()
        self.neighbor_renderers.clear()

    def set_tiles(self, tiles):
        origin = np.asarray(self.tile['info']['origin'])
        self.tiles = {}
        self.neighbors.clear()
        self.drawn_tiles = ()
        self.drawn_faces = frozenset()
        self.satellite_faces = ()
        self.satellite_images.clear()
        self.failed_tiles.clear()
        for entry in tiles:
            self.add_tile(entry, origin)
        self.update_scene_bounds()
        if len(self.tiles) > 1:
            self.fit_tile(self.tile['path'], top=True)
        self.update_neighborhood()

    def add_tile(self, entry, origin):
        info = entry['info']
        self.tiles[entry['path']] = {
            'shift': (np.asarray(info['bounds'][:3]) + info['bounds'][3:]) / 2 - origin,
            'extents': tile_extents(info),
            'info': info,
        }

    def update_scene_bounds(self):
        first = next(iter(self.tiles.values()))
        self.tile_edge = max(first['extents'][:2])
        self.scene_bounds = TileBounds(self.tiles)
        self.neighborhood_eye = None
        self.camera.scene_far = self.tile_edge * 2 + max(
            abs(tile['shift'][2]) + tile['extents'][2] / 2 for tile in self.tiles.values()
        ) if len(self.tiles) > 1 else 0.

    @property
    def anchor_path(self):
        return self.tile['path'] if self.tile is not None else None

    def tile_payload(self, path):
        return self.tile if path == self.anchor_path else self.neighbors.get(path)

    def fit_tile(self, path, *, top):
        tile = self.tiles[path]
        self.camera.set_reference(tile['shift'], tile['extents'])
        width, height = self.pixel_size()
        self.camera.fit(width/height, top=top)
        self.orbit_pivot = None

    def remove_tile(self, path):
        tile = self.tiles.pop(path)
        if path == self.anchor_path:
            self.tile = None
        self.failed_tiles.discard(path)
        self.neighbors.pop(path, None)
        if self.tiles:
            self.update_scene_bounds()
            if self.camera.center is tile['shift']:
                first = next(iter(self.tiles.values()))
                self.camera.set_reference(first['shift'], first['extents'])
            self.update_neighborhood()
        else:
            self.clear_scene()
        self.update()

    def clear_scene(self):
        self.tiles = {}
        self.neighbors.clear()
        self.failed_tiles.clear()
        self.tile = self.camera = self.pending = None
        self.scene_bounds = self.orbit_pivot = None
        self.selected_vertex = self.selected_path = None
        self.wanted_tiles = self.drawn_tiles = ()
        self.drawn_faces = frozenset()
        self.satellite_faces = ()
        self.satellite_images.clear()
        self.presented_frames.clear()
        self.held.clear()
        self.frame_timer.stop()
        self.update()

    def update_neighborhood(self):
        eye = self.camera.vantage()[:2]
        if self.neighborhood_eye is not None and np.array_equal(self.neighborhood_eye, eye):
            return
        self.neighborhood_eye = eye.copy()
        self.wanted_tiles, self.covered_by_tile = self.scene_bounds.neighborhood(eye, self.tile_edge)
        self.failed_tiles.intersection_update(self.wanted_tiles)
        for path in self.neighbors.keys() - set(self.wanted_tiles):
            del self.neighbors[path]

    def resident_tiles(self):
        return tuple(payload for path in self.drawn_tiles if path in self.wanted_tiles
                     if (payload := self.tile_payload(path)) is not None)

    def scene_picker(self):
        limit = (self.camera.vantage()[:2].copy(), self.tile_edge) if len(self.tiles) > 1 else None
        return ScenePicker(self.resident_tiles(), self.tiles, limit, self.drawn_faces)

    def pixel_size(self):
        dpr = self.devicePixelRatioF()
        return max(1, round(self.width()*dpr)), max(1, round(self.height()*dpr))

    def pixel_radius(self, logical_radius, size):
        ratio = self.devicePixelRatioF()
        return min(logical_radius, math.hypot(*size) / ratio) * ratio

    def point_size_pixels(self):
        return max(1, round(self.point_size * self.devicePixelRatioF()))

    def view_matrix(self):
        width, height = self.pixel_size()
        return self.camera.matrix(width/height)

    def set_faces(self, enabled):
        self.show_faces = enabled
        if enabled:
            self.show_dem = False
        if self.camera is not None:
            self.camera.center_point = None
            self.orbit_pivot = None
        self.change_view()

    def set_dem(self, enabled):
        self.show_dem = enabled
        if enabled:
            self.show_faces = False
        if self.camera is not None:
            self.camera.center_point = None
            self.orbit_pivot = None
        self.change_view()

    def set_cave_geometry(self, line_vertices, passage_vertices=None, bounds=None):
        self.cave_line_vertices = line_vertices
        self.cave_passage_vertices = passage_vertices
        self.cave_bounds = bounds
        self.cave_dirty = True
        self.selected_cave_xyz = None
        if self.tile is None and bounds is not None:
            width, height = self.pixel_size()
            bounds_arr = np.asarray(bounds, dtype=float)
            center = 0.5 * (bounds_arr[:3] + bounds_arr[3:])
            extents = np.maximum(bounds_arr[3:] - bounds_arr[:3], 1.0)
            if self.camera is None:
                self.camera = Camera({'bounds': bounds}, width / height)
            self.camera.set_reference(center, extents)
            self.camera.fit(width / height)
            self.orbit_pivot = None
        self.change_view()

    def clear_cave_geometry(self):
        self.cave_line_vertices = None
        self.cave_passage_vertices = None
        self.cave_bounds = None
        self.cave_dirty = False
        self.selected_cave_xyz = None
        if self.renderer is not None:
            self.makeCurrent()
            self.renderer.clear_cave()
            self.doneCurrent()
        if self.tile is None:
            self.camera = None
        self.change_view()

    def fit_cave(self, bounds=None, top=False):
        target = self.cave_bounds if bounds is None else bounds
        if target is None:
            return
        bounds_arr = np.asarray(target, dtype=float)
        center = 0.5 * (bounds_arr[:3] + bounds_arr[3:])
        extents = np.maximum(bounds_arr[3:] - bounds_arr[:3], 1.0)
        width, height = self.pixel_size()
        if self.camera is None:
            self.camera = Camera({'bounds': target}, width / height)
        self.camera.set_reference(center, extents)
        self.camera.fit(width / height, top=top)
        self.orbit_pivot = None
        self.change_view()

    def set_cave_visible(self, enabled):
        self.cave_visible = bool(enabled)
        self.update()

    def set_cave_xray(self, enabled):
        self.cave_xray = bool(enabled)
        self.update()

    def set_cave_passages(self, enabled):
        self.cave_passages = bool(enabled)
        self.update()

    def set_hide_surface(self, enabled):
        self.hide_surface = bool(enabled)
        self.update()

    def schedule_tile(self, payload):
        self.pending = payload
        self.update()

    def upload_resident(self, renderer, payload):
        tile = self.tiles[payload['path']]
        vertices = payload['vertices']
        if 'source_rows' not in payload:
            map_source_rows(payload)
        counts = tile.get('class_counts') if tile.get('classified_vertices') == vertices else None
        renderer.upload(vertices, payload['info'], payload['blocks'], count_classes=True, class_counts=counts)
        tile['class_counts'] = renderer.class_counts
        tile['classified_vertices'] = vertices

    def paintGL(self):
        if self.renderer is None:
            return
        width, height = self.pixel_size()
        if self.pending is not None:
            payload, self.pending = self.pending, None
            vertices, info, blocks = payload['vertices'], payload['info'], payload['blocks']
            try:
                if self.benchmark_frames:
                    benchmark_tile(self.renderer, width, height, vertices, info, blocks, self.benchmark_frames,
                                   point_size=self.point_size_pixels())
                    self.benchmark_finished.emit(0)
                    return

                recovering_context = payload is self.tile
                self.release_neighbors()
                self.renderer.upload(vertices, info, blocks, count_classes=True)
                if not recovering_context:
                    self.presented_frames.clear()
                    self.camera = Camera(info, width/height)
                    self.orbit_pivot = None
                    self.tile = payload
                    self.hidden = frozenset()
                    self.selected_vertex = None
                    self.selected_path = None
                    self.tile_ready.emit(payload, self.renderer.class_counts)
            except (ValueError, OSError, RuntimeError) as error:
                self.load_failed.emit(str(error))
                if self.benchmark_frames:
                    self.benchmark_finished.emit(1)
                    return

        if self.camera is None:
            if self.cave_bounds is not None:
                self.camera = Camera({'bounds': self.cave_bounds}, width / height)
                center = 0.5 * (np.asarray(self.cave_bounds[:3], dtype=float) +
                                np.asarray(self.cave_bounds[3:], dtype=float))
                extents = np.asarray(self.cave_bounds[3:], dtype=float) - np.asarray(self.cave_bounds[:3], dtype=float)
                self.camera.set_reference(center, extents)
                self.camera.fit(width / height)
            else:
                self.release_neighbors()
                self.renderer.clear_tile()
                self.renderer.clear_frame(width, height)
                return
        if self.tile is None:
            self.renderer.clear_frame(width, height)
            self._draw_cave_overlay(self.view_matrix())
            self.frame_painted = True
            return
        self.draw_tiles(width, height)
        self.frame_painted = True

    def _draw_cave_overlay(self, matrix):
        if not self.cave_visible or self.cave_line_vertices is None:
            return
        if self.cave_dirty:
            self.cave_dirty = False
            try:
                self.renderer.upload_cave(self.cave_line_vertices, self.cave_passage_vertices)
            except (OSError, ValueError, RuntimeError):
                return
        self.renderer.draw_cave(
            matrix,
            show_passages=self.cave_passages,
            xray=self.cave_xray and self.tile is not None and not self.hide_surface,
            selected_xyz=self.selected_cave_xyz,
            pixel_ratio=self.devicePixelRatioF(),
        )

    def draw_tiles(self, width, height):
        anchor = self.anchor_path
        for path in self.neighbor_renderers.keys() - set(self.wanted_tiles):
            self.neighbor_renderers.pop(path).close()
        if anchor not in self.wanted_tiles:
            if self.renderer.count and self.tile is not None:
                # Existing picks may still reference this payload. Preserve their
                # mappings while dropping the viewport's references to them.
                self.tile = {key: value for key, value in self.tile.items() if key not in ('picker', 'source_rows')}
            self.renderer.clear_tile()
        elif not self.renderer.count and anchor not in self.failed_tiles:
            try:
                self.upload_resident(self.renderer, self.tile)
            except (OSError, ValueError, RuntimeError) as error:
                self.neighbor_failed.emit(anchor, str(error))

        # Upload one tile per paint and evict distant buffers before allocating new ones.
        for path in self.wanted_tiles:
            if path in self.neighbors and path not in self.neighbor_renderers:
                payload = self.neighbors[path]
                renderer = None
                try:
                    renderer = Renderer(self.renderer.lookup, palette=self.keys.palette)
                    self.upload_resident(renderer, payload)
                    self.neighbor_renderers[path] = renderer
                except (OSError, ValueError, RuntimeError) as error:
                    if renderer is not None:
                        renderer.close()
                    del self.neighbors[path]
                    self.neighbor_failed.emit(path, str(error))
                self.update()
                break

        matrix = self.view_matrix()
        drawn = set()
        faces_drawn = set()
        dems_drawn = set()
        satellite_faces = []
        uploaded_mesh = False
        uploaded_dem = False
        self.renderer.clear_frame(width, height)
        if self.hide_surface and self.cave_line_vertices is not None and self.cave_visible:
            self._draw_cave_overlay(matrix)
            return
        eye = self.camera.vantage()[:2]
        for path in sorted(self.wanted_tiles, key=lambda tile: tile == self.selected_path):
            renderer = self.renderer if path == anchor else self.neighbor_renderers.get(path)
            if renderer is None or not renderer.count:
                continue
            if renderer.hidden_classes != self.hidden:
                renderer.set_hidden_classes(self.hidden)
            tile = self.tiles[path]
            mesh = tile.get('mesh')
            dem_info = tile.get('dem')
            payload = self.tile_payload(path)
            if (self.show_faces and mesh is not None and mesh[1] and tile['mesh_vertices'] == payload['vertices'] and
                    not tile.get('mesh_upload_failed') and not renderer.mesh_buffer.value):
                if uploaded_mesh:
                    self.update()
                else:
                    uploaded_mesh = True
                    try:
                        renderer.upload_mesh(*mesh)
                    except (OSError, ValueError, RuntimeError) as error:
                        tile['mesh_upload_failed'] = True
                        self.mesh_failed.emit(path, str(error))
            if (self.show_dem and dem_info is not None and dem_info[2] and tile.get('dem_vertices') == payload['vertices']
                    and not tile.get('dem_upload_failed') and not renderer.dem_buffer.value):
                if uploaded_dem:
                    self.update()
                else:
                    uploaded_dem = True
                    try:
                        data = load_dem_data(dem_info[0])
                        verts, tri_count, blocks = build_dem_mesh(
                            data['dem_z'], data['dem_cls'], data['dem_depth'],
                            data['x_min'], data['y_min'], data['resolution'],
                            self.keys.palette, self.keys.sinkhole_settings,
                            class_counts=renderer.class_counts,
                        )
                        if tri_count:
                            sink_cfg = self.keys.sinkhole_settings
                            renderer.upload_dem(
                                verts, tri_count, blocks,
                                colormap_rgb(sink_cfg['colormap']),
                                sink_cfg['min_depth_for_colormap'],
                                sink_cfg['max_depth_for_colormap'],
                            )
                    except (OSError, ValueError, RuntimeError) as error:
                        tile['dem_upload_failed'] = True
                        self.dem_failed.emit(path, str(error))
            dem = self.show_dem and bool(renderer.dem_buffer.value)
            faces = self.show_faces and not dem and bool(renderer.mesh_buffer.value)
            if faces:
                faces_drawn.add(path)
            if dem:
                dems_drawn.add(path)
            local_matrix = matrix if path == anchor else tile_matrix(matrix, tile['shift'])
            selected = self.selected_vertex if path == (self.selected_path or anchor) else None
            limit = (eye - self.tiles[path]['shift'][:2], self.tile_edge) if len(self.tiles) > 1 else None
            image = self.satellite_images.get(path) if self.satellite_enabled and (faces or dem) else None
            try:
                renderer.set_satellite(image)
            except RuntimeError as error:
                self.satellite_images.pop(path, None)
                self.satellite_failed.emit(path, str(error))
            primitives = renderer.draw(width, height, local_matrix, self.mode, self.point_size_pixels(),
                                       selected, self.devicePixelRatioF(), faces=faces, dem=dem, clear=False,
                                       limit=limit)
            if (faces or dem) and primitives:
                satellite_faces.append(path)
            drawn.add(path)
        self._draw_cave_overlay(matrix)
        self.satellite_faces = tuple(satellite_faces)
        drawn_tiles = tuple(path for path in self.wanted_tiles if path in drawn)
        if faces_drawn != self.drawn_faces or dems_drawn != self.drawn_dems:
            self.drawn_faces = frozenset(faces_drawn)
            self.drawn_dems = frozenset(dems_drawn)
            self.camera.center_point = None
            self.orbit_pivot = None
        if drawn_tiles != self.drawn_tiles:
            self.drawn_tiles = drawn_tiles
            self.residents_changed.emit()

    def record_presented_frame(self):
        # Qt can swap the window for sidebar updates without repainting the scene.
        if self.frame_painted:
            self.presented_frames.append(perf_counter())
            self.frame_painted = False

    def fps_text(self):
        if self.camera is None:
            return 'FPS —'
        frames = self.presented_frames
        now = perf_counter()
        moving = self.frame_timer.isActive() or self.drag_origin is not None
        if not frames or (not moving and now - frames[-1] >= 1):
            frames.clear()
            return 'FPS · Idle'
        while len(frames) > 2 and frames[1] <= now - 1:
            frames.popleft()
        if len(frames) < 2 or frames[-1] <= frames[0]:
            return 'FPS —'
        return f'{(len(frames) - 1) / (frames[-1] - frames[0]):.1f} FPS'

    def set_paint_deferred(self, deferred):
        self._paint_deferred = bool(deferred)

    def consume_deferred_paint(self):
        pending = self._paint_pending
        self._paint_pending = False
        return pending

    def paintEvent(self, event):
        if self._paint_deferred:
            self._paint_pending = True
            return
        super().paintEvent(event)

    def resizeGL(self, width, height):
        self.view_changed.emit()

    def change_view(self):
        self.view_changed.emit()
        self.update()

    def set_hidden(self, hidden):
        self.hidden = hidden
        if self.camera is not None:
            self.camera.center_point = None
            self.orbit_pivot = None
        self.change_view()

    def set_orbit(self, enabled):
        self.orbit_enabled = enabled
        self.orbit_pivot = None

    def set_point_size(self, size):
        if self.point_size != size:
            self.point_size = size
            self.point_size_changed.emit(size)
            self.update()

    def keyPressEvent(self, event):
        chord = event.keyCombination().toCombined()
        action = self.keys.by_chord.get(chord)
        if action in self.keys.MOVEMENT:
            if not event.isAutoRepeat() and self.camera is not None:
                if action in self.keys.LOOK and not any(
                        held_action in self.keys.LOOK for held_action, _ in self.held.values()):
                    self.orbit_pivot = None
                self.held[event.key()] = (action, event.modifiers())
                if not self.frame_timer.isActive():
                    self.last_move = perf_counter() - .008
                    self.move()
                    self.frame_timer.start()
            event.accept()
            return
        if self.camera is None or event.isAutoRepeat():
            super().keyPressEvent(event)
            return
        if action in ('fit_view', 'top_view'):
            self.fit_tile(next(iter(self.tiles)), top=(action == 'top_view'))
        elif action == 'cycle_colors':
            self.mode = (self.mode + 1) % 3
            self.color_changed.emit(('Elevation', 'Classification', 'Intensity')[self.mode])
        elif action == 'ground_only':
            self.ground_requested.emit()
            event.accept()
            return
        elif action == 'cycle_point_size':
            self.set_point_size(1 if self.point_size >= 3 else self.point_size + 1)
            event.accept()
            return
        else:
            super().keyPressEvent(event)
            return
        self.change_view()
        event.accept()

    def keyReleaseEvent(self, event):
        key = event.key()
        if key in self.held:
            if not event.isAutoRepeat():
                del self.held[key]
                if not self.held:
                    self.frame_timer.stop()
            event.accept()
            return
        modifier = self.keys.MODIFIER_KEYS.get(key)
        if modifier is not None:
            self.held = {key: binding for key, binding in self.held.items() if not binding[1] & modifier}
            if not self.held:
                self.frame_timer.stop()
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.held.clear()
        self.frame_timer.stop()
        super().focusOutEvent(event)

    def move(self):
        if self.camera is None:
            return
        now = perf_counter()
        elapsed = min(now - self.last_move, .35)
        self.last_move = now
        held = {action for action, _ in self.held.values()}

        def direction(positive, negative):
            return (positive in held) - (negative in held)

        yaw, pitch = direction('look_left', 'look_right'), direction('look_down', 'look_up')
        if self.orbit_enabled and (yaw or pitch) and self.orbit_pivot is None:
            center = self.camera.center_point
            if center is not None:
                # The background pick can lag a move. Discard a return that left the view.
                clip = np.r_[center, 1] @ self.view_matrix()
                if clip[3] > 0 and np.max(np.abs(clip[:3])) <= clip[3]:
                    self.orbit_pivot = center
        changed = self.camera.navigate(
            direction('forward', 'backward'), direction('strafe_right', 'strafe_left'),
            yaw, pitch, elapsed,
            horizontal=direction('horizontal_forward', 'horizontal_backward'),
            vertical=direction('rise', 'descend'),
            pivot=self.orbit_pivot,
        )
        if changed:
            self.change_view()

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.drag_origin = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            self.left_press = self.drag_origin
        else:
            self.left_press = None
        event.accept()

    def mouseMoveEvent(self, event):
        position = event.position()
        self.pointer = position if self.rect().contains(position.toPoint()) else None
        if self.camera is not None and self.drag_origin is not None:
            delta = position - self.drag_origin
            buttons = event.buttons()
            if buttons & Qt.MouseButton.LeftButton:
                if self.left_press is not None:
                    delta = position - self.left_press
                    if delta.manhattanLength() < QApplication.startDragDistance():
                        event.accept()
                        return
                    self.left_press = None
                self.camera.rotate(-delta.x() * .006, delta.y() * .006)
                self.change_view()
            elif buttons & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
                self.camera.pan(delta.x(), delta.y(), max(1, self.width()))
                self.change_view()
        self.drag_origin = position if event.buttons() else None
        event.accept()

    def mouseReleaseEvent(self, event):
        position = event.position()
        if (event.button() == Qt.MouseButton.LeftButton and self.left_press is not None
                and (position - self.left_press).manhattanLength() < QApplication.startDragDistance()
                and 0 <= position.x() < self.width() and 0 <= position.y() < self.height()):
            self.point_clicked.emit(position)
        self.left_press = None
        self.drag_origin = None
        event.accept()

    def leaveEvent(self, event):
        self.pointer = None
        super().leaveEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y() / 120
        if self.camera is not None and delta:
            delta = max(-50., min(50., delta))
            direction = 1 if delta > 0 else -1
            remaining = abs(delta)
            while remaining > 0:
                step = min(1., remaining)
                self.camera.navigate(direction, 0, 0, 0, .12 * step)
                remaining -= step
            self.change_view()
        event.accept()


class ViewportContainer(QWidget):
    """Holds the OpenGL viewport and defers its resize/repaint during splitter drags."""

    def __init__(self, viewport, parent=None):
        super().__init__(parent)
        self.viewport = viewport
        self.viewport.setParent(self)
        self._resize_deferred = False
        self.setMinimumWidth(viewport.minimumWidth())
        self.setMinimumHeight(viewport.minimumHeight())
        self.setSizePolicy(viewport.sizePolicy())
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, QColor(9, 15, 22))
        self.setPalette(palette)
        self.setAutoFillBackground(True)

    def sizeHint(self):
        return self.viewport.sizeHint()

    def minimumSizeHint(self):
        return self.viewport.minimumSizeHint()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._resize_deferred:
            self.viewport.setGeometry(self.rect())

    def set_resize_deferred(self, deferred):
        deferred = bool(deferred)
        if self._resize_deferred == deferred:
            return
        self._resize_deferred = deferred
        if hasattr(self.viewport, 'set_paint_deferred'):
            self.viewport.set_paint_deferred(deferred)
        if not deferred:
            pending = (self.viewport.consume_deferred_paint()
                       if hasattr(self.viewport, 'consume_deferred_paint') else False)
            if self.viewport.geometry() != self.rect():
                self.viewport.setGeometry(self.rect())
            elif pending:
                self.viewport.update()


class DeferredViewportSplitterHandle(QSplitterHandle):
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.splitter().set_dragging(True)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.splitter().set_dragging(False)

    def event(self, event):
        if event.type() == QEvent.Type.UngrabMouse:
            self.splitter().set_dragging(False)
        return super().event(event)


class DeferredViewportSplitter(QSplitter):
    dragging_changed = Signal(bool)

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self._dragging = False

    def createHandle(self):
        return DeferredViewportSplitterHandle(self.orientation(), self)

    def set_dragging(self, dragging):
        dragging = bool(dragging)
        if self._dragging != dragging:
            self._dragging = dragging
            self.dragging_changed.emit(dragging)


class YaleWindow(QMainWindow):
    def __init__(self, args, keys):
        super().__init__()
        self.setWindowTitle('YALE')
        self.viewport = YaleViewport(keys, args.benchmark)
        self.center_scan = load_center_scan() if keys.center_pick_backend == 'auto' and not args.benchmark else None
        self.sidebar = None
        self.toast = None
        self.download_dialog = None
        self.settings_dialog = None
        self.download_provider = keys.download_settings['point_cloud_method']
        self.navigation_downloads = None
        self.satellite = None
        self.scene_crs = None
        self.georef = self.future = self.request = self.picked = None
        self.hover_kind = None
        self.center_future = self.center_request = None
        self.jump_future = self.jump_waiting = self.pending_jump_lonlat = None
        self.click_id = self.click_request = self.click_future = None
        self.details_pending = self.details_request = None
        self.pick_worker = None
        source_dirs = getattr(args, 'tile_dirs', None)
        self.tile_directories = tuple(path.expanduser().resolve()
                                      for path in (source_dirs or (keys.default_folder,)))
        cache_dir = args.cache_dir or folder_cache(self.tile_directories[0])
        self.loader = TileLoader(cache_dir, self)
        self.catalog_loader = TileLoader(cache_dir, self)
        self.neighbor_loader = TileLoader(cache_dir, self)
        self.pending_catalog = None
        self.opening_local_catalog = False
        self.startup_crs_skipped = 0
        self.neighbor_job = None
        self.prepared_neighbors = OrderedDict()
        self.details_loader = TileLoader(cache_dir, self)
        self.mesh_loader = TileLoader(cache_dir, self)
        self.mesh_prepare = TileLoader(cache_dir, self)
        self.mesh_job = None
        self.mesh_panel_path = None
        self.dem_loader = TileLoader(cache_dir, self)
        self.dem_prepare = TileLoader(cache_dir, self)
        self.dem_job = None
        self.dem_panel_path = None
        self.cave_surveys = []
        self.cave_directory = None
        self.details_loader.ready.connect(self.show_point_details)
        self.details_loader.failed.connect(self.point_details_failed)
        folder = args.tile.parent if args.tile is not None else self.tile_directories[0]
        self.directory = folder if folder.is_dir() else VIEWER_DIR
        self.loading = False
        self.open_action = QAction('&Open…', self)
        self.open_action.setShortcut(keys.shortcuts['open_file'])
        self.open_action.triggered.connect(self.choose_file)
        self.open_folder_action = QAction('Open &folder…', self)
        self.open_folder_action.setShortcut(keys.shortcuts['open_folder'])
        self.open_folder_action.triggered.connect(self.choose_folder)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(120)
        self.progress.hide()

        if args.benchmark:
            self.setCentralWidget(self.viewport)
            self.viewport.setFixedSize(1280, 800)
            self.viewport.benchmark_finished.connect(QApplication.instance().exit,
                                                     Qt.ConnectionType.QueuedConnection)
        else:
            self.navigation_downloads = NavigationDownloads(self, cache_dir)
            file_menu = self.menuBar().addMenu('&File')
            file_menu.addAction(self.open_action)
            file_menu.addAction(self.open_folder_action)
            file_menu.addAction('&Add cave survey…', self.choose_cave_survey)
            file_menu.addAction('&Download point clouds…', self.choose_download)
            file_menu.addSeparator()
            self.settings_action = file_menu.addAction('&Settings…', self.choose_settings)
            file_menu.addSeparator()
            self.close_action = QAction('&Quit', self)
            self.close_action.setShortcut(keys.shortcuts['close'])
            self.close_action.triggered.connect(self.close)
            file_menu.addAction(self.close_action)

            view_menu = self.menuBar().addMenu('&View')
            self.satellite = SatelliteOverlay(self)
            self.satellite_action = QAction('Google Maps &satellite imagery', self, checkable=True)
            self.satellite_action.setShortcut(keys.shortcuts['toggle_satellite'])
            self.satellite_action.setAutoRepeat(False)
            self.satellite_action.toggled.connect(self.satellite.set_enabled)
            view_menu.addAction(self.satellite_action)
            self.viewport.satellite_failed.connect(self.satellite_upload_failed)

            self.sidebar = Sidebar(keys)
            self.addAction(self.sidebar.copy_coordinate_action)
            self.faces_action = QAction('Switch points / faces', self)
            self.faces_action.setShortcut(keys.shortcuts['toggle_faces'])
            self.faces_action.setAutoRepeat(False)
            self.faces_action.triggered.connect(self.toggle_faces)
            self.addAction(self.faces_action)
            self.sidebar.build_mesh_button.clicked.connect(self.build_triangulation)
            self.sidebar.overview.tile_menu_requested.connect(self.show_tile_menu)
            self.mesh_prepare.progress.connect(self.sidebar.show_mesh_status)
            self.mesh_prepare.ready.connect(self.start_mesh_worker)
            self.mesh_prepare.failed.connect(self.mesh_failed)
            self.mesh_loader.progress_counts.connect(self.update_mesh_progress)
            self.mesh_loader.ready.connect(self.mesh_ready)
            self.mesh_loader.failed.connect(self.mesh_failed)
            self.viewport.mesh_failed.connect(self.mesh_upload_failed)
            self.dem_action = QAction('Switch points / DEM', self)
            self.dem_action.setShortcut(keys.shortcuts['toggle_dem'])
            self.dem_action.setAutoRepeat(False)
            self.dem_action.triggered.connect(self.toggle_dem)
            self.addAction(self.dem_action)
            self.build_dem_action = QAction('Build DEM', self)
            self.build_dem_action.setShortcut(keys.shortcuts['build_dem'])
            self.build_dem_action.setAutoRepeat(False)
            self.build_dem_action.triggered.connect(self.build_dem_for_current)
            self.addAction(self.build_dem_action)
            self.build_hillshade_action = QAction('Build hillshade', self)
            self.build_hillshade_action.setShortcut(keys.shortcuts['build_hillshade'])
            self.build_hillshade_action.setAutoRepeat(False)
            self.build_hillshade_action.triggered.connect(self.build_hillshade)
            self.addAction(self.build_hillshade_action)
            self.sidebar.build_dem_button.clicked.connect(self.build_dem_or_toggle)
            self.sidebar.build_hillshade_button.clicked.connect(self.build_hillshade)
            self.sidebar.add_cave_button.clicked.connect(self.choose_cave_survey)
            self.sidebar.cave_toggled.connect(self.toggle_cave_survey)
            self.sidebar.cave_fit_requested.connect(self.fit_cave_survey)
            self.sidebar.cave_remove_requested.connect(self.remove_cave_survey)
            self.sidebar.cave_xray_checkbox.toggled.connect(self.viewport.set_cave_xray)
            self.sidebar.cave_passages_checkbox.toggled.connect(self.viewport.set_cave_passages)
            self.sidebar.cave_hide_surface_checkbox.toggled.connect(self.viewport.set_hide_surface)
            self.dem_prepare.progress.connect(self.sidebar.show_dem_status)
            self.dem_prepare.ready.connect(self.start_dem_worker)
            self.dem_prepare.failed.connect(self.dem_failed)
            self.dem_loader.progress.connect(self.sidebar.show_dem_status)
            self.dem_loader.progress_counts.connect(self.update_dem_progress)
            self.dem_loader.ready.connect(self.dem_ready)
            self.dem_loader.failed.connect(self.dem_failed)
            self.viewport.dem_failed.connect(self.dem_upload_failed)
            self.orbit_action = QAction('Orbit with arrow keys', self)
            self.orbit_action.setShortcut(keys.shortcuts['toggle_orbit'])
            self.orbit_action.setAutoRepeat(False)
            self.orbit_action.triggered.connect(self.sidebar.orbit_checkbox.toggle)
            self.addAction(self.orbit_action)
            self.sidebar.orbit_checkbox.toggled.connect(self.viewport.set_orbit)
            self.jump_action = QAction('Jump to point', self)
            self.jump_action.setShortcut(keys.shortcuts['jump_to_point'])
            self.jump_action.triggered.connect(self.sidebar.focus_jump)
            self.addAction(self.jump_action)
            self.sidebar.jump_requested.connect(self.jump_to_point)
            self.sidebar.coordinate_copied.connect(lambda coordinate: self.show_toast(f'Copied "{coordinate}"'))
            self.sidebar.field_value_copied.connect(lambda value: self.show_toast(f'Copied "{value}"'))
            self.toast = QLabel(self)
            self.toast.setTextFormat(Qt.TextFormat.PlainText)
            self.toast.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self.toast.setStyleSheet(
                'background: palette(window); color: palette(window-text); '
                'border: 1px solid palette(highlight); border-radius: 6px; padding: 5px 10px;'
            )
            self.toast.hide()
            self.toast_timer = QTimer(self, singleShot=True, interval=1500)
            self.toast_timer.timeout.connect(self.toast.hide)
            self.viewport.setMinimumWidth(240)
            self.viewport_container = ViewportContainer(self.viewport)
            splitter = DeferredViewportSplitter(Qt.Orientation.Horizontal)
            splitter.setOpaqueResize(True)
            splitter.setChildrenCollapsible(False)
            splitter.setHandleWidth(6)
            splitter.setStyleSheet("""
                QSplitter::handle { background: palette(alternate-base); }
                QSplitter::handle:hover { background: palette(highlight); }
            """)
            splitter.addWidget(self.viewport_container)
            splitter.addWidget(self.sidebar)
            splitter.handle(1).setCursor(Qt.CursorShape.SizeHorCursor)
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 0)
            splitter.dragging_changed.connect(self.viewport_container.set_resize_deferred)
            self.splitter = splitter
            self.setCentralWidget(splitter)
            self.setMinimumSize(640, 420)
            self.resize(1280, 800)
            splitter.setSizes([self.width() - 348 - splitter.handleWidth(), 348])
            self.statusBar().addPermanentWidget(self.progress)
            self.viewport.tile_ready.connect(self.show_tile)
            self.viewport.residents_changed.connect(self.update_resident_tiles)
            self.viewport.neighbor_failed.connect(self.neighbor_failed)
            self.viewport.point_clicked.connect(self.select_point)
            self.viewport.view_changed.connect(self.refresh_view)
            self.viewport.color_changed.connect(self.sidebar.set_mode)
            self.sidebar.point_size.valueChanged.connect(self.viewport.set_point_size)
            self.viewport.point_size_changed.connect(self.sidebar.point_size.setValue)
            self.viewport.ground_requested.connect(self.sidebar.toggle_ground)
            self.sidebar.hidden_changed.connect(self.viewport.set_hidden)
            self.pick_worker = ThreadPoolExecutor(max_workers=3)
            self.pick_timer = QTimer(self, interval=80)
            self.pick_timer.timeout.connect(self.update_pick)
            self.fps_timer = QTimer(self, interval=500)
            self.fps_timer.timeout.connect(self.update_fps)

        self.loader.progress.connect(self.load_progress)
        self.loader.ready.connect(self.prepared)
        self.loader.failed.connect(self.load_failed)
        self.catalog_loader.ready.connect(self.catalog_ready)
        self.catalog_loader.failed.connect(self.load_failed)
        self.neighbor_loader.ready.connect(self.neighbor_ready)
        self.neighbor_loader.failed.connect(self.neighbor_load_failed)
        self.viewport.load_failed.connect(self.load_failed)
        QTimer.singleShot(0, self.open_local_catalog if args.tile is None else lambda: self.open_file(args.tile))
        QTimer.singleShot(1500, self.check_context)

    def update_fps(self):
        text = self.viewport.fps_text()
        if text != self.sidebar.fps_label.text():
            self.sidebar.fps_label.setText(text)

    def show_toast(self, message):
        self.toast.setText(message)
        self.toast.adjustSize()
        self.position_toast()
        self.toast.show()
        self.toast.raise_()
        self.toast_timer.start()

    def position_toast(self):
        area = self.centralWidget().geometry()
        self.toast.move(area.left() + (area.width() - self.toast.width()) // 2,
                        area.bottom() - self.toast.height() - 12)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.toast is not None and self.toast.isVisible():
            self.position_toast()

    def check_context(self):
        if not self.viewport.isValid():
            self.load_failed('Qt could not create a desktop OpenGL context.')

    def choose_file(self):
        names, _ = QFileDialog.getOpenFileNames(
            self, 'Open point clouds', str(self.directory), f'LiDAR point clouds ({LAS_PATTERNS})')
        if names:
            self.open_files(map(Path, names))
        self.viewport.setFocus()

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Open YALE folder', str(self.tile_directories[0]))
        if folder:
            self.open_folder(Path(folder))
        self.viewport.setFocus()

    def choose_cave_survey(self):
        start_dir = str(self.cave_directory or self.directory)
        names, _ = QFileDialog.getOpenFileNames(
            self,
            'Add cave survey',
            start_dir,
            CAVE_FILE_DIALOG_FILTER,
        )
        for name in names:
            self.add_cave_survey(Path(name), copy_to_project=True)
        self.viewport.setFocus()

    def add_cave_survey(self, path, *, copy_to_project=True, fit=None):
        source = Path(path).expanduser().resolve()
        self.cave_directory = source.parent
        try:
            survey = load_cave_survey(source)
        except (OSError, ValueError, RuntimeError) as error:
            self.show_toast(f'Could not load cave survey: {error}')
            if self.sidebar is not None and not self.cave_surveys:
                self.sidebar.cave_status.setText(f'Error: {error}')
            return

        if (self.viewport.tile is not None or copy_to_project) and not survey.georeferenced:
            mak = find_referencing_mak(source)
            hint = (f'Add "{mak.name}" instead.' if mak is not None
                    else 'Add a georeferenced project file (.mak, .wpj, .3d, .lox, .kml, .kmz, .geojson, or georeferenced .plt) instead.')
            message = f'{source.name} is not georeferenced and cannot be overlaid on LiDAR.\n\n{hint}'
            QMessageBox.warning(self, 'Cave survey is not georeferenced', message)
            return

        target = source
        if copy_to_project:
            project_folder = self.active_project_folder() or (self.tile_directories[0] if self.tile_directories else None)
            if project_folder is not None:
                try:
                    target = copy_cave_survey_to_folder(source, project_folder)
                    survey = load_cave_survey(target)
                except (OSError, ValueError, RuntimeError) as error:
                    self.show_toast(f'Could not copy cave survey into project: {error}')
                    target = source

        # Replace existing entry if the same path is already loaded.
        replaced = False
        for idx, entry in enumerate(self.cave_surveys):
            if entry['path'] == target:
                self.cave_surveys[idx] = {'path': target, 'survey': survey, 'visible': True}
                replaced = True
                break
        if not replaced:
            self.cave_surveys.append({'path': target, 'survey': survey, 'visible': True})

        should_fit = (self.viewport.tile is None) if fit is None else fit
        self.sync_caves_to_scene(fit_path=target if should_fit else None)
        if self.viewport.tile is None:
            self.pick_timer.start()
            self.fps_timer.start()
            self.update_fps()
            self.refresh_view()

    def load_project_cave_surveys(self):
        project_folder = self.active_project_folder() or (self.tile_directories[0] if self.tile_directories else None)
        if project_folder is None:
            return
        discovered = discover_all_project_surveys(project_folder)
        if not discovered:
            return
        loaded_any = False
        for path in discovered:
            if any(entry['path'] == path for entry in self.cave_surveys):
                continue
            try:
                survey = load_cave_survey(path)
            except (OSError, ValueError, RuntimeError):
                continue
            self.cave_surveys.append({'path': path, 'survey': survey, 'visible': True})
            loaded_any = True
        if loaded_any:
            self.sync_caves_to_scene(fit_path=None)
            if self.viewport.tile is None and self.viewport.camera is not None:
                self.pick_timer.start()
                self.fps_timer.start()
                self.update_fps()
                self.refresh_view()

    def sync_caves_to_scene(self, *, fit_path=None):
        if not self.cave_surveys:
            self.viewport.clear_cave_geometry()
            self._update_cave_sidebar()
            return
        has_tile = self.viewport.tile is not None and self.georef is not None
        if has_tile:
            scene_origin = self.georef.origin
            scene_srs = self.viewport.tile['srs']
            unit_scale = 1.0
            units = (scene_srs or {}).get('units') or {}
            v_unit = (units.get('vertical') or units.get('horizontal') or '').lower()
            if 'foot' in v_unit or 'feet' in v_unit or v_unit == 'ft':
                unit_scale = 1.0 / FEET_TO_METERS
        else:
            # Shared standalone origin: center of all georeferenced caves (using metric UTM if geographic).
            first_geo = next((e['survey'] for e in self.cave_surveys if e['survey'].georeferenced), None)
            if first_geo is not None and first_geo.crs_proj:
                norm_crs = _normalize_crs_string(first_geo.crs_proj)
                if norm_crs and norm_crs.upper() == 'EPSG:4326':
                    all_pts = np.vstack([
                        e['survey'].station_xyz_m for e in self.cave_surveys
                        if _normalize_crs_string(e['survey'].crs_proj) == norm_crs
                    ])
                    utm_crs = _auto_utm_crs(float(np.mean(all_pts[:, 0])), float(np.mean(all_pts[:, 1])))
                    proj_xy = transform_xy(all_pts[:, :2], 'EPSG:4326', utm_crs)
                    if proj_xy is not None:
                        metric = np.column_stack((proj_xy, all_pts[:, 2]))
                        scene_origin = 0.5 * (metric.min(axis=0) + metric.max(axis=0))
                        scene_srs = {'horizontal': utm_crs, 'units': {'horizontal': 'metre', 'vertical': 'metre'}}
                    else:
                        scene_origin = None
                        scene_srs = None
                else:
                    all_pts = np.vstack([
                        e['survey'].station_xyz_m for e in self.cave_surveys
                        if e['survey'].georeferenced and _normalize_crs_string(e['survey'].crs_proj) == norm_crs
                    ])
                    scene_origin = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
                    scene_srs = {'horizontal': norm_crs, 'units': {'horizontal': 'metre', 'vertical': 'metre'}}
            else:
                scene_origin = None
                scene_srs = None
            unit_scale = 1.0

            if self.georef is not None:
                self.georef.close()
                self.georef = None
            if scene_origin is not None and scene_srs is not None:
                self.georef = TileCoordinates({'origin': scene_origin.tolist()}, scene_srs)

        visible_lines = []
        visible_passages = []
        visible_segs_xy = []
        all_lo = []
        all_hi = []
        fit_bounds = None
        for entry in self.cave_surveys:
            survey = entry['survey']
            try:
                scene_xyz, wgs84 = project_survey_to_scene(survey, scene_origin, scene_srs)
            except (OSError, ValueError, RuntimeError) as error:
                self.show_toast(f'Cave survey projection failed ({survey.source_path.name}): {error}')
                entry['scene_xyz'] = None
                entry['wgs84'] = None
                entry['bounds'] = None
                continue
            entry['scene_xyz'] = scene_xyz
            entry['wgs84'] = wgs84
            lo = scene_xyz.min(axis=0)
            hi = scene_xyz.max(axis=0)
            entry['bounds'] = [float(lo[0]), float(lo[1]), float(lo[2]), float(hi[0]), float(hi[1]), float(hi[2])]
            entry['line_vertices'] = build_centerline_vertices(survey, scene_xyz)
            entry['passage_vertices'] = build_cave_passage_vertices(
                survey, scene_xyz, scene_origin=scene_origin, scene_srs=scene_srs, unit_scale=unit_scale,
            )
            if entry['path'] == fit_path:
                fit_bounds = entry['bounds']
            if entry['visible']:
                if len(entry['line_vertices']):
                    visible_lines.append(entry['line_vertices'])
                if len(entry['passage_vertices']):
                    visible_passages.append(entry['passage_vertices'])
                seg = survey.segment_indices
                if len(seg):
                    visible_segs_xy.append(np.column_stack((
                        scene_xyz[seg[:, 0], 0], scene_xyz[seg[:, 0], 1],
                        scene_xyz[seg[:, 1], 0], scene_xyz[seg[:, 1], 1],
                    )))
                all_lo.append(lo)
                all_hi.append(hi)

        if visible_lines:
            combined_lines = np.concatenate(visible_lines)
            combined_passages = np.concatenate(visible_passages) if visible_passages else np.empty(0, dtype=CAVE_LINE_VERTEX)
            lo_all = np.min(all_lo, axis=0)
            hi_all = np.max(all_hi, axis=0)
            bounds = [float(lo_all[0]), float(lo_all[1]), float(lo_all[2]),
                      float(hi_all[0]), float(hi_all[1]), float(hi_all[2])]
            self.viewport.set_cave_geometry(combined_lines, combined_passages, bounds=bounds)
            if fit_bounds is not None:
                self.viewport.fit_cave(fit_bounds)
            elif not has_tile:
                self.viewport.fit_cave(bounds)
        else:
            self.viewport.clear_cave_geometry()

        if self.sidebar is not None:
            self.sidebar.overview.set_cave_segments(np.vstack(visible_segs_xy) if visible_segs_xy else None)
        self._update_cave_sidebar()

    def _update_cave_sidebar(self):
        if self.sidebar is None:
            return
        self.sidebar.set_cave_surveys(self.cave_surveys)
        has_any = bool(self.cave_surveys)
        has_passages = any(len(e.get('passage_vertices', ())) > 0 for e in self.cave_surveys if e['visible'])
        self.sidebar.cave_xray_checkbox.setEnabled(has_any)
        self.sidebar.cave_passages_checkbox.setEnabled(has_passages)
        self.sidebar.cave_hide_surface_checkbox.setEnabled(has_any)
        if not has_any:
            self.sidebar.cave_hide_surface_checkbox.setChecked(False)
            self.sidebar.cave_status.setText('No cave surveys in project (.mak, .plt, .3d, .lox, .wpj, .kml, .kmz, .geojson).')
            return
        total_stations = sum(len(e['survey'].station_names) for e in self.cave_surveys)
        total_shots = sum(len(e['survey'].segment_indices) for e in self.cave_surveys)
        total_m = sum(e['survey'].total_length_m for e in self.cave_surveys)
        total_loops = sum(e['survey'].loop_count for e in self.cave_surveys)
        km = total_m / 1000.0
        miles = total_m / 1609.344
        if len(self.cave_surveys) == 1:
            survey = self.cave_surveys[0]['survey']
            geo_note = (f'{survey.crs_proj}' if survey.georeferenced
                        else 'Un-georeferenced (add .mak for UTM/datum)')
            lines = [
                f'{total_stations:,} stations · {total_shots:,} shots · {km:.2f} km ({miles:.2f} mi)',
                f'{total_loops:,} loops · RMS {survey.rms_residual_m:.2f} m · {geo_note}',
            ]
            if survey.warnings:
                lines.append('Note: ' + '; '.join(survey.warnings[:2]))
        else:
            lines = [
                f'{len(self.cave_surveys)} surveys · {total_stations:,} stations · {total_shots:,} shots',
                f'{km:.2f} km ({miles:.2f} mi) · {total_loops:,} loops',
            ]
        self.sidebar.cave_status.setText('\n'.join(lines))

    def toggle_cave_survey(self, path, visible):
        for entry in self.cave_surveys:
            if entry['path'] == path:
                entry['visible'] = bool(visible)
                break
        self.sync_caves_to_scene(fit_path=None)

    def fit_cave_survey(self, path=None):
        bounds = None
        if path is not None:
            for entry in self.cave_surveys:
                if entry['path'] == path:
                    bounds = entry.get('bounds')
                    break
        self.viewport.fit_cave(bounds)
        self.viewport.setFocus()

    def remove_cave_survey(self, path):
        project_folder = self.active_project_folder() or (self.tile_directories[0] if self.tile_directories else None)
        if project_folder is not None:
            remove_cave_survey_from_folder(path, project_folder)
        self.cave_surveys = [entry for entry in self.cave_surveys if entry['path'] != path]
        self.sync_caves_to_scene(fit_path=None)
        self.show_toast(f'Removed {Path(path).name}')
        self.viewport.setFocus()

    def apply_settings(self, keys):
        self.viewport.keys = keys
        self.viewport.held.clear()
        self.viewport.set_point_size(keys.point_size)
        if self.viewport.renderer is not None:
            self.viewport.makeCurrent()
            self.viewport.renderer.set_palette(keys.palette)
            for neighbor in self.viewport.neighbor_renderers.values():
                neighbor.set_palette(keys.palette)
            self.viewport.doneCurrent()
        self.center_scan = load_center_scan() if keys.center_pick_backend == 'auto' else None
        self.open_action.setShortcut(keys.shortcuts['open_file'])
        self.open_folder_action.setShortcut(keys.shortcuts['open_folder'])
        if self.sidebar is not None:
            self.close_action.setShortcut(keys.shortcuts['close'])
            self.satellite_action.setShortcut(keys.shortcuts['toggle_satellite'])
            self.faces_action.setShortcut(keys.shortcuts['toggle_faces'])
            self.dem_action.setShortcut(keys.shortcuts['toggle_dem'])
            self.build_dem_action.setShortcut(keys.shortcuts['build_dem'])
            self.build_hillshade_action.setShortcut(keys.shortcuts['build_hillshade'])
            self.orbit_action.setShortcut(keys.shortcuts['toggle_orbit'])
            self.jump_action.setShortcut(keys.shortcuts['jump_to_point'])
            self.sidebar.apply_settings(keys)
        self.set_download_provider(keys.download_settings['point_cloud_method'])
        if self.satellite is not None:
            self.satellite.cache.max_tile_distances = keys.satellite_cache_tile_distances
            self.satellite.prune_cache()

    def active_project_folder(self):
        if len(self.tile_directories) == 1 and self.tile_directories[0].is_dir():
            return self.tile_directories[0]
        if self.directory is not None and self.directory.is_dir():
            return self.directory
        return None

    def choose_settings(self, _checked=False, *, initial_group=None):
        if self.settings_dialog is None:
            project_folder = self.active_project_folder()
            if project_folder is not None and (project_folder / 'settings.yaml').resolve() != SETTINGS_PATH.resolve():
                try:
                    ensure_folder_settings(project_folder, SETTINGS_PATH)
                except OSError:
                    pass
            self.settings_dialog = SettingsDialog(
                SETTINGS_PATH,
                project_folder=project_folder,
                shortcut_validator=ViewerSettings.validate_shortcuts,
                aws_credentials_factory=AwsCredentialsPanel,
                initial_group=initial_group,
                parent=self,
            )
            self.settings_dialog.settings_applied.connect(self.reload_settings)
            self.settings_dialog.finished.connect(self.settings_closed)
        elif initial_group is not None:
            self.settings_dialog.select_group(initial_group)
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def settings_closed(self):
        self.settings_dialog = None

    def reload_settings(self):
        project_folder = self.active_project_folder()
        try:
            content, source = load_folder_settings(SETTINGS_PATH, project_folder)
            new_keys = ViewerSettings(SETTINGS_PATH, content, source=source)
        except (OSError, ValueError) as error:
            self.show_error_dialog('Could not apply settings', str(error))
            return

        old_keys = self.viewport.keys
        palette_changed = new_keys.palette != old_keys.palette
        mesh_changed = new_keys.mesh_settings != old_keys.mesh_settings
        sinkhole_changed = new_keys.sinkhole_settings != old_keys.sinkhole_settings

        self.apply_settings(new_keys)
        if self.satellite is not None:
            self.satellite.reload_options()

        view = self.viewport
        if view.renderer is not None and (mesh_changed or sinkhole_changed or palette_changed):
            view.makeCurrent()
            renderers = [view.renderer, *view.neighbor_renderers.values()]
            if mesh_changed:
                for renderer in renderers:
                    renderer.clear_mesh()
            if sinkhole_changed or palette_changed:
                for renderer in renderers:
                    renderer.clear_dem()
            view.doneCurrent()

        if mesh_changed:
            for path, tile in view.tiles.items():
                tile.pop('mesh', None)
                tile.pop('mesh_vertices', None)
                tile.pop('mesh_upload_failed', None)
                payload = view.tile_payload(path)
                if payload is not None:
                    self.load_cached_mesh(path, payload['vertices'])

        if sinkhole_changed:
            for path, tile in view.tiles.items():
                tile.pop('dem', None)
                tile.pop('dem_vertices', None)
                tile.pop('dem_upload_failed', None)
                payload = view.tile_payload(path)
                if payload is not None:
                    self.load_cached_dem(path, payload['vertices'])

        if self.sidebar is not None:
            self.update_mesh_panel()
            self.update_dem_panel()
        view.update()

    def show_error_dialog(self, title, message):
        dialog = QMessageBox(QMessageBox.Icon.Critical, title, message, QMessageBox.StandardButton.Ok, self)
        dialog.setEscapeButton(QMessageBox.StandardButton.Ok)
        dialog.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        dialog.exec()

    def open_folder(self, folder):
        nav = self.navigation_downloads
        dialog = self.download_dialog
        if (self.loading or self.mesh_job is not None or self.dem_job is not None
                or nav.phase in ('download', 'catalog')
                or (dialog is not None and dialog.operation is not None)):
            self.statusBar().showMessage('Wait for the current operation to finish before opening a folder.', 6000)
            return
        try:
            folder = folder.expanduser().resolve(strict=True)
            if not folder.is_dir():
                raise NotADirectoryError(str(folder))
            ensure_folder_settings(folder, SETTINGS_PATH)
            content, source = load_folder_settings(SETTINGS_PATH, folder)
            new_keys = ViewerSettings(SETTINGS_PATH, content, source=source)
            cache = folder_cache(folder)
            cache.mkdir(parents=True, exist_ok=True)
        except (OSError, RuntimeError, ValueError) as error:
            self.show_error_dialog('Could not open folder', str(error))
            return
        self.cancel_point_jump()
        self.reset_view_picks()
        if self.click_future is not None:
            self.click_future.cancel()
        self.click_id = self.click_request = self.click_future = self.details_pending = self.details_request = None
        self.neighbor_job = None
        self.prepared_neighbors.clear()
        nav.stop()
        nav.phase = None
        nav.scene = nav.request_scene = None
        nav.previous = nav.last_lookup = None
        nav.ignored.clear()
        for worker in (self.neighbor_loader, self.details_loader):
            worker.stop()
        for worker in (self.loader, self.catalog_loader, self.neighbor_loader, self.details_loader,
                       self.mesh_loader, self.mesh_prepare, self.dem_loader, self.dem_prepare,
                       nav.worker, nav.catalog, nav.local):
            worker.cache_dir = cache
            worker.closing = False
        if self.settings_dialog is not None:
            self.settings_dialog.close()
        self.viewport.clear_scene()
        self.apply_settings(new_keys)
        if self.satellite is not None:
            self.satellite.reload_options()
        self.sidebar.overview.set_tiles(self.viewport.tiles)
        self.sidebar.show_selection()
        self.clear_scene_readouts()
        self.update_mesh_panel()
        self.update_dem_panel()
        self.tile_directories = (folder,)
        self.directory = folder
        self.cave_surveys = []
        self.viewport.clear_cave_geometry()
        if self.sidebar is not None:
            self.sidebar.overview.set_cave_segments(None)
        self._update_cave_sidebar()
        if dialog is not None:
            dialog.directory.setText(str(folder))
            dialog.paths = []
            dialog.clear_results()
            dialog.show_status('')
        self.open_local_catalog()

    def choose_download(self):
        if self.download_dialog is None:
            self.download_dialog = DownloadDialog(self)
            if self.georef is not None:
                self.download_dialog.fill_center()
        self.download_dialog.show()
        self.download_dialog.raise_()
        self.download_dialog.activateWindow()

    def set_download_provider(self, method):
        if method == self.download_provider:
            return
        self.download_provider = method
        if self.download_dialog is not None:
            self.download_dialog.set_method(method)
        if self.navigation_downloads is not None:
            self.navigation_downloads.last_lookup = None
            self.navigation_downloads.ignored.clear()

    def open_files(self, paths):
        paths = list(dict.fromkeys(paths))
        if self.loading or not paths:
            return
        if len(paths) == 1:
            self.open_file(paths[0])
            return
        self.pending_jump_lonlat = None
        self.loading = True
        self.open_action.setEnabled(False)
        self.load_progress(f'Reading bounds for {len(paths)} tiles…')
        self.catalog_loader.load(paths[0], catalog=paths)

    def open_local_catalog(self):
        self.pending_jump_lonlat = None
        self.opening_local_catalog = True
        self.loading = True
        self.open_action.setEnabled(False)
        self.load_progress('Finding cached point clouds…')
        self.catalog_loader.load(local_search={
            'directories': list(map(str, self.tile_directories)),
            'include_remembered': False,
        })
        self.load_project_cave_surveys()

    def catalog_ready(self, payload):
        entries = list({entry['path']: entry for entry in payload['tiles']}.values())
        if self.opening_local_catalog:
            self.opening_local_catalog = False
            self.pending_catalog = startup_scene(entries)
            self.startup_crs_skipped = len(entries) - len(self.pending_catalog)
            if self.pending_catalog:
                self.begin_open(Path(self.pending_catalog[0]['path']))
            else:
                self.loading = False
                self.open_action.setEnabled(True)
                self.progress.hide()
                self.update_tile_status()
                self.statusBar().showMessage(f'No LAS/LAZ files in {self.tile_directories[0]}. Open or download a point cloud.')
            return
        if not entries:
            self.load_failed(payload['errors'][0] if payload['errors'] else 'No readable point clouds.')
            return
        anchor = entries[0]
        signature = crs_signature(anchor['srs'])
        compatible = [entry for entry in entries
                      if crs_signature(entry['srs']) == signature]
        self.pending_catalog = compatible
        skipped = len(entries) - len(compatible)
        if skipped or payload['errors']:
            self.show_toast(f'Skipped {skipped} with a different CRS and {len(payload["errors"])} unreadable tiles.')
        self.begin_open(Path(anchor['path']))

    def open_file(self, path):
        if is_any_cave_survey_path(path):
            self.add_cave_survey(path, copy_to_project=False, fit=True)
            return
        if self.loading:
            return
        try:
            path = point_cloud_path(path)
        except (OSError, ValueError) as error:
            self.load_failed(str(error))
            return
        self.pending_catalog = None
        self.pending_jump_lonlat = None
        self.begin_open(path)

    def begin_open(self, path):
        self.directory = path.parent
        self.loading = True
        self.open_action.setEnabled(False)
        self.load_progress(f'Opening {path.name}…')
        self.loader.load(path)

    def load_progress(self, message):
        if self.sidebar is not None:
            self.statusBar().showMessage(message)
            self.progress.show()

    def unpack_tile(self, payload):
        vertices = Path(payload['vertices'])
        with np.load(vertices.with_suffix('.npz'), allow_pickle=False) as index:
            payload['blocks'] = Blocks(index['offsets'], index['low'], index['high'])
        payload['vertices'] = vertices
        if self.sidebar is not None:
            map_source_rows(payload)
        return payload

    def prepared(self, payload):
        try:
            self.unpack_tile(payload)
        except (OSError, KeyError, ValueError) as error:
            self.load_failed(str(error))
            return
        self.load_progress('Uploading points to the GPU…')
        self.viewport.schedule_tile(payload)

    def load_failed(self, message):
        self.pending_catalog = None
        self.pending_jump_lonlat = None
        self.opening_local_catalog = False
        self.startup_crs_skipped = 0
        self.loading = False
        self.open_action.setEnabled(True)
        self.progress.hide()
        print(f'YALE: {message}', file=sys.stderr, flush=True)
        if self.sidebar is not None:
            self.statusBar().showMessage(message)
        else:
            QApplication.instance().exit(1)

    def show_tile(self, payload, counts):
        jump_lonlat, self.pending_jump_lonlat = self.pending_jump_lonlat, None
        info = payload['info']
        if self.georef is not None:
            self.georef.close()
        self.georef = TileCoordinates(info, payload['srs'])
        self.scene_crs = crs_signature(payload['srs'])
        payload['picker'] = PointPicker(payload['vertices'], info, payload['blocks'], np.flatnonzero(counts),
                                        center_scan=self.center_scan)
        catalog, self.pending_catalog = self.pending_catalog or [payload], None
        self.remember_tile_directories(Path(entry['path']) for entry in catalog)
        self.viewport.set_tiles(catalog)
        tile = self.viewport.tiles[payload['path']]
        tile['class_counts'] = counts
        tile['classified_vertices'] = payload['vertices']
        self.sidebar.overview.set_tiles(self.viewport.tiles)
        if self.neighbor_job is not None:
            self.neighbor_loader.terminate()
        self.reset_view_picks()
        self.cancel_point_jump()
        if self.click_future is not None:
            self.click_future.cancel()
        self.click_id = self.click_request = self.click_future = self.details_pending = None
        self.sidebar.show_selection()
        self.sidebar.set_classes(counts)
        if self.mesh_job is not None:
            self.mesh_prepare.terminate()
            self.mesh_loader.terminate()
        if self.dem_job is not None:
            self.dem_prepare.terminate()
            self.dem_loader.terminate()
        self.load_cached_mesh(payload['path'], payload['vertices'])
        self.load_cached_dem(payload['path'], payload['vertices'])
        self.update_mesh_panel()
        self.update_dem_panel()
        self.update_tile_status()
        if self.cave_surveys:
            self.sync_caves_to_scene(fit_path=None)
        if self.startup_crs_skipped:
            self.show_toast(f'{self.startup_crs_skipped:,} cached tiles use another CRS. Open them separately.')
            self.startup_crs_skipped = 0
        self.loading = False
        self.open_action.setEnabled(True)
        self.progress.hide()
        self.viewport.setFocus()
        self.pick_timer.start()
        self.fps_timer.start()
        self.update_fps()
        self.refresh_view()
        if jump_lonlat is not None and self.georef.transform is not None:
            xy = self.georef.local_xy(*jump_lonlat)
            if xy is not None:
                self.jump_to_xy(xy)

    def open_downloaded_tiles(self, entries, errors, jump_lonlat=None):
        entries = list({entry['path']: entry for entry in entries}.values())
        if not entries:
            message = errors[0] if errors else 'Downloaded tiles could not be opened.'
            self.statusBar().showMessage(f'{message} See terminal for details.', 7000)
            self.show_toast('Downloaded tiles could not be opened.')
            return
        anchor = entries[0]
        signature = crs_signature(anchor['srs'])
        compatible = [entry for entry in entries if crs_signature(entry['srs']) == signature]
        self.pending_catalog = compatible
        self.pending_jump_lonlat = jump_lonlat
        skipped = len(entries) - len(compatible)
        if skipped or errors:
            self.show_toast(f'Skipped {skipped} with a different CRS and {len(errors)} unreadable tiles.')
        self.begin_open(Path(anchor['path']))

    def remember_tile_directories(self, paths):
        directories = {path.parent for path in paths}
        if directories:
            try:
                remember_directories(self.loader.cache_dir, directories)
            except (OSError, sqlite3.Error) as error:
                log_download_errors('local tile index', [str(error)])

    def append_local_tiles(self, entries, errors):
        view = self.viewport
        available = [entry for entry in entries if crs_signature(entry['srs']) == self.scene_crs]
        new = [entry for entry in available if entry['path'] not in view.tiles]
        if new:
            for entry in new:
                view.add_tile(entry, self.georef.origin)
            view.update_scene_bounds()
            self.sidebar.overview.set_tiles(view.tiles)
            self.update_tile_status()
            view.change_view()
        notices = []
        skipped = len(entries) - len(available)
        if skipped:
            notices.append(f'{skipped:,} saved with a different CRS. Open separately.')
        if errors:
            notices.append(f'{len(errors):,} failed. See terminal for details.')
        if notices:
            self.statusBar().showMessage(' '.join(notices), 7000)
        elif not new:
            self.update_tile_status()

    def load_next_neighbor(self):
        view = self.viewport
        if self.loading or self.neighbor_job is not None or not view.tiles:
            return
        paths = view.wanted_tiles
        if self.jump_waiting is not None:
            paths = (self.jump_waiting[0], *paths)
        for path in paths:
            if view.tile_payload(path) is None and path not in view.failed_tiles:
                prepared = self.cached_neighbor(path)
                if prepared is not None:
                    try:
                        self.install_neighbor(path, prepared)
                    except (OSError, KeyError, ValueError):
                        self.prepared_neighbors.pop(path, None)
                    else:
                        continue
                self.neighbor_job = view.tiles, path
                self.statusBar().showMessage(f'Loading nearby tile {Path(path).name}…')
                self.neighbor_loader.load(path)
                return

    def cached_neighbor(self, path):
        payload = self.prepared_neighbors.get(path)
        if payload is None:
            return None
        try:
            if Path(payload['vertices']).is_file() and source_version(Path(path)) == payload['source_version']:
                loaded = self.unpack_tile(payload.copy())
                self.prepared_neighbors.move_to_end(path)
                return loaded
        except (OSError, KeyError, ValueError):
            pass
        del self.prepared_neighbors[path]
        return None

    def install_neighbor(self, path, payload):
        view = self.viewport
        jumping = self.jump_waiting is not None and path == self.jump_waiting[0]
        if jumping:
            _, xy = self.jump_waiting
            picker = PointPicker(payload['vertices'], payload['info'], payload['blocks'], ())
            self.jump_waiting = None
            self.start_jump(path, xy, picker)
        if path in view.wanted_tiles:
            self.load_cached_mesh(path, payload['vertices'])
            self.load_cached_dem(path, payload['vertices'])
            view.neighbors[path] = payload
            if path == self.mesh_target() and self.mesh_job is None:
                self.update_mesh_panel()
            if path == self.mesh_target() and self.dem_job is None:
                self.update_dem_panel()
            view.update()

    def neighbor_ready(self, payload):
        (scene, path), self.neighbor_job = self.neighbor_job, None
        view = self.viewport
        jumping = self.jump_waiting is not None and path == self.jump_waiting[0]
        if scene is view.tiles and path in view.tiles and (path in view.wanted_tiles or jumping):
            try:
                descriptor = payload.copy()
                self.unpack_tile(payload)
                self.install_neighbor(path, payload)
                # Keep only the worker's file paths and header metadata on eviction.
                self.prepared_neighbors[path] = descriptor
                self.prepared_neighbors.move_to_end(path)
                if len(self.prepared_neighbors) > 16:
                    self.prepared_neighbors.popitem(last=False)
            except (OSError, KeyError, ValueError) as error:
                self.neighbor_failed(path, str(error))
        if scene is view.tiles and path in view.tiles and path not in view.failed_tiles:
            self.update_tile_status()
        self.load_next_neighbor()

    def neighbor_load_failed(self, message):
        (scene, path), self.neighbor_job = self.neighbor_job, None
        if scene is self.viewport.tiles and path in scene:
            self.neighbor_failed(path, message)
        self.load_next_neighbor()

    def neighbor_failed(self, path, message):
        self.viewport.failed_tiles.add(path)
        if self.jump_waiting is not None and path == self.jump_waiting[0]:
            self.jump_waiting = None
            self.show_toast(f'Could not open {Path(path).name}.')
        self.statusBar().showMessage(f'{Path(path).name}: {message}')

    def update_resident_tiles(self):
        view = self.viewport
        aggregate = np.zeros(256, dtype=np.int64)
        for payload in view.resident_tiles():
            path = payload['path']
            renderer = view.renderer if payload is view.tile else view.neighbor_renderers[path]
            aggregate += renderer.class_counts
            if 'picker' not in payload:
                payload['picker'] = PointPicker(payload['vertices'], payload['info'], payload['blocks'],
                                                np.flatnonzero(renderer.class_counts),
                                                center_scan=self.center_scan)
        self.sidebar.set_classes(aggregate, reset=False)
        self.refresh_overview()

    def load_cached_mesh(self, path, vertices):
        tile = self.viewport.tiles[path]
        if tile.get('mesh_vertices') != vertices:
            tile.pop('mesh_upload_failed', None)
        faces = mesh_path(vertices, self.viewport.keys.mesh_settings)
        cached = cached_mesh(faces)
        if cached is None:
            tile.pop('mesh', None)
            tile.pop('mesh_vertices', None)
            return None
        count, offsets, low, high = cached
        tile['mesh'] = faces, count, Blocks(offsets, low, high)
        tile['mesh_vertices'] = vertices
        return count

    def load_cached_dem(self, path, vertices):
        tile = self.viewport.tiles[path]
        if tile.get('dem_vertices') != vertices:
            tile.pop('dem_upload_failed', None)
        target = dem_path(vertices, self.viewport.keys.sinkhole_settings)
        cached = cached_dem(target)
        if cached is None:
            tile.pop('dem', None)
            tile.pop('dem_vertices', None)
            return None
        sinkhole_count, triangle_count = cached
        tile['dem'] = target, sinkhole_count, triangle_count
        tile['dem_vertices'] = vertices
        return sinkhole_count, triangle_count

    def show_tile_menu(self, paths, position):
        view = self.viewport
        paths = [path for path in paths if path in view.tiles]
        if not paths:
            return
        menu = QMenu(view)
        menu.setToolTipsVisible(True)
        if len(paths) == 1:
            path, = paths
            heading = menu.addAction(Path(path).name.replace('&', '&&'))
            heading.setEnabled(False)
            menu.addSeparator()
            self.populate_tile_menu(menu, path)
        else:
            for path in paths:
                submenu = menu.addMenu(Path(path).name.replace('&', '&&'))
                submenu.menuAction().setToolTip(path)
                self.populate_tile_menu(submenu, path)
        menu.exec(position)
        menu.deleteLater()

    def populate_tile_menu(self, menu, path):
        view = self.viewport
        menu.addAction('Copy filename', lambda: self.copy_tile_text(Path(path).name, 'Copied filename'))
        menu.addAction('Copy full file path', lambda: self.copy_tile_text(path, 'Copied full file path'))
        lonlat = self.georef.lonlat(view.tiles[path]['shift'])
        if lonlat is None:
            menu.addAction('Copy center (WGS 84 unavailable)').setEnabled(False)
        else:
            lon, lat = lonlat
            center = f'{lat:.7f}, {lon:.7f}'
            menu.addAction(f'Copy center ({center})', lambda: self.copy_tile_text(center, f'Copied "{center}"'))
        menu.addAction('Jump to tile', lambda: self.jump_to_tile(path))
        menu.addSeparator()
        payload = view.tile_payload(path)
        try:
            vertices = (payload['vertices'] if payload is not None else
                        spatial_path(packed_path(Path(path), self.loader.cache_dir.resolve())))
            count = self.load_cached_mesh(path, vertices)
            dem_cached = self.load_cached_dem(path, vertices)
        except OSError:
            count = None
            dem_cached = None
        if count is None:
            build = menu.addAction('Build triangulation')
            build.setEnabled(self.mesh_job is None and not self.loading)
            build.triggered.connect(lambda checked: self.build_tile_mesh(path))
        else:
            ready = menu.addAction(f'Triangulation ready · {count:,} triangles' if count
                                   else 'No triangles passed the gap filters')
            ready.setEnabled(False)
        if dem_cached is None:
            build_dem = menu.addAction('Build DEM')
            build_dem.setEnabled(self.dem_job is None and not self.loading)
            build_dem.triggered.connect(lambda checked: self.build_tile_dem(path))
        else:
            sinkhole_count, tri_count = dem_cached
            ready_dem = menu.addAction(
                f'DEM ready · {sinkhole_count:,} sinkholes' if tri_count else 'DEM has no triangles'
            )
            ready_dem.setEnabled(False)
        has_hs = view.keys.hillshade_folder is not None
        has_sh = view.keys.sinkholes_folder is not None
        export_noun = ('hillshade && sinkholes' if (has_hs and has_sh)
                       else ('sinkholes' if has_sh else 'hillshade'))
        build_hs = menu.addAction(f'Build {export_noun}')
        build_hs.setEnabled(self.dem_job is None and not self.loading and (has_hs or has_sh))
        if not (has_hs or has_sh):
            build_hs.setToolTip('Set hillshade_folder or sinkholes_folder in File → Settings to export.')
        build_hs.triggered.connect(lambda checked: self.build_tile_hillshade(path))
        menu.addSeparator()
        menu.addAction('Close tile', lambda: self.close_tile(path)).setEnabled(not self.loading)

    def copy_tile_text(self, text, message):
        QApplication.clipboard().setText(text)
        self.show_toast(message)

    def jump_to_tile(self, path):
        view = self.viewport
        if path in view.tiles:
            self.cancel_point_jump()
            self.reset_view_picks()
            view.failed_tiles.discard(path)
            view.fit_tile(path, top=True)
            view.setFocus()
            view.change_view()

    def close_tile(self, path):
        view = self.viewport
        if self.loading or path not in view.tiles:
            return
        self.cancel_point_jump()
        self.reset_view_picks()
        view.camera.center_point = None
        view.orbit_pivot = None
        view.remove_tile(path)
        if view.selected_path == path or not view.tiles:
            if self.click_future is not None:
                self.click_future.cancel()
            self.click_id = self.click_request = self.click_future = self.details_pending = None
            view.selected_vertex = view.selected_path = None
            self.sidebar.show_selection()
        if self.neighbor_job is not None and self.neighbor_job[1] == path:
            self.neighbor_loader.terminate()
        if self.mesh_job is not None and self.mesh_job[1] == path:
            self.mesh_prepare.terminate()
            self.mesh_loader.terminate()
        if self.dem_job is not None and self.dem_job[1] == path:
            self.dem_prepare.terminate()
            self.dem_loader.terminate()
        self.sidebar.overview.set_tiles(view.tiles)
        self.update_tile_status()
        self.update_mesh_panel()
        self.update_dem_panel()
        if view.tiles:
            view.change_view()
        else:
            self.clear_scene_readouts()
        view.setFocus()

    def clear_scene_readouts(self):
        self.pick_timer.stop()
        self.fps_timer.stop()
        if self.georef is not None:
            self.georef.close()
        self.georef = self.scene_crs = None
        self.sidebar.set_classes(np.zeros(256, dtype=np.int64))
        for value in self.sidebar.coordinate_values:
            value.setText('—')
        self.update_fps()

    def update_tile_status(self):
        tiles = self.viewport.tiles
        title, status = 'YALE', 'Open a point cloud.'
        if len(tiles) == 1:
            info = next(iter(tiles.values()))['info']
            status = f'{info["count"]:,} points'
            title = f'YALE — {info["name"]} — {status}'
        elif tiles:
            title, status = f'YALE — {len(tiles)} tiles', f'{len(tiles)} tiles opened'
        self.setWindowTitle(title)
        self.statusBar().showMessage(status)

    def mesh_target(self):
        return next(iter(self.viewport.wanted_tiles), None)

    def update_mesh_panel(self):
        view = self.viewport
        job = self.mesh_job
        busy = job is not None
        path = self.mesh_target()
        self.mesh_panel_path = path
        tile = view.tiles.get(path, {})
        mesh = tile.get('mesh')
        count = mesh[1] if mesh is not None else None
        button = self.sidebar.build_mesh_button
        enabled = path is not None and not busy and count != 0
        label = 'Build triangulation'
        status = ''
        if busy:
            label = 'Building triangulation…'
            status = 'Preparing tile…'
        elif count:
            label = 'Show points' if view.show_faces else 'Show faces'
            status = f'{count:,} triangles ready'
            if tile.get('mesh_upload_failed'):
                status += '\nMesh upload failed. See terminal for details.'
        elif count == 0:
            status = 'No triangles passed the gap filters.'
        elif not view.tiles:
            status = 'Open a point cloud to build a triangulation.'
        elif path is None:
            status = 'Move closer to a tile or choose one in Tile overview.'
        if not busy and path is not None:
            mode = 'Faces enabled' if view.show_faces else 'Points enabled'
            if view.show_faces and count is None:
                mode += ' · Showing points until this tile has a mesh'
            status = f'{status}\n{mode}' if status else mode
        button.setText(label)
        button.setEnabled(enabled)
        if enabled:
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            button.unsetCursor()
        self.sidebar.show_mesh_status(status)
        display_path = job[1] if busy else path
        show_name = busy or (path is not None and len(view.tiles) > 1)
        self.sidebar.mesh_tile.setVisible(show_name)
        if show_name:
            self.sidebar.mesh_tile.set_full_text(Path(display_path).name)
        self.sidebar.mesh_cores.setEnabled(not busy)
        self.sidebar.mesh_progress.setVisible(busy)
        if busy:
            self.sidebar.mesh_progress.setRange(0, 0)

    def update_mesh_progress(self, done, total):
        if (self.mesh_job is not None and self.mesh_job[0] is self.viewport.tiles and
                self.mesh_job[1] in self.viewport.tiles):
            if done < total - 1:
                self.sidebar.show_mesh_status(f'{done:,} / {total - 1:,} blocks')
                self.sidebar.mesh_progress.setRange(0, total - 1)
                self.sidebar.mesh_progress.setValue(done)
            else:
                self.sidebar.show_mesh_status('Connecting steep faces…')
                self.sidebar.mesh_progress.setRange(0, 0)

    def build_triangulation(self):
        view = self.viewport
        path = self.mesh_target()
        if path is not None:
            if view.tiles[path].get('mesh') is not None:
                self.toggle_faces()
            else:
                self.build_tile_mesh(path)

    def build_tile_mesh(self, path):
        view = self.viewport
        if self.mesh_job is not None or self.loading or path not in view.tiles:
            return
        self.mesh_job = view.tiles, path, None
        self.update_mesh_panel()
        payload = view.tile_payload(path)
        if payload is None:
            self.mesh_prepare.load(path)
        else:
            self.start_mesh_worker(payload)

    def start_mesh_worker(self, payload):
        scene, path, _ = self.mesh_job
        view = self.viewport
        if scene is not view.tiles or path not in scene or path != payload['path']:
            self.mesh_job = None
            self.update_mesh_panel()
            return
        vertices = Path(payload['vertices'])
        self.mesh_job = scene, path, vertices
        self.sidebar.show_mesh_status('Starting mesh worker…')
        self.mesh_loader.run_worker(sys.executable, [
            '-m', 'yale.triangulation', str(vertices),
            json.dumps(payload['info']), json.dumps(view.keys.mesh_settings),
            '--workers', str(self.sidebar.mesh_cores.value()),
        ])

    def mesh_ready(self, _payload):
        job, self.mesh_job = self.mesh_job, None
        view = self.viewport
        error = None
        if job is not None and job[0] is view.tiles and job[1] in view.tiles:
            _, path, vertices = job
            tile = view.tile_payload(path)
            if tile is None or tile['vertices'] == vertices:
                if self.load_cached_mesh(path, vertices) is None:
                    error = 'The triangulation cache could not be read.'
                view.update()
        self.update_mesh_panel()
        if error is not None:
            self.sidebar.show_mesh_status(error)

    def mesh_failed(self, message):
        job, self.mesh_job = self.mesh_job, None
        self.update_mesh_panel()
        if job is not None and job[0] is self.viewport.tiles and job[1] in self.viewport.tiles:
            name = Path(job[1]).name
            self.sidebar.show_mesh_status(f'{name}: {message}')
            self.show_toast(f'Could not build the triangulation for {name}.')

    def mesh_upload_failed(self, path, message):
        name = Path(path).name
        print(f'YALE mesh upload ({name}): {message}', file=sys.stderr, flush=True)
        if self.mesh_job is None and path == self.mesh_target():
            self.update_mesh_panel()
        self.statusBar().showMessage('Mesh upload failed. See terminal for details.', 5000)
        self.show_toast(f'Could not display the triangulation for {name}.')

    def satellite_upload_failed(self, path, message):
        self.satellite.failed.add(path)
        self.statusBar().showMessage(message, 7000)

    def toggle_faces(self):
        view = self.viewport
        view.set_faces(not view.show_faces)
        if self.mesh_job is None:
            self.update_mesh_panel()
        if self.dem_job is None:
            self.update_dem_panel()

    def update_dem_panel(self):
        view = self.viewport
        job = self.dem_job
        busy = job is not None
        path = self.mesh_target()
        self.dem_panel_path = path
        tile = view.tiles.get(path, {})
        dem_info = tile.get('dem')
        sinkhole_count = dem_info[1] if dem_info is not None else None
        tri_count = dem_info[2] if dem_info is not None else None
        job_kind = job[3] if busy else None
        button = self.sidebar.build_dem_button
        hs_button = self.sidebar.build_hillshade_button
        enabled = path is not None and not busy and tri_count != 0
        hs_folder = view.keys.hillshade_folder
        sh_folder = view.keys.sinkholes_folder
        hs_enabled = path is not None and not busy and (hs_folder is not None or sh_folder is not None)
        export_noun = ('hillshade && sinkholes' if (hs_folder is not None and sh_folder is not None)
                       else ('sinkholes' if sh_folder is not None else 'hillshade'))
        build_dem_key = view.keys.label('build_dem')
        toggle_dem_key = view.keys.label('toggle_dem')
        build_hs_key = view.keys.label('build_hillshade')
        label = f'Build DEM ({build_dem_key})'
        hs_label = f'Build {export_noun} ({build_hs_key})'
        status = ''
        if busy:
            if job_kind == 'hillshade':
                hs_label = f'Building {export_noun}…'
            else:
                label = 'Building DEM…'
            status = 'Preparing tile…'
        elif tri_count:
            label = f'Show points ({toggle_dem_key})' if view.show_dem else f'Show DEM ({toggle_dem_key})'
            noun = 'sinkhole' if sinkhole_count == 1 else 'sinkholes'
            status = f'{sinkhole_count:,} {noun} · {tri_count:,} triangles ready'
            if tile.get('dem_upload_failed'):
                status += '\nDEM upload failed. See terminal for details.'
        elif tri_count == 0:
            status = 'No DEM triangles could be built for the selected classifications.'
        elif not view.tiles:
            status = 'Open a point cloud to extract sinkholes.'
        elif path is None:
            status = 'Move closer to a tile or choose one in Tile overview.'
        if not busy and path is not None:
            mode = 'DEM enabled' if view.show_dem else ('Faces enabled' if view.show_faces else 'Points enabled')
            if view.show_dem and tri_count is None:
                mode += ' · Showing points until this tile has a DEM'
            status = f'{status}\n{mode}' if status else mode
        button.setText(label)
        button.setEnabled(enabled)
        if enabled:
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            button.unsetCursor()
        hs_button.setText(hs_label)
        hs_button.setEnabled(hs_enabled)
        tooltip_parts = []
        if hs_folder is not None:
            tooltip_parts.append(f'Hillshade GeoTIFF → {hs_folder}')
        if sh_folder is not None:
            tooltip_parts.append(f'Sinkhole GeoJSON → {sh_folder}')
        hs_button.setToolTip(
            '\n'.join(tooltip_parts)
            if tooltip_parts else 'Set hillshade_folder or sinkholes_folder in File → Settings to export.'
        )
        if hs_enabled:
            hs_button.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            hs_button.unsetCursor()
        self.sidebar.show_dem_status(status)
        display_path = job[1] if busy else path
        show_name = busy or (path is not None and len(view.tiles) > 1)
        self.sidebar.dem_tile.setVisible(show_name)
        if show_name:
            self.sidebar.dem_tile.set_full_text(Path(display_path).name)
        self.sidebar.dem_progress.setVisible(busy)
        if busy:
            self.sidebar.dem_progress.setRange(0, 0)

    def update_dem_progress(self, done, total):
        if (self.dem_job is not None and self.dem_job[0] is self.viewport.tiles and
                self.dem_job[1] in self.viewport.tiles):
            if total:
                self.sidebar.dem_progress.setRange(0, total)
                self.sidebar.dem_progress.setValue(done)
            else:
                self.sidebar.dem_progress.setRange(0, 0)

    def build_dem_or_toggle(self):
        view = self.viewport
        path = self.mesh_target()
        if path is not None:
            if view.tiles[path].get('dem') is not None:
                self.toggle_dem()
            else:
                self.build_tile_dem(path)

    def build_dem_for_current(self):
        view = self.viewport
        path = self.mesh_target()
        if path is not None and view.tiles[path].get('dem') is None:
            self.build_tile_dem(path)

    def build_hillshade(self):
        path = self.mesh_target()
        if path is not None:
            self.build_tile_hillshade(path)

    def build_tile_dem(self, path, *, kind='dem'):
        view = self.viewport
        if self.dem_job is not None or self.loading or path not in view.tiles:
            return
        if (kind == 'hillshade' and view.keys.hillshade_folder is None
                and view.keys.sinkholes_folder is None):
            self.show_toast('Set hillshade_folder or sinkholes_folder in File → Settings to export.')
            return
        self.dem_job = view.tiles, path, None, kind
        self.update_dem_panel()
        payload = view.tile_payload(path)
        if payload is None:
            self.dem_prepare.load(path)
        else:
            self.start_dem_worker(payload)

    def build_tile_hillshade(self, path):
        self.build_tile_dem(path, kind='hillshade')

    def start_dem_worker(self, payload):
        scene, path, _, kind = self.dem_job
        view = self.viewport
        if scene is not view.tiles or path not in scene or path != payload['path']:
            self.dem_job = None
            self.update_dem_panel()
            return
        vertices = Path(payload['vertices'])
        self.dem_job = scene, path, vertices, kind
        self.sidebar.show_dem_status('Starting export worker…' if kind == 'hillshade' else 'Starting DEM worker…')
        worker_args = [
            '-m', 'yale.sinkholes', str(vertices),
            json.dumps(payload['info']), json.dumps(view.keys.sinkhole_settings),
        ]
        needs_meta = False
        if view.keys.dem_folder is not None:
            worker_args.extend(['--dem-folder', str(view.keys.dem_folder)])
            needs_meta = True
        if kind == 'hillshade':
            if view.keys.hillshade_folder is not None:
                worker_args.extend(['--hillshade-folder', str(view.keys.hillshade_folder)])
                needs_meta = True
            if view.keys.sinkholes_folder is not None:
                worker_args.extend(['--sinkholes-folder', str(view.keys.sinkholes_folder)])
                needs_meta = True
            if view.keys.qgis_settings.get('project_file'):
                worker_args.extend(['--qgis', json.dumps(view.keys.qgis_settings)])
        if needs_meta:
            worker_args.extend(['--tile-name', Path(path).stem])
            if payload.get('srs'):
                worker_args.extend(['--srs', json.dumps(payload['srs'])])
        self.dem_loader.run_worker(sys.executable, worker_args)

    def dem_ready(self, payload):
        job, self.dem_job = self.dem_job, None
        view = self.viewport
        error = None
        if job is not None and job[0] is view.tiles and job[1] in view.tiles:
            _, path, vertices, _ = job
            tile = view.tile_payload(path)
            if tile is None or tile['vertices'] == vertices:
                if self.load_cached_dem(path, vertices) is None:
                    error = 'The DEM cache could not be read.'
                view.update()
        self.update_dem_panel()
        if error is not None:
            self.sidebar.show_dem_status(error)
        elif isinstance(payload, dict) and (payload.get('hillshade') or payload.get('sinkholes_geojson')):
            saved = []
            if payload.get('hillshade'):
                saved.append(Path(payload['hillshade']).name)
            if payload.get('sinkholes_geojson'):
                saved.append(Path(payload['sinkholes_geojson']).name)
            summary = ' and '.join(saved)
            if payload.get('qgis_project'):
                proj_name = Path(payload['qgis_project']).name
                self.statusBar().showMessage(f'Saved {summary} and updated {proj_name}', 6000)
                self.show_toast(f'Saved {summary} → {proj_name}')
            else:
                self.statusBar().showMessage(f'Saved {summary}', 6000)
                self.show_toast(f'Saved {summary}')

    def dem_failed(self, message):
        job, self.dem_job = self.dem_job, None
        self.update_dem_panel()
        if job is not None and job[0] is self.viewport.tiles and job[1] in self.viewport.tiles:
            name = Path(job[1]).name
            kind = 'hillshade' if job[3] == 'hillshade' else 'DEM'
            self.sidebar.show_dem_status(f'{name}: {message}')
            self.show_toast(f'Could not build the {kind} for {name}.')

    def dem_upload_failed(self, path, message):
        name = Path(path).name
        print(f'YALE DEM upload ({name}): {message}', file=sys.stderr, flush=True)
        if self.dem_job is None and path == self.mesh_target():
            self.update_dem_panel()
        self.statusBar().showMessage('DEM upload failed. See terminal for details.', 5000)
        self.show_toast(f'Could not display the DEM for {name}.')

    def toggle_dem(self):
        view = self.viewport
        view.set_dem(not view.show_dem)
        if self.dem_job is None:
            self.update_dem_panel()
        if self.mesh_job is None:
            self.update_mesh_panel()

    def refresh_view(self):
        view = self.viewport
        if self.georef is None or view.camera is None:
            return
        if view.tiles:
            view.update_neighborhood()
            if self.mesh_job is None and self.mesh_panel_path != self.mesh_target():
                self.update_mesh_panel()
            if self.dem_job is None and self.dem_panel_path != self.mesh_target():
                self.update_dem_panel()
            self.refresh_overview()
            self.load_next_neighbor()
        self.show_coordinates()
        if view.tiles:
            self.navigation_downloads.observe()

    def refresh_overview(self):
        view = self.viewport
        in_view = tuple(path for path in view.drawn_tiles if path in view.wanted_tiles)
        radius = view.tile_edge if len(view.tiles) > 1 else None
        self.sidebar.overview.set_view(view.camera, view.view_matrix(), in_view, radius)

    def show_coordinates(self):
        view = self.viewport
        is_center = view.pointer is None
        point = view.camera.center_point if is_center else self.picked
        rows = coordinate_rows(view.camera, self.georef, point, is_center, view.camera.vantage())
        self.sidebar.show_coordinates(rows)

    def cancel_point_jump(self):
        self.jump_waiting = self.pending_jump_lonlat = None
        if self.jump_future is not None:
            self.jump_future.cancel()
            self.jump_future = None
        if self.navigation_downloads is not None:
            if self.navigation_downloads.phase not in ('download', 'catalog', 'prompt'):
                self.navigation_downloads.jump_target = None
            self.navigation_downloads.pending_jump = None

    def reset_view_picks(self):
        for future in (self.future, self.center_future):
            if future is not None:
                future.cancel()
        self.future = self.request = self.picked = self.hover_kind = None
        self.center_future = self.center_request = None

    def jump_to_point(self, text):
        self.cancel_point_jump()
        try:
            lon, lat = parse_wgs84(text)
        except ValueError as error:
            self.show_toast(str(error))
            return
        if self.georef is None:
            if self.navigation_downloads is None:
                self.show_toast('Open a point cloud before jumping.')
                return
            if self.loading:
                self.show_toast('Wait for the current tile to finish loading.')
                return
            self.navigation_downloads.lookup_jump(text.strip(), lon, lat, None, None)
            return
        if self.georef.transform is None:
            self.show_toast(self.georef.error or 'Tile has no usable horizontal CRS.')
            return
        xy = self.georef.local_xy(lon, lat)
        if xy is None:
            self.show_toast('Point is outside the point cloud.')
            return
        if self.jump_to_xy(xy):
            return
        if self.navigation_downloads is None or not self.scene_crs or not self.scene_crs[0]:
            self.show_toast('Point is outside the point cloud.')
            return
        distance_km = jump_distance_km(self.viewport.tiles, self.georef, lon, lat, xy)
        self.navigation_downloads.lookup_jump(text.strip(), lon, lat, xy, distance_km)

    def jump_to_xy(self, xy):
        view = self.viewport
        paths = [path for path, tile in view.tiles.items() if tile_contains_xy(tile, xy)]
        if not paths:
            return False

        path = min(paths, key=lambda path: np.linalg.norm(xy - view.tiles[path]['shift'][:2]))
        payload = view.tile_payload(path)
        if payload is not None:
            picker = payload.get('picker') or PointPicker(
                payload['vertices'], payload['info'], payload['blocks'], ())
            self.start_jump(path, xy, picker)
        else:
            self.jump_waiting = path, xy
            view.failed_tiles.discard(path)
            self.load_next_neighbor()
        return True

    def start_jump(self, path, xy, picker):
        view = self.viewport
        shift = view.tiles[path]['shift']
        scene = view.scene_picker()
        eye = view.camera.vantage().copy()
        size, matrix, hidden = view.pixel_size(), view.view_matrix(), view.hidden
        radius = view.pixel_radius(view.keys.navigation_center_radius, size)
        fallback_distance = max(float(np.linalg.norm(eye - view.camera.center)), 2 * view.camera.near)

        def find_destination():
            target = picker.nearest_xy(xy - shift[:2])
            center = scene.pick_center(matrix, size, hidden, eye, radius)
            distance = fallback_distance if center is None else float(np.linalg.norm(eye - center))
            return target + shift, distance

        self.jump_future = self.pick_worker.submit(find_destination)

    def update_jump(self):
        if self.jump_future is None or not self.jump_future.done():
            return
        target, distance = self.jump_future.result()
        self.jump_future = None
        view = self.viewport
        view.camera.jump_to(target, distance)
        view.orbit_pivot = None
        self.reset_view_picks()
        view.setFocus()
        view.change_view()

    def select_point(self, position):
        view = self.viewport
        if view.camera is None:
            return
        dpr = view.devicePixelRatioF()
        size = view.pixel_size()
        radius = view.pixel_radius(view.keys.selection_radius, size)
        pixel = (position.x() * dpr + .5, position.y() * dpr + .5)
        if self.cave_surveys and view.cave_visible:
            matrix = view.view_matrix()
            best_hit = None
            pick_radius = max(radius, 12.0)
            for entry in self.cave_surveys:
                if not entry['visible'] or entry.get('scene_xyz') is None:
                    continue
                hit_idx = pick_station(entry['scene_xyz'], matrix, size, pixel, radius=pick_radius)
                if hit_idx is not None:
                    best_hit = (entry, hit_idx)
                    break
            if best_hit is not None:
                self._show_cave_station_details(*best_hit)
                return
        view.selected_cave_xyz = None
        if self.georef is None or view.tile is None or view.hide_surface:
            view.update()
            return
        self.click_id = object()
        self.click_request = (view.scene_picker(), view.view_matrix(), size, pixel, view.hidden, radius)
        self.details_pending = None
        view.selected_vertex = view.selected_path = None
        view.update()
        self.sidebar.show_selection('Finding the nearest point…')
        self.update_selection()

    def _show_cave_station_details(self, entry, station_idx):
        survey = entry['survey']
        xyz = entry['scene_xyz'][station_idx]
        wgs84 = entry.get('wgs84')
        view = self.viewport
        view.selected_vertex = view.selected_path = None
        view.selected_cave_xyz = xyz
        view.update()
        name = survey.station_names[station_idx]
        fixed_tag = ' (Fixed)' if survey.station_fixed[station_idx] else ''
        svy_idx = int(survey.station_survey[station_idx])
        svy = survey.surveys[svy_idx] if 0 <= svy_idx < len(survey.surveys) else None
        native = survey.station_xyz_m[station_idx]
        elev_m = native[2]
        elev_ft = elev_m / FEET_TO_METERS
        coordinate = None
        if wgs84 is not None:
            lon, lat = wgs84[station_idx]
            coordinate = f'{lat:.7f}, {lon:.7f}'
        rows = [
            ('Station', f'{name}{fixed_tag}'),
            ('Cave', survey.name),
        ]
        if svy is not None:
            rows.append(('Survey', f'{svy.name} ({svy.date})' if svy.date else svy.name))
            if svy.team:
                rows.append(('Team', svy.team))
        if coordinate is not None:
            rows.append(('WGS 84', coordinate))
        rows.append(('Elevation', f'{elev_m:,.2f} m ({elev_ft:,.1f} ft)'))
        if survey.georeferenced:
            rows.append(('UTM E / N', f'{native[0]:,.2f} m, {native[1]:,.2f} m'))
        self.sidebar.show_selection(
            f'Cave station {name}{fixed_tag}', fields=rows, coordinate=coordinate, station=name,
        )

    def update_selection(self):
        view = self.viewport
        if self.click_future is not None and self.click_future.done():
            if self.click_future_id is self.click_id:
                hit = self.click_future.result()
                if (hit is None or hit[0]['path'] not in view.wanted_tiles or
                        (hit[0]['path'] not in view.drawn_faces and
                         hit[0]['picker'].points['classification'][hit[1]] in view.hidden)):
                    self.sidebar.show_selection(f'No visible point within {view.keys.selection_radius:g} px.')
                else:
                    tile, vertex = hit
                    view.selected_vertex = vertex
                    view.selected_path = tile['path']
                    view.update()
                    row = int(tile['source_rows'][vertex])
                    self.details_pending = self.click_id, tile, row
                    self.sidebar.show_selection('Reading the selected point…')
            self.click_future = None
        if self.click_future is None and self.click_request is not None:
            self.click_future_id = self.click_id
            scene, *args = self.click_request
            self.click_future = self.pick_worker.submit(scene.select, *args)
            self.click_request = None
        if self.details_request is None and self.details_pending is not None:
            click_id, tile, row = self.details_pending
            self.details_pending = None
            self.details_request = click_id, row
            self.details_loader.load(tile['path'], row, tile['source_version'])

    def show_point_details(self, payload):
        click_id, row = self.details_request
        self.details_request = None
        if click_id is not self.click_id:
            return
        fields = payload['fields']
        xyz = np.array([fields[axis] for axis in ('X', 'Y', 'Z')]) - self.georef.origin
        lonlat = self.georef.lonlat(xyz)
        coordinate = None
        if lonlat is not None:
            lon, lat = lonlat
            coordinate = f'{lat:.7f}, {lon:.7f}'
        code = fields['Classification']
        entries = [('Classification', class_label(code)),
                   ('Elevation', self.georef.elevation(xyz))]
        for name, value in fields.items():
            if name == 'Classification':
                continue
            entries.append((name, value))
            if name == 'GpsTime':
                entries.append(('Date and time (UTC)', payload['gps_time_utc']))
        self.sidebar.show_selection(f'Source record {row:,} (zero-based)', entries, coordinate)

    def point_details_failed(self, message):
        click_id, _ = self.details_request
        self.details_request = None
        if click_id is self.click_id:
            self.sidebar.show_selection(f'Could not read point details. {message}')

    def update_pick(self):
        self.update_jump()
        self.update_selection()
        view = self.viewport
        size = view.pixel_size()
        pointer = view.pointer
        hidden = view.hidden
        residents = tuple((payload['path'], payload['path'] in view.drawn_faces)
                          for payload in view.resident_tiles())
        kind = (pointer is None, hidden, residents)
        matrix = view.view_matrix()
        view_key = (matrix.tobytes(), size, hidden, view.camera.fit_count, residents)
        changed = self.hover_kind != kind
        if changed:
            self.hover_kind = kind
            self.picked = None

        # Always sample the center for navigation. The center readout can
        # also use that result, so moving the cursor cannot change speed.
        if self.center_future is not None and self.center_future.done():
            if self.center_request[2:] == view_key[2:]:
                view.camera.center_point = self.center_future.result()
                changed |= pointer is None
            self.center_future = None
        if self.center_future is None and view_key != self.center_request:
            self.center_request = view_key
            radius = view.pixel_radius(view.keys.navigation_center_radius, size)
            self.center_future = self.pick_worker.submit(
                view.scene_picker().pick_center, matrix, size, hidden, view.camera.vantage().copy(), radius)

        if self.future is not None and self.future.done():
            if pointer is not None and self.request[2:5] == view_key[2:]:
                self.picked = self.future.result()
                changed = True
            self.future = None
        if pointer is None and self.future is None:
            self.request = None
        if pointer is not None and self.future is None:
            dpr = view.devicePixelRatioF()
            pixel = (pointer.x()*dpr+.5, pointer.y()*dpr+.5)
            point_size = view.point_size_pixels()
            request = (*view_key, pixel, point_size)
            if request != self.request:
                self.request = request
                self.future = self.pick_worker.submit(
                    view.scene_picker().pick, matrix, size, pixel, hidden, point_size)
        if changed:
            self.show_coordinates()

    def closeEvent(self, event):
        if self.satellite is not None:
            self.satellite.close()
        if self.settings_dialog is not None and self.settings_dialog._aws_credentials_panel is not None:
            self.settings_dialog._aws_credentials_panel.stop()
        if self.navigation_downloads is not None:
            self.navigation_downloads.stop()
        if self.download_dialog is not None:
            self.download_dialog.worker.stop()
        self.loader.stop()
        self.catalog_loader.stop()
        self.neighbor_loader.stop()
        self.details_loader.stop()
        self.mesh_loader.stop()
        self.mesh_prepare.stop()
        self.dem_loader.stop()
        self.dem_prepare.stop()
        if self.pick_worker is not None:
            self.pick_timer.stop()
            self.fps_timer.stop()
            self.pick_worker.shutdown(wait=False, cancel_futures=True)
        if self.georef is not None:
            self.georef.close()
        self.viewport.cleanup_gl()
        super().closeEvent(event)


def configure_linux_platform_theme(env=None, platform=None, plugins_dir=None):
    """Use the XDG desktop portal theme on Linux when Qt only bundles the portal plugin."""
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    if not platform.startswith('linux'):
        return False
    if 'QT_QPA_PLATFORMTHEME' in env:
        return False
    if env.get('QT_QPA_PLATFORM') in {'offscreen', 'minimal', 'minimalegl', 'vnc'}:
        return False
    if not (env.get('DISPLAY') or env.get('WAYLAND_DISPLAY')) or not env.get('XDG_CURRENT_DESKTOP'):
        return False
    if plugins_dir is None:
        plugins_dir = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    themes_dir = Path(plugins_dir) / 'platformthemes'
    if not themes_dir.is_dir():
        return False
    plugins = sorted(path.name for path in themes_dir.iterdir() if path.is_file() and path.name.endswith('.so'))
    if plugins != ['libqxdgdesktopportal.so']:
        return False
    env['QT_QPA_PLATFORMTHEME'] = 'xdgdesktopportal'
    return True


def run_qt(args):
    global_content = read_settings(SETTINGS_PATH) if SETTINGS_PATH.is_file() else {}
    source_dirs = getattr(args, 'tile_dirs', None)
    startup_folder = (source_dirs[0].expanduser().resolve() if source_dirs else
                      default_folder(global_content, SETTINGS_PATH))
    if args.tile is None and not args.benchmark:
        if startup_folder.is_dir():
            try:
                ensure_folder_settings(startup_folder, SETTINGS_PATH)
            except OSError as error:
                print(f'YALE: could not create {startup_folder / "settings.yaml"}: {error}', file=sys.stderr)
        content, source = load_folder_settings(SETTINGS_PATH, startup_folder, global_content=global_content)
    else:
        content, source = global_content, SETTINGS_PATH.name
    keys = ViewerSettings(SETTINGS_PATH, content, source=source)
    format = QSurfaceFormat()
    format.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    format.setVersion(2, 1)
    format.setDepthBufferSize(24)
    format.setSwapInterval(0 if args.benchmark else 1)
    QSurfaceFormat.setDefaultFormat(format)
    configure_linux_platform_theme()
    app = QApplication([sys.argv[0]])
    app.setApplicationName('YALE')
    app.setStyle('Fusion')
    palette = app.palette()
    for role, color in {
        QPalette.ColorRole.Window: '#16232b', QPalette.ColorRole.Base: '#111b22',
        QPalette.ColorRole.AlternateBase: '#202e37', QPalette.ColorRole.Button: '#24343c',
        QPalette.ColorRole.WindowText: '#dce9e7', QPalette.ColorRole.Text: '#dce9e7',
        QPalette.ColorRole.ButtonText: '#dce9e7', QPalette.ColorRole.Highlight: '#328466',
        QPalette.ColorRole.HighlightedText: '#ffffff',
    }.items():
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    window = YaleWindow(args, keys)
    window.show()
    code = app.exec()
    window.close()
    return code
