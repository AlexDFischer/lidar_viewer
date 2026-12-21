"""Schema-driven Qt settings dialog built from Pydantic YaleSettings fields."""
from __future__ import annotations

import copy
import html
from importlib.util import find_spec
from pathlib import Path
import re
import sqlite3
import types
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import ValidationError

if find_spec('PySide6'):
    from PySide6.QtCore import QSignalBlocker, Qt, Signal
    from PySide6.QtGui import QColor, QKeySequence, QPixmap
    from PySide6.QtWidgets import (
        QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
        QFileDialog, QFrame, QGridLayout, QHBoxLayout, QKeySequenceEdit, QLabel, QLineEdit,
        QListWidget, QMessageBox, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox,
        QStackedWidget, QStyle, QVBoxLayout, QWidget,
    )
elif find_spec('PyQt6'):
    from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal as Signal
    from PyQt6.QtGui import QColor, QKeySequence, QPixmap
    from PyQt6.QtWidgets import (
        QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
        QFileDialog, QFrame, QGridLayout, QHBoxLayout, QKeySequenceEdit, QLabel, QLineEdit,
        QListWidget, QMessageBox, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox,
        QStackedWidget, QStyle, QVBoxLayout, QWidget,
    )
else:
    raise RuntimeError('Install PySide6 or PyQt6 to run the Qt viewer.')

from yale.downloads import PAID_PROVIDER, paid_ledger
from yale.lidar_classes import CLASSES, class_label
from yale.satellite import GOOGLE_TILE_KEY, satellite_options, save_satellite_options
from yale.viewer_config import (
    SIDEBAR_SECTIONS, SIDEBAR_SECTION_LABELS, SettingFieldSpec, YaleSettings,
    delete_nested_value, diff_settings, folder_settings_template, format_validation_error,
    get_nested_value, global_settings_header, grouped_setting_fields, merge_settings,
    overridden_paths, read_settings, set_nested_value, write_settings,
)


def _unwrap_optional(annotation: Any) -> tuple[Any, bool]:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = get_args(annotation)
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1 and len(non_none) < len(args):
            return non_none[0], True
    return annotation, False


def _numeric_bounds(field_info: Any) -> dict[str, float]:
    bounds: dict[str, float] = {}
    for meta in getattr(field_info, 'metadata', ()):
        for attr in ('gt', 'ge', 'lt', 'le'):
            val = getattr(meta, attr, None)
            if val is not None:
                bounds[attr] = val
    return bounds


class _FieldEditor(QWidget):
    changed = Signal()

    def get_value(self) -> Any:
        raise NotImplementedError

    def set_value(self, value: Any) -> None:
        raise NotImplementedError


class _SpinIntEditor(_FieldEditor):
    def __init__(self, field_info: Any, parent=None):
        super().__init__(parent)
        bounds = _numeric_bounds(field_info)
        self.spin = QSpinBox(self)
        low = int(bounds['ge']) if 'ge' in bounds else (int(bounds['gt']) + 1 if 'gt' in bounds else -1_000_000)
        high = int(bounds['le']) if 'le' in bounds else (int(bounds['lt']) - 1 if 'lt' in bounds else 1_000_000)
        self.spin.setRange(low, high)
        self.spin.valueChanged.connect(lambda _v: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.spin)
        layout.addStretch()

    def get_value(self) -> int:
        return int(self.spin.value())

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(int(value))


class _SpinFloatEditor(_FieldEditor):
    def __init__(self, field_info: Any, extra: dict[str, Any], parent=None):
        super().__init__(parent)
        bounds = _numeric_bounds(field_info)
        decimals = int(extra.get('decimals', 3))
        step = float(extra.get('step', 0.5))
        self.spin = QDoubleSpinBox(self)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        eps = 10 ** (-decimals)
        low = float(bounds['ge']) if 'ge' in bounds else (float(bounds['gt']) + eps if 'gt' in bounds else -1e9)
        high = float(bounds['le']) if 'le' in bounds else (float(bounds['lt']) - eps if 'lt' in bounds else 1e9)
        self.spin.setRange(low, high)
        self.spin.valueChanged.connect(lambda _v: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.spin)
        layout.addStretch()

    def get_value(self) -> float:
        return float(self.spin.value())

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(float(value))


class _LiteralComboEditor(_FieldEditor):
    def __init__(self, choices: tuple[Any, ...], labels: dict[Any, str] | None = None, parent=None):
        super().__init__(parent)
        self.combo = QComboBox(self)
        for choice in choices:
            text = labels.get(choice, str(choice)) if labels else str(choice)
            self.combo.addItem(text, choice)
        self.combo.currentIndexChanged.connect(lambda _i: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.combo)
        layout.addStretch()

    def get_value(self) -> Any:
        return self.combo.currentData()

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.combo):
            idx = self.combo.findData(value)
            if idx >= 0:
                self.combo.setCurrentIndex(idx)


class _BoolEditor(_FieldEditor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.checkbox = QCheckBox(self)
        self.checkbox.toggled.connect(lambda _v: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.checkbox)
        layout.addStretch()

    def get_value(self) -> bool:
        return bool(self.checkbox.isChecked())

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.checkbox):
            self.checkbox.setChecked(bool(value))


class _TextEditor(_FieldEditor):
    def __init__(self, nullable: bool, parent=None):
        super().__init__(parent)
        self.nullable = nullable
        self.edit = QLineEdit(self)
        if nullable:
            self.edit.setPlaceholderText('(none)')
        self.edit.textEdited.connect(lambda _t: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)

    def get_value(self) -> str | None:
        text = self.edit.text()
        if self.nullable and not text.strip():
            return None
        return text

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.edit):
            self.edit.setText('' if value is None else str(value))


class _PathEditor(_FieldEditor):
    def __init__(self, kind: str, nullable: bool, file_filter: str = 'All files (*)',
                 base_dir_getter=None, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.nullable = nullable
        self.file_filter = file_filter
        self.base_dir_getter = base_dir_getter
        self.edit = QLineEdit(self)
        if nullable:
            self.edit.setPlaceholderText('(disabled / null)')
        self.edit.textEdited.connect(lambda _t: self.changed.emit())
        self.browse_button = QPushButton('Browse…', self)
        self.browse_button.setAutoDefault(False)
        self.browse_button.clicked.connect(self._browse)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.browse_button)
        if nullable:
            self.clear_button = QPushButton('Clear', self)
            self.clear_button.setAutoDefault(False)
            self.clear_button.clicked.connect(self._clear)
            layout.addWidget(self.clear_button)

    def _browse(self) -> None:
        start_dir = ''
        if self.base_dir_getter is not None:
            base = self.base_dir_getter()
            if base is not None:
                start_dir = str(base)
        current = self.edit.text().strip()
        if current:
            candidate = Path(current).expanduser()
            if not candidate.is_absolute() and start_dir:
                candidate = Path(start_dir) / candidate
            if candidate.exists():
                start_dir = str(candidate if candidate.is_dir() else candidate.parent)
        if self.kind == 'dir':
            chosen = QFileDialog.getExistingDirectory(self, 'Select directory', start_dir)
        else:
            chosen, _ = QFileDialog.getOpenFileName(self, 'Select file', start_dir, self.file_filter)
        if chosen:
            self.edit.setText(chosen)
            self.changed.emit()

    def _clear(self) -> None:
        if self.edit.text():
            self.edit.clear()
            self.changed.emit()

    def get_value(self) -> str | None:
        text = self.edit.text().strip()
        if not text:
            return None if self.nullable else ''
        return text

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.edit):
            self.edit.setText('' if value is None else str(value))


class _KeySequenceEditor(_FieldEditor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.edit = QKeySequenceEdit(self)
        if hasattr(self.edit, 'setMaximumSequenceLength'):
            self.edit.setMaximumSequenceLength(1)
        self.edit.keySequenceChanged.connect(lambda _seq: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addStretch()

    def get_value(self) -> str:
        seq = self.edit.keySequence()
        if seq.count() > 1:
            seq = QKeySequence(seq[0])
        return seq.toString(QKeySequence.SequenceFormat.PortableText)

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.edit):
            seq = QKeySequence.fromString(str(value or ''), QKeySequence.SequenceFormat.PortableText)
            self.edit.setKeySequence(seq)


class _IntListEditor(_FieldEditor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.edit = QLineEdit(self)
        self.edit.setPlaceholderText('e.g. 2, 4, 8, 16, 32')
        self.edit.textEdited.connect(lambda _t: self.changed.emit())
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)

    def get_value(self) -> Any:
        text = self.edit.text().strip()
        if not text:
            return []
        result = []
        for part in text.split(','):
            token = part.strip()
            if not token:
                continue
            try:
                result.append(int(token))
            except ValueError:
                result.append(token)
        return result

    def set_value(self, value: Any) -> None:
        with QSignalBlocker(self.edit):
            if isinstance(value, list):
                self.edit.setText(', '.join(str(v) for v in value))
            else:
                self.edit.setText('' if value is None else str(value))


class _LasClassesEditor(_FieldEditor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.checkboxes: dict[int, QCheckBox] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(2)
        codes = sorted(CLASSES)
        cols = 3
        for idx, code in enumerate(codes):
            box = QCheckBox(class_label(code), self)
            box.toggled.connect(lambda _v: self.changed.emit())
            self.checkboxes[code] = box
            grid.addWidget(box, idx // cols, idx % cols)
        layout.addLayout(grid)
        extra_row = QHBoxLayout()
        extra_row.setContentsMargins(0, 2, 0, 0)
        extra_row.addWidget(QLabel('Other codes (23–255):', self))
        self.extra_edit = QLineEdit(self)
        self.extra_edit.setPlaceholderText('e.g. 64, 65')
        self.extra_edit.textEdited.connect(lambda _t: self.changed.emit())
        extra_row.addWidget(self.extra_edit, 1)
        layout.addLayout(extra_row)

    def get_value(self) -> list[Any]:
        selected: list[Any] = [code for code, box in sorted(self.checkboxes.items()) if box.isChecked()]
        text = self.extra_edit.text().strip()
        if text:
            for part in text.split(','):
                token = part.strip()
                if not token:
                    continue
                try:
                    selected.append(int(token))
                except ValueError:
                    selected.append(token)
        return selected

    def set_value(self, value: Any) -> None:
        codes = value if isinstance(value, list) else []
        code_set = {c for c in codes if isinstance(c, int)}
        extras = [str(c) for c in codes if not isinstance(c, int) or c not in self.checkboxes]
        for code, box in self.checkboxes.items():
            with QSignalBlocker(box):
                box.setChecked(code in code_set)
        with QSignalBlocker(self.extra_edit):
            self.extra_edit.setText(', '.join(extras))


class _SidebarSectionsEditor(_FieldEditor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[tuple[str, bool]] = [(name, True) for name in SIDEBAR_SECTIONS]
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(2)
        self._rebuild()

    def _rebuild(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for idx, (section, expanded) in enumerate(self._items):
            row_widget = QWidget(self)
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            checkbox = QCheckBox(SIDEBAR_SECTION_LABELS.get(section, section), row_widget)
            checkbox.setChecked(expanded)
            checkbox.toggled.connect(lambda checked, i=idx: self._toggle(i, checked))
            up_btn = QPushButton('↑', row_widget)
            up_btn.setFixedWidth(28)
            up_btn.setAutoDefault(False)
            up_btn.setEnabled(idx > 0)
            up_btn.clicked.connect(lambda _c=False, i=idx: self._move(i, -1))
            down_btn = QPushButton('↓', row_widget)
            down_btn.setFixedWidth(28)
            down_btn.setAutoDefault(False)
            down_btn.setEnabled(idx < len(self._items) - 1)
            down_btn.clicked.connect(lambda _c=False, i=idx: self._move(i, 1))
            row.addWidget(checkbox, 1)
            row.addWidget(up_btn)
            row.addWidget(down_btn)
            self._layout.addWidget(row_widget)

    def _toggle(self, index: int, expanded: bool) -> None:
        section, _ = self._items[index]
        self._items[index] = (section, bool(expanded))
        self.changed.emit()

    def _move(self, index: int, delta: int) -> None:
        target = index + delta
        if 0 <= target < len(self._items):
            self._items[index], self._items[target] = self._items[target], self._items[index]
            self._rebuild()
            self.changed.emit()

    def get_value(self) -> list[dict[str, Any]]:
        return [{'section': name, 'expanded': expanded} for name, expanded in self._items]

    def set_value(self, value: Any) -> None:
        configured: dict[str, bool] = {}
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict) and entry.get('section') in SIDEBAR_SECTIONS:
                    configured[entry['section']] = bool(entry.get('expanded', True))
        for name in SIDEBAR_SECTIONS:
            configured.setdefault(name, True)
        self._items = list(configured.items())
        self._rebuild()


class _ClassColorsEditor(_FieldEditor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._colors: dict[int, str] = {code: hex_color for code, (_, hex_color) in CLASSES.items()}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        self._grid_host = QWidget(self)
        self._grid = QGridLayout(self._grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(3)
        outer.addWidget(self._grid_host)

        add_row = QHBoxLayout()
        add_row.setContentsMargins(0, 4, 0, 0)
        add_row.addWidget(QLabel('Add class code (0–255):', self))
        self._add_spin = QSpinBox(self)
        self._add_spin.setRange(0, 255)
        self._add_spin.setValue(23)
        add_btn = QPushButton('Add', self)
        add_btn.setAutoDefault(False)
        add_btn.clicked.connect(self._add_code)
        add_row.addWidget(self._add_spin)
        add_row.addWidget(add_btn)
        add_row.addStretch()
        outer.addLayout(add_row)
        self._rebuild()

    def _rebuild(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        codes = sorted(self._colors)
        cols = 2
        for idx, code in enumerate(codes):
            hex_color = self._colors[code]
            cell = QWidget(self._grid_host)
            row = QHBoxLayout(cell)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            btn = QPushButton(hex_color, cell)
            btn.setAutoDefault(False)
            btn.setFixedWidth(96)
            self._style_swatch(btn, hex_color)
            btn.clicked.connect(lambda _c=False, c=code, b=btn: self._pick_color(c, b))
            row.addWidget(btn)
            row.addWidget(QLabel(class_label(code), cell), 1)
            self._grid.addWidget(cell, idx // cols, idx % cols)

    @staticmethod
    def _style_swatch(button: QPushButton, hex_color: str) -> None:
        color = QColor(hex_color)
        luma = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
        fg = '#000000' if luma > 140 else '#ffffff'
        button.setText(hex_color)
        button.setStyleSheet(
            f'QPushButton {{ background-color: {hex_color}; color: {fg}; '
            f'border: 1px solid #666; padding: 2px 6px; border-radius: 3px; }}'
        )

    def _pick_color(self, code: int, button: QPushButton) -> None:
        initial = QColor(self._colors.get(code, '#ffffff'))
        chosen = QColorDialog.getColor(initial, self, f'Select color for {class_label(code)}')
        if chosen.isValid():
            hex_color = chosen.name().lower()
            self._colors[code] = hex_color
            self._style_swatch(button, hex_color)
            self.changed.emit()

    def _add_code(self) -> None:
        code = int(self._add_spin.value())
        if code not in self._colors:
            self._colors[code] = '#cccccc'
            self._rebuild()
            self.changed.emit()

    def get_value(self) -> dict[int, str]:
        return dict(sorted(self._colors.items()))

    def set_value(self, value: Any) -> None:
        merged = {code: hex_color for code, (_, hex_color) in CLASSES.items()}
        if isinstance(value, dict):
            for key, color in value.items():
                try:
                    code = int(key)
                except (TypeError, ValueError):
                    continue
                if 0 <= code <= 255 and isinstance(color, str):
                    merged[code] = color.lower()
        self._colors = merged
        self._rebuild()


def _create_editor(spec: SettingFieldSpec, base_dir_getter, parent=None) -> _FieldEditor:
    extra = spec.extra
    widget_kind = extra.get('widget')
    inner, nullable = _unwrap_optional(spec.annotation)

    if widget_kind in ('dir', 'file'):
        return _PathEditor(
            widget_kind,
            nullable=nullable,
            file_filter=extra.get('filter', 'All files (*)'),
            base_dir_getter=base_dir_getter,
            parent=parent,
        )
    if widget_kind == 'key_sequence':
        return _KeySequenceEditor(parent=parent)
    if widget_kind == 'sidebar_sections':
        return _SidebarSectionsEditor(parent=parent)
    if widget_kind == 'las_classes':
        return _LasClassesEditor(parent=parent)
    if widget_kind == 'int_list':
        return _IntListEditor(parent=parent)
    if widget_kind == 'class_colors':
        return _ClassColorsEditor(parent=parent)

    if get_origin(inner) is Literal:
        return _LiteralComboEditor(get_args(inner), labels=extra.get('choice_labels'), parent=parent)
    if inner is bool:
        return _BoolEditor(parent=parent)
    if inner is int:
        return _SpinIntEditor(spec.field_info, parent=parent)
    if inner is float:
        return _SpinFloatEditor(spec.field_info, extra, parent=parent)
    return _TextEditor(nullable=nullable, parent=parent)


_URL_RE = re.compile(r'https?://[^\s<>()]+')


def _linkify_description(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        url = match.group(0)
        trailing = ''
        while url and url[-1] in '.,;:!?':
            trailing = url[-1] + trailing
            url = url[:-1]
        escaped = html.escape(url, quote=True)
        return f'<a href="{escaped}">{escaped}</a>{html.escape(trailing)}'

    parts = []
    pos = 0
    for match in _URL_RE.finditer(text):
        parts.append(html.escape(text[pos:match.start()]))
        parts.append(_replace(match))
        pos = match.end()
    parts.append(html.escape(text[pos:]))
    return ''.join(parts)


class _SettingRow(QWidget):
    """One setting entry: title, editor, override warning / reset controls, and description."""

    def __init__(self, spec: SettingFieldSpec, editor: _FieldEditor, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.editor = editor

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 8)
        layout.setSpacing(3)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.title_label = QLabel(f'<b>{spec.title}</b>', self)
        self.key_label = QLabel(f'<code>{spec.path}</code>', self)
        self.key_label.setStyleSheet('color: #888;')
        header.addWidget(self.title_label)
        header.addWidget(self.key_label)
        header.addStretch()

        self.scope_badge = QLabel(self)
        self.scope_badge.hide()
        header.addWidget(self.scope_badge)

        self.reset_button = QPushButton('Reset to global', self)
        self.reset_button.setAutoDefault(False)
        self.reset_button.hide()
        header.addWidget(self.reset_button)
        layout.addLayout(header)

        # Warning banner shown in Global mode when a project override shadows this field.
        self.override_warning = QWidget(self)
        warn_layout = QHBoxLayout(self.override_warning)
        warn_layout.setContentsMargins(6, 4, 6, 4)
        warn_layout.setSpacing(6)
        icon_label = QLabel(self.override_warning)
        warn_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        icon_label.setPixmap(warn_icon.pixmap(16, 16))
        warn_text = QLabel(
            'Overridden by the current project\'s settings.yaml — changes here won\'t take effect '
            'for this project while the project override is set.',
            self.override_warning,
        )
        warn_text.setWordWrap(True)
        warn_text.setStyleSheet('color: #b45309;')
        warn_layout.addWidget(icon_label, 0, Qt.AlignmentFlag.AlignTop)
        warn_layout.addWidget(warn_text, 1)
        self.override_warning.setStyleSheet(
            'background-color: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); '
            'border-radius: 4px;'
        )
        self.override_warning.hide()
        layout.addWidget(self.override_warning)

        layout.addWidget(editor)

        if spec.description:
            if _URL_RE.search(spec.description):
                self.desc_label = QLabel(_linkify_description(spec.description), self)
                self.desc_label.setTextFormat(Qt.TextFormat.RichText)
                self.desc_label.setOpenExternalLinks(True)
                self.desc_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            else:
                self.desc_label = QLabel(spec.description, self)
            self.desc_label.setWordWrap(True)
            self.desc_label.setStyleSheet('color: #777; font-size: 11px;')
            layout.addWidget(self.desc_label)

        sep = QFrame(self)
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(sep)


class SettingsDialog(QDialog):
    """Scrollable settings dialog generated from YaleSettings Pydantic fields."""

    settings_applied = Signal()

    def __init__(self, global_path: Path, project_folder: Path | None = None, *,
                 shortcut_validator=None, aws_credentials_factory=None,
                 initial_group: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Settings')
        self.resize(900, 680)
        self.global_path = Path(global_path).resolve()
        self.project_folder = Path(project_folder).resolve() if project_folder is not None else None
        self.project_path = (
            self.project_folder / 'settings.yaml'
            if self.project_folder is not None
            and (self.project_folder / 'settings.yaml').resolve() != self.global_path
            else None
        )
        self.shortcut_validator = shortcut_validator
        self._aws_credentials_factory = aws_credentials_factory
        self._aws_credentials_panel = None
        self._aws_section = None
        self._aws_usage_label = None
        self._google_api_section = None
        self._google_api_key_edit = None
        self._google_env_key = False
        self._google_key_edited = False

        self._global_defaults = YaleSettings().model_dump()
        global_overrides = read_settings(self.global_path) if self.global_path.is_file() else {}
        self._global_data = merge_settings(self._global_defaults, global_overrides)
        if self.project_path is not None and self.project_path.is_file():
            self._project_overrides = read_settings(self.project_path, allow_empty=True)
        else:
            self._project_overrides = {}

        self._scope = 'global'
        self._loading_ui = False
        self.rows: dict[str, _SettingRow] = {}

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Scope selector (Global vs Per-project)
        scope_bar = QHBoxLayout()
        scope_bar.addWidget(QLabel('<b>Editing scope:</b>', self))
        self.global_radio = QRadioButton('Global settings', self)
        self.project_radio = QRadioButton('Current project settings', self)
        self.scope_group = QButtonGroup(self)
        self.scope_group.addButton(self.global_radio)
        self.scope_group.addButton(self.project_radio)
        scope_bar.addWidget(self.global_radio)
        scope_bar.addWidget(self.project_radio)
        scope_bar.addStretch()
        root.addLayout(scope_bar)

        self.global_radio.setChecked(True)
        if self.project_path is None:
            self.project_radio.setEnabled(False)
            self.project_radio.setToolTip('Open a separate project folder to edit per-project overrides.')

        self.scope_banner = QLabel(self)
        self.scope_banner.setWordWrap(True)
        self.scope_banner.setStyleSheet(
            'padding: 6px 10px; border-radius: 4px; '
            'background-color: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.35);'
        )
        root.addWidget(self.scope_banner)

        self.global_radio.toggled.connect(self._on_scope_toggled)
        self.project_radio.toggled.connect(self._on_scope_toggled)

        # Grouped settings body: group list on the left, scrollable page per group on the right.
        body = QHBoxLayout()
        body.setSpacing(8)

        self.group_list = QListWidget(self)
        self.group_list.setFixedWidth(190)
        self.group_list.setSpacing(2)
        body.addWidget(self.group_list)

        self.group_stack = QStackedWidget(self)
        self.group_names: list[str] = []

        for group_name, specs in grouped_setting_fields(YaleSettings):
            self.group_names.append(group_name)
            self.group_list.addItem(group_name)

            scroll = QScrollArea(self.group_stack)
            scroll.setWidgetResizable(True)
            container = QWidget(scroll)
            form_layout = QVBoxLayout(container)
            form_layout.setContentsMargins(10, 6, 10, 10)
            form_layout.setSpacing(2)

            group_header = QLabel(f'<h3 style="margin: 0 0 4px 0;">{group_name}</h3>', container)
            form_layout.addWidget(group_header)

            for spec in specs:
                editor = _create_editor(spec, self._active_base_dir, parent=container)
                row = _SettingRow(spec, editor, parent=container)
                editor.changed.connect(lambda p=spec.path: self._on_field_changed(p))
                row.reset_button.clicked.connect(lambda _c=False, p=spec.path: self._reset_field(p))
                self.rows[spec.path] = row
                form_layout.addWidget(row)

            if group_name == 'Point Cloud Downloads':
                self._build_aws_extras(container, form_layout)
            elif group_name == 'Google Maps Tiles':
                self._build_google_maps_extras(container, form_layout)

            form_layout.addStretch()
            scroll.setWidget(container)
            self.group_stack.addWidget(scroll)

        self.group_list.currentRowChanged.connect(self.group_stack.setCurrentIndex)
        if initial_group and self.select_group(initial_group):
            pass
        elif self.group_names:
            self.group_list.setCurrentRow(0)

        body.addWidget(self.group_stack, 1)
        root.addLayout(body, 1)

        # Error display banner
        self.error_label = QLabel(self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            'color: #b91c1c; background-color: rgba(239, 68, 68, 0.12); '
            'border: 1px solid rgba(239, 68, 68, 0.4); border-radius: 4px; padding: 6px 10px;'
        )
        self.error_label.hide()
        root.addWidget(self.error_label)

        # Buttons: Apply, OK, Cancel
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)
        apply_btn = buttons.button(QDialogButtonBox.StandardButton.Apply)
        apply_btn.clicked.connect(self._on_apply)
        root.addWidget(buttons)

        self._refresh_ui()
        self._snapshot_saved_state()

    @property
    def scope(self) -> str:
        return self._scope

    @property
    def current_group(self) -> str | None:
        idx = self.group_list.currentRow()
        if 0 <= idx < len(self.group_names):
            return self.group_names[idx]
        return None

    def select_group(self, group_name: str) -> bool:
        try:
            idx = self.group_names.index(group_name)
        except ValueError:
            return False
        self.group_list.setCurrentRow(idx)
        return True

    def set_scope(self, scope: str) -> None:
        if scope == 'project' and self.project_path is not None:
            self.project_radio.setChecked(True)
        else:
            self.global_radio.setChecked(True)

    def _active_base_dir(self) -> Path:
        if self._scope == 'project' and self.project_path is not None:
            return self.project_path.parent
        return self.global_path.parent

    def _on_scope_toggled(self) -> None:
        new_scope = 'project' if self.project_radio.isChecked() and self.project_path is not None else 'global'
        if new_scope != self._scope:
            self._scope = new_scope
            self._refresh_ui()

    def _refresh_ui(self) -> None:
        self._loading_ui = True
        try:
            overrides = overridden_paths(self._project_overrides)
            if self._scope == 'global':
                banner = f'<b>Editing Global Settings</b> — <code>{self.global_path}</code>'
                if self.project_path is not None and overrides:
                    banner += (
                        f'<br>Active project <code>{self.project_path.parent.name}</code> overrides '
                        f'{len(overrides)} setting(s) (marked with a warning below).'
                    )
                self.scope_banner.setText(banner)
            else:
                self.scope_banner.setText(
                    f'<b>Editing Current Project Settings</b> — <code>{self.project_path}</code><br>'
                    f'Changes here override global settings for this project folder only.'
                )

            merged = merge_settings(self._global_data, self._project_overrides)
            for path, row in self.rows.items():
                global_only = bool(row.spec.extra.get('global_only', False))
                is_overridden = path in overrides

                if self._scope == 'global':
                    value = get_nested_value(self._global_data, path)
                    row.editor.setEnabled(True)
                    row.editor.set_value(value)
                    row.override_warning.setVisible(self.project_path is not None and is_overridden and not global_only)
                    self._update_global_row_state(path)
                else:
                    value = get_nested_value(merged, path)
                    row.editor.set_value(value)
                    row.override_warning.hide()
                    if global_only:
                        row.editor.setEnabled(False)
                        row.reset_button.hide()
                        row.scope_badge.setText('Global only')
                        row.scope_badge.setStyleSheet('color: #888; font-size: 11px;')
                        row.scope_badge.show()
                    else:
                        row.editor.setEnabled(True)
                        row.reset_button.setText('Reset to global')
                        row.reset_button.setVisible(is_overridden)
                        if is_overridden:
                            row.scope_badge.setText('Overridden in project')
                            row.scope_badge.setStyleSheet('color: #2563eb; font-weight: bold; font-size: 11px;')
                        else:
                            row.scope_badge.setText('Using global setting')
                            row.scope_badge.setStyleSheet('color: #0d9488; font-weight: bold; font-size: 11px;')
                        row.scope_badge.show()
            self._update_downloads_visibility()
        finally:
            self._loading_ui = False

    def _build_aws_extras(self, container: QWidget, form_layout: QVBoxLayout) -> None:
        self._aws_section = QWidget(container)
        aws_layout = QVBoxLayout(self._aws_section)
        aws_layout.setContentsMargins(0, 8, 0, 8)
        aws_layout.setSpacing(6)
        aws_header = QLabel('<b>AWS Requester Pays sign-in &amp; usage</b>', self._aws_section)
        aws_layout.addWidget(aws_header)
        if self._aws_credentials_factory is not None:
            self._aws_credentials_panel = self._aws_credentials_factory(self._aws_section)
            aws_layout.addWidget(self._aws_credentials_panel)
        self._aws_usage_label = QLabel(self._aws_section)
        self._aws_usage_label.setWordWrap(True)
        self._aws_usage_label.setStyleSheet('color: #777; font-size: 11px;')
        aws_layout.addWidget(self._aws_usage_label)
        aws_sep = QFrame(self._aws_section)
        aws_sep.setFrameShape(QFrame.Shape.HLine)
        aws_sep.setFrameShadow(QFrame.Shadow.Sunken)
        aws_layout.addWidget(aws_sep)
        form_layout.addWidget(self._aws_section)

    def _build_google_maps_extras(self, container: QWidget, form_layout: QVBoxLayout) -> None:
        sat_opts = satellite_options()
        self._google_env_key = bool(sat_opts['env_key'])
        self._google_api_section = QWidget(container)
        google_layout = QVBoxLayout(self._google_api_section)
        google_layout.setContentsMargins(0, 8, 0, 8)
        google_layout.setSpacing(6)
        google_header = QLabel('<b>Google Map Tiles API key</b>', self._google_api_section)
        google_layout.addWidget(google_header)
        note = QLabel(
            'Uses the Google Map Tiles API (tile.googleapis.com). Requests may count toward '
            'Google Cloud billing. Saved keys are stored in your local YALE config directory '
            '(not in settings.yaml).',
            self._google_api_section,
        )
        note.setWordWrap(True)
        note.setStyleSheet('color: #777; font-size: 11px;')
        google_layout.addWidget(note)
        if self._google_env_key:
            env_note = QLabel(
                f'{GOOGLE_TILE_KEY} is set in the environment and takes precedence over a saved key.',
                self._google_api_section,
            )
            env_note.setWordWrap(True)
            env_note.setStyleSheet('color: #b45309; font-size: 11px;')
            google_layout.addWidget(env_note)
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        self._google_api_key_edit = QLineEdit(sat_opts['saved_key'], self._google_api_section)
        self._google_api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._google_api_key_edit.setPlaceholderText('Paste Google Map Tiles API key')
        self._google_api_key_edit.textEdited.connect(self._on_google_key_edited)
        key_row.addWidget(self._google_api_key_edit, 1)
        show_key = QCheckBox('Show API key', self._google_api_section)
        show_key.toggled.connect(
            lambda visible: self._google_api_key_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
            )
        )
        key_row.addWidget(show_key)
        google_layout.addLayout(key_row)
        form_layout.addWidget(self._google_api_section)

    def _on_google_key_edited(self, _text: str) -> None:
        self._google_key_edited = True
        self.error_label.hide()

    def _update_downloads_visibility(self) -> None:
        pc_row = self.rows.get('downloads.point_cloud_method')
        paid_pc = pc_row is not None and pc_row.editor.get_value() == PAID_PROVIDER
        for key in ('downloads.aws_monthly_usd_limit', 'downloads.aws_monthly_gib_limit', 'downloads.aws_usd_per_gib'):
            row = self.rows.get(key)
            if row is not None:
                row.setVisible(paid_pc)
        if self._aws_section is not None:
            self._aws_section.setVisible(paid_pc)
            if paid_pc and self._aws_usage_label is not None:
                try:
                    usage = paid_ledger().summary()
                    self._aws_usage_label.setText(
                        f'{usage["month"]} usage · ${usage["estimate_usd"]:,.4f} estimated · '
                        f'{usage["budgeted_bytes"] / 1024**3:,.3f} GiB reserved · '
                        f'{usage["requests"]:,} requests. Limits apply to YALE’s ledger.'
                    )
                except (OSError, sqlite3.Error):
                    self._aws_usage_label.setText('Could not read the local AWS usage ledger.')
        sat_row = self.rows.get('downloads.satellite_method')
        paid_sat = sat_row is not None and sat_row.editor.get_value() == 'tile_api'
        if self._google_api_section is not None:
            self._google_api_section.setVisible(paid_sat)

    def _is_global_non_default(self, path: str) -> bool:
        value = get_nested_value(self._global_data, path)
        default_value = get_nested_value(self._global_defaults, path)
        return (type(value) is bool) != (type(default_value) is bool) or value != default_value

    def _update_global_row_state(self, path: str) -> None:
        row = self.rows[path]
        is_non_default = self._is_global_non_default(path)
        row.reset_button.setText('Reset to default')
        row.reset_button.setVisible(is_non_default)
        if is_non_default:
            row.scope_badge.setText('Modified from default')
            row.scope_badge.setStyleSheet('color: #2563eb; font-weight: bold; font-size: 11px;')
            row.scope_badge.show()
        else:
            row.scope_badge.hide()

    def _on_field_changed(self, path: str) -> None:
        if self._loading_ui:
            return
        row = self.rows[path]
        value = row.editor.get_value()
        if self._scope == 'global':
            set_nested_value(self._global_data, path, value)
            self._update_global_row_state(path)
        else:
            if row.spec.extra.get('global_only', False):
                return
            set_nested_value(self._project_overrides, path, value)
            row.reset_button.setText('Reset to global')
            row.reset_button.show()
            row.scope_badge.setText('Overridden in project')
            row.scope_badge.setStyleSheet('color: #2563eb; font-weight: bold; font-size: 11px;')
            row.scope_badge.show()
        if path in ('downloads.point_cloud_method', 'downloads.satellite_method'):
            self._update_downloads_visibility()
        self.error_label.hide()

    def _reset_field(self, path: str) -> None:
        if self._scope == 'global':
            self._reset_to_default(path)
        else:
            self._reset_project_override(path)

    def _reset_to_default(self, path: str) -> None:
        default_value = copy.deepcopy(get_nested_value(self._global_defaults, path))
        set_nested_value(self._global_data, path, default_value)
        self._refresh_ui()
        self.error_label.hide()

    def _reset_project_override(self, path: str) -> None:
        delete_nested_value(self._project_overrides, path)
        self._refresh_ui()
        self.error_label.hide()

    def _select_group_for_error(self, error: ValidationError) -> None:
        for item in error.errors():
            loc = '.'.join(str(part) for part in item.get('loc', ()))
            if not loc:
                continue
            if loc in self.rows:
                self.select_group(self.rows[loc].spec.group)
                return
            prefix = f'{loc}.'
            for path, row in self.rows.items():
                if path.startswith(prefix):
                    self.select_group(row.spec.group)
                    return

    def validate_and_save(self) -> bool:
        try:
            global_model = YaleSettings.model_validate(self._global_data)
        except ValidationError as error:
            self._select_group_for_error(error)
            self._show_error(format_validation_error(error, self.global_path.name))
            return False

        global_dump = global_model.model_dump()
        merged_candidate = merge_settings(global_dump, self._project_overrides)
        try:
            merged_model = YaleSettings.model_validate(merged_candidate)
        except ValidationError as error:
            label = str(self.project_path) if self.project_path is not None else self.global_path.name
            self._select_group_for_error(error)
            self._show_error(format_validation_error(error, label))
            return False

        if self.shortcut_validator is not None:
            try:
                self.shortcut_validator(global_dump, self.global_path.name)
                if self.project_path is not None and self._project_overrides:
                    self.shortcut_validator(merged_model.model_dump(), str(self.project_path))
            except ValueError as error:
                self._show_error(str(error))
                return False

        effective_downloads = merged_model.downloads
        if effective_downloads.satellite_method == 'tile_api' and self._google_api_key_edit is not None:
            google_key = self._google_api_key_edit.text().strip()
            if not google_key and not self._google_env_key:
                self.select_group('Google Maps Tiles')
                self._show_error(f'Enter a Google Map Tiles API key or set {GOOGLE_TILE_KEY}.')
                return False

        try:
            global_overrides = diff_settings(global_dump, self._global_defaults)
            write_settings(
                self.global_path,
                global_overrides,
                header_comment=global_settings_header(),
            )
            if self.project_path is not None:
                if self._project_overrides:
                    header = (
                        '# Project-specific YALE settings for this folder.\n'
                        '# Overrides global defaults in:\n'
                        f'#   {self.global_path}'
                    )
                    write_settings(self.project_path, copy.deepcopy(self._project_overrides),
                                   header_comment=header)
                else:
                    self.project_path.write_text(
                        folder_settings_template(self.global_path), encoding='utf-8'
                    )
            if effective_downloads.point_cloud_method == PAID_PROVIDER:
                paid_ledger().configure({
                    'monthly_usd': effective_downloads.aws_monthly_usd_limit,
                    'monthly_gib': effective_downloads.aws_monthly_gib_limit,
                    'usd_per_gib': effective_downloads.aws_usd_per_gib,
                })
            if self._google_api_key_edit is not None and (
                effective_downloads.satellite_method == 'tile_api' or self._google_key_edited
            ):
                save_satellite_options(
                    effective_downloads.satellite_method,
                    self._google_api_key_edit.text().strip(),
                )
                self._google_key_edited = False
        except (OSError, ValueError, sqlite3.Error) as error:
            self._show_error(f'Could not save settings: {error}')
            return False

        self._snapshot_saved_state()
        self.error_label.hide()
        self.settings_applied.emit()
        return True

    def _snapshot_saved_state(self) -> None:
        self._saved_global_data = copy.deepcopy(self._global_data)
        self._saved_project_overrides = copy.deepcopy(self._project_overrides)
        self._saved_google_key = (
            self._google_api_key_edit.text().strip()
            if self._google_api_key_edit is not None
            else ''
        )

    def has_unsaved_changes(self) -> bool:
        if self._global_data != self._saved_global_data:
            return True
        if self._project_overrides != self._saved_project_overrides:
            return True
        if self._google_api_key_edit is not None:
            if self._google_api_key_edit.text().strip() != self._saved_google_key:
                return True
        return False

    def _confirm_discard_changes(self) -> bool:
        reply = QMessageBox.warning(
            self,
            'Unsaved changes',
            'You have unapplied settings changes. Discard them and close?',
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return reply == QMessageBox.StandardButton.Discard

    def reject(self) -> None:
        if self.has_unsaved_changes() and not self._confirm_discard_changes():
            return
        super().reject()

    def done(self, result: int) -> None:
        if self._aws_credentials_panel is not None:
            self._aws_credentials_panel.stop()
        super().done(result)

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def _on_apply(self) -> None:
        self.validate_and_save()

    def _on_ok(self) -> None:
        if self.validate_and_save():
            self.accept()
