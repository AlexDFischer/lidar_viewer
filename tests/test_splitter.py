import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from terrain.qt_viewer import (
    DeferredViewportSplitter, QApplication, QEvent, QPointF, Qt, QWidget, ViewportContainer,
)
try:
    from PySide6.QtGui import QMouseEvent
except ImportError:
    from PyQt6.QtGui import QMouseEvent


def _app():
    return QApplication.instance() or QApplication([])


class _TrackedViewport(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(240)
        self.resize_sizes = []
        self.paint_count = 0
        self._paint_deferred = False
        self._paint_pending = False

    def set_paint_deferred(self, deferred):
        self._paint_deferred = bool(deferred)

    def consume_deferred_paint(self):
        pending = self._paint_pending
        self._paint_pending = False
        return pending

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_sizes.append((self.width(), self.height()))

    def paintEvent(self, event):
        if self._paint_deferred:
            self._paint_pending = True
            return
        self.paint_count += 1
        super().paintEvent(event)


class _TrackedSidebar(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumWidth(300)
        self.resize_sizes = []
        self.paint_count = 0

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resize_sizes.append((self.width(), self.height()))

    def paintEvent(self, event):
        self.paint_count += 1
        super().paintEvent(event)


class SplitterResizeTests(unittest.TestCase):
    def setUp(self):
        self.app = _app()
        self.viewport = _TrackedViewport()
        self.container = ViewportContainer(self.viewport)
        self.sidebar = _TrackedSidebar()
        self.splitter = DeferredViewportSplitter(Qt.Orientation.Horizontal)
        self.splitter.setOpaqueResize(True)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        self.splitter.addWidget(self.container)
        self.splitter.addWidget(self.sidebar)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.dragging_changed.connect(self.container.set_resize_deferred)
        self.splitter.resize(1280, 800)
        self.splitter.setSizes([1280 - 348 - 6, 348])
        self.splitter.show()
        self.app.processEvents()

    def tearDown(self):
        self.splitter.close()
        self.app.processEvents()

    def _mouse_event(self, event_type, handle, local_pos, button, buttons):
        global_pos = QPointF(handle.mapToGlobal(local_pos.toPoint()))
        return QMouseEvent(
            event_type,
            local_pos,
            global_pos,
            button,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        )

    def test_sidebar_updates_while_dragging_but_viewport_waits_until_release(self):
        handle = self.splitter.handle(1)
        initial_viewport_width = self.viewport.width()
        initial_sidebar_width = self.sidebar.width()

        self.viewport.resize_sizes.clear()
        self.viewport.paint_count = 0
        self.sidebar.resize_sizes.clear()
        self.sidebar.paint_count = 0

        # Press on the divider handle.
        press = self._mouse_event(
            QEvent.Type.MouseButtonPress, handle, QPointF(3, 100),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
        )
        self.app.sendEvent(handle, press)
        self.app.processEvents()

        # Drag left (widen sidebar, narrow viewport), then drag right (narrow sidebar, widen viewport).
        for dx in (-80, -60, 100):
            move = self._mouse_event(
                QEvent.Type.MouseMove, handle, QPointF(3 + dx, 100),
                Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
            )
            self.app.sendEvent(handle, move)
            self.app.processEvents()

        # Sidebar updated live during the drag.
        self.assertGreaterEqual(len(self.sidebar.resize_sizes), 2)
        self.assertGreater(self.sidebar.paint_count, 0)
        self.assertNotEqual(self.sidebar.width(), initial_sidebar_width)

        # Viewport did NOT resize or repaint during the drag.
        self.assertEqual(self.viewport.resize_sizes, [])
        self.assertEqual(self.viewport.paint_count, 0)
        self.assertEqual(self.viewport.width(), initial_viewport_width)

        # Release the handle: viewport resizes once to match the container and repaints.
        release = self._mouse_event(
            QEvent.Type.MouseButtonRelease, handle, QPointF(3, 100),
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
        )
        self.app.sendEvent(handle, release)
        self.app.processEvents()

        self.assertEqual(len(self.viewport.resize_sizes), 1)
        self.assertEqual(self.viewport.width(), self.container.width())
        self.assertEqual(self.viewport.height(), self.container.height())
        self.assertGreater(self.viewport.paint_count, 0)

    def test_window_resize_updates_viewport_immediately(self):
        self.viewport.resize_sizes.clear()
        self.splitter.resize(1100, 700)
        self.app.processEvents()

        self.assertEqual(self.viewport.width(), self.container.width())
        self.assertEqual(self.viewport.height(), self.container.height())
        self.assertTrue(self.viewport.resize_sizes)

    def test_ungrab_mouse_restores_viewport_updates(self):
        handle = self.splitter.handle(1)
        press = self._mouse_event(
            QEvent.Type.MouseButtonPress, handle, QPointF(3, 100),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
        )
        self.app.sendEvent(handle, press)
        move = self._mouse_event(
            QEvent.Type.MouseMove, handle, QPointF(3 - 60, 100),
            Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
        )
        self.app.sendEvent(handle, move)
        self.app.processEvents()

        self.assertNotEqual(self.viewport.width(), self.container.width())

        self.app.sendEvent(handle, QEvent(QEvent.Type.UngrabMouse))
        self.app.processEvents()

        self.assertEqual(self.viewport.width(), self.container.width())


if __name__ == '__main__':
    unittest.main()
