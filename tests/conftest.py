"""Keep test imports isolated from deployment bindings in the local .env."""

import os
import pytest


# Several configuration modules are intentionally resolved at import time.
# Earlier test imports may load the operator's .env, so pin the entire pytest
# process to loopback before collection. Tests for remote binding explicitly
# override these values and verify the bearer-token requirement.
os.environ["API_HOST"] = "127.0.0.1"
os.environ["ML_HOST"] = "127.0.0.1"
os.environ.pop("SURVEILLANCE_API_TOKEN", None)
# Offline tests use synthetic settings, never the operator's site credentials.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ.pop("CAMERA_CONFIG", None)
for _name in tuple(os.environ):
    if (_name.startswith("CAM_") and (_name.endswith("_URI") or "_RTSP_" in _name)) or _name in {"SURVEILLANCE_RTSP_USERNAME", "SURVEILLANCE_RTSP_PASSWORD"}:
        os.environ.pop(_name, None)


@pytest.fixture
def wait_for_qt_paint_ack():
    """Wait for a real widget paint event satisfying a caller's identity check.

    QApplication.processEvents() only drains events already queued; it does not
    prove that a newly supplied frame made it through QWidget.paintEvent. The
    test waiter observes QEvent.Paint and then checks the widget's post-paint
    evidence, with a bounded event-loop timeout rather than a sleep.
    """
    def wait(widget, acknowledged, timeout_ms=2000):
        from PySide6.QtCore import QEvent, QEventLoop, QObject, QTimer

        if acknowledged():
            return True

        class PaintEventWaiter(QObject):
            def __init__(self):
                super().__init__()
                self.loop = QEventLoop()
                self.timeout = QTimer(self)
                self.timeout.setSingleShot(True)
                self.timeout.timeout.connect(self.loop.quit)

            def eventFilter(self, watched, event):  # noqa: N802
                if watched is widget and event.type() == QEvent.Type.Paint:
                    # The filter runs before paintEvent. Check the evidence
                    # after the widget's paint handler has returned.
                    QTimer.singleShot(0, self.check_after_paint)
                return False

            def check_after_paint(self):
                if acknowledged():
                    self.loop.quit()

        waiter = PaintEventWaiter()
        widget.installEventFilter(waiter)
        waiter.timeout.start(timeout_ms)
        if not acknowledged():
            waiter.loop.exec()
        widget.removeEventFilter(waiter)
        waiter.timeout.stop()
        return bool(acknowledged())

    return wait
