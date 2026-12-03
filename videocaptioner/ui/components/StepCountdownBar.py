"""工作流下一步自动开始前的倒计时提示条"""

from typing import Callable, Optional

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout
from qfluentwidgets import BodyLabel, CardWidget, IconWidget, PrimaryPushButton, PushButton
from qfluentwidgets import FluentIcon as FIF


class StepCountdownBar(CardWidget):
    """倒计时结束后执行回调；可立即开始、暂停/继续或取消"""

    cancelled = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._callback: Optional[Callable[[], None]] = None
        self._step_name = ""
        self._remaining = 0
        self._seconds = 0
        self._paused = False

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 8, 12, 8)
        layout.setSpacing(10)
        self.icon = IconWidget(FIF.STOP_WATCH, self)
        self.icon.setFixedSize(18, 18)
        self.label = BodyLabel(self)
        self.start_button = PrimaryPushButton(FIF.PLAY, self.tr("立即开始"), self)
        self.pause_button = PushButton(FIF.PAUSE, self.tr("暂停"), self)
        self.cancel_button = PushButton(FIF.CLOSE, self.tr("取消"), self)
        self.cancel_button.setToolTip(self.tr("取消自动开始，可稍后在该页面手动开始"))
        layout.addWidget(self.icon, 0, Qt.AlignVCenter)  # type: ignore
        layout.addWidget(self.label, 1)
        layout.addWidget(self.start_button)
        layout.addWidget(self.pause_button)
        layout.addWidget(self.cancel_button)

        self.start_button.clicked.connect(self.start_now)
        self.pause_button.clicked.connect(self.toggle_pause)
        self.cancel_button.clicked.connect(self.cancel)
        self.hide()

    @property
    def is_pending(self) -> bool:
        return self._callback is not None

    def schedule(self, step_name: str, seconds: int, callback: Callable[[], None]) -> None:
        """安排下一步；seconds <= 0 时立即执行。会替换尚未执行的上一个安排"""
        self._reset()
        if seconds <= 0:
            callback()
            return
        self._callback = callback
        self._step_name = step_name
        self._seconds = self._remaining = seconds
        self._paused = False
        self.pause_button.setText(self.tr("暂停"))
        self.pause_button.setIcon(FIF.PAUSE)
        self._update_label()
        self.show()
        self._timer.start()

    def start_now(self) -> None:
        callback = self._callback
        self._reset()
        if callback:
            callback()

    def toggle_pause(self) -> None:
        if not self.is_pending:
            return
        self._paused = not self._paused
        if self._paused:
            self._timer.stop()
            self.pause_button.setText(self.tr("继续"))
            self.pause_button.setIcon(FIF.PLAY)
        else:
            self._remaining = self._seconds
            self.pause_button.setText(self.tr("暂停"))
            self.pause_button.setIcon(FIF.PAUSE)
            self._timer.start()
        self._update_label()

    def cancel(self) -> None:
        step = self._step_name
        if self.is_pending:
            self._reset()
            self.cancelled.emit(step)

    def discard(self, *_) -> None:
        """静默取消尚未执行的安排（如用户已手动开始）"""
        self._reset()

    def _tick(self) -> None:
        self._remaining -= 1
        if self._remaining <= 0:
            self.start_now()
        else:
            self._update_label()

    def _update_label(self) -> None:
        if self._paused:
            text = self.tr("已暂停：{0}。调整好配置后点击“继续”或“立即开始”").format(self._step_name)
        else:
            text = self.tr("{0} 秒后开始：{1}。可在此期间调整配置").format(self._remaining, self._step_name)
        self.label.setText(text)

    def _reset(self) -> None:
        self._timer.stop()
        self._callback = None
        self._paused = False
        self.hide()
