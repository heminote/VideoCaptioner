from typing import Optional

from PyQt5.QtWidgets import QSizePolicy, QStackedWidget, QVBoxLayout, QWidget
from qfluentwidgets import InfoBar, InfoBarPosition, SegmentedWidget

from videocaptioner.core.constant import INFOBAR_DURATION_INFO
from videocaptioner.core.llm.context import generate_task_id
from videocaptioner.ui.common.config import cfg
from videocaptioner.ui.components.StepCountdownBar import StepCountdownBar
from videocaptioner.ui.task_factory import TaskFactory
from videocaptioner.ui.view.subtitle_interface import SubtitleInterface
from videocaptioner.ui.view.task_creation_interface import TaskCreationInterface
from videocaptioner.ui.view.transcription_interface import TranscriptionInterface
from videocaptioner.ui.view.video_synthesis_interface import VideoSynthesisInterface


class HomeInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._current_task_id: Optional[str] = None  # 当前流程的任务 ID

        # 设置对象名称和样式
        self.setObjectName("HomeInterface")
        self.setStyleSheet(
            """
            HomeInterface{background: white}
        """
        )

        # 创建分段控件和堆叠控件
        self.pivot = SegmentedWidget(self)
        self.pivot.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

        self.stackedWidget = QStackedWidget(self)
        self.vBoxLayout = QVBoxLayout(self)

        # 添加子界面
        self.task_creation_interface = TaskCreationInterface(self)
        self.transcription_interface = TranscriptionInterface(self)
        self.subtitle_optimization_interface = SubtitleInterface(self)
        self.video_synthesis_interface = VideoSynthesisInterface(self)

        self.addSubInterface(
            self.task_creation_interface, "TaskCreationInterface", self.tr("任务创建")
        )
        self.addSubInterface(
            self.transcription_interface, "TranscriptionInterface", self.tr("语音转录")
        )
        self.addSubInterface(
            self.subtitle_optimization_interface,
            "SubtitleInterface",
            self.tr("字幕优化与翻译"),
        )
        self.addSubInterface(
            self.video_synthesis_interface,
            "VideoSynthesisInterface",
            self.tr("字幕视频合成"),
        )

        self.vBoxLayout.addWidget(self.pivot)
        self.countdown_bar = StepCountdownBar(self)
        self.countdown_bar.cancelled.connect(self._on_countdown_cancelled)
        self.vBoxLayout.addWidget(self.countdown_bar)
        self.vBoxLayout.addWidget(self.stackedWidget)
        self.vBoxLayout.setContentsMargins(30, 10, 30, 30)

        self.stackedWidget.currentChanged.connect(self.onCurrentIndexChanged)
        self.stackedWidget.setCurrentWidget(self.task_creation_interface)
        self.pivot.setCurrentItem("TaskCreationInterface")

        self.task_creation_interface.finished.connect(self.switch_to_transcription)
        self.transcription_interface.finished.connect(
            self.switch_to_subtitle_optimization
        )
        self.subtitle_optimization_interface.finished.connect(
            self.switch_to_video_synthesis
        )

        # 倒计时期间手动点击页面上的开始按钮时，取消自动开始，避免重复执行
        for button in (
            self.transcription_interface.video_info_card.start_button,
            self.subtitle_optimization_interface.start_button,
            self.video_synthesis_interface.synthesize_button,
        ):
            button.clicked.connect(self.countdown_bar.discard)

    def switch_to_transcription(self, file_path):
        # 流程开始，生成新的 task_id
        self._current_task_id = generate_task_id()

        transcribe_task = TaskFactory.create_transcribe_task(
            file_path, need_next_task=True, task_id=self._current_task_id
        )
        self.transcription_interface.set_task(transcribe_task)
        self.stackedWidget.setCurrentWidget(self.transcription_interface)
        self.pivot.setCurrentItem("TranscriptionInterface")

        def start():
            # 倒计时期间可能修改了配置：按当前配置刷新任务参数
            fresh = TaskFactory.create_transcribe_task(
                file_path, need_next_task=True, task_id=transcribe_task.task_id
            )
            transcribe_task.transcribe_config = fresh.transcribe_config
            transcribe_task.output_path = fresh.output_path
            self.transcription_interface.process()

        self._schedule(self.tr("语音转录"), start)

    def switch_to_subtitle_optimization(self, file_path, video_path):
        # 继续使用同一个 task_id
        subtitle_task = TaskFactory.create_subtitle_task(
            file_path, video_path, need_next_task=True, task_id=self._current_task_id
        )
        self.subtitle_optimization_interface.set_task(subtitle_task)
        self.stackedWidget.setCurrentWidget(self.subtitle_optimization_interface)
        self.pivot.setCurrentItem("SubtitleInterface")

        def start():
            fresh = TaskFactory.create_subtitle_task(
                file_path, video_path, need_next_task=True, task_id=subtitle_task.task_id
            )
            subtitle_task.subtitle_config = fresh.subtitle_config
            subtitle_task.output_path = fresh.output_path
            self.subtitle_optimization_interface.process()

        self._schedule(self.tr("字幕优化与翻译"), start)

    def switch_to_video_synthesis(self, video_path, subtitle_path):
        # 继续使用同一个 task_id，流程结束后清空
        synthesis_task = TaskFactory.create_synthesis_task(
            video_path, subtitle_path, need_next_task=True, task_id=self._current_task_id
        )
        self._current_task_id = None  # 流程结束
        self.video_synthesis_interface.set_task(synthesis_task)
        self.stackedWidget.setCurrentWidget(self.video_synthesis_interface)
        self.pivot.setCurrentItem("VideoSynthesisInterface")

        def start():
            fresh = TaskFactory.create_synthesis_task(
                video_path, subtitle_path, need_next_task=True, task_id=synthesis_task.task_id
            )
            synthesis_task.synthesis_config = fresh.synthesis_config
            synthesis_task.output_path = fresh.output_path
            self.video_synthesis_interface.process()

        self._schedule(self.tr("字幕视频合成"), start)

    def _schedule(self, step_name: str, start) -> None:
        """按设置的倒计时自动开始下一步（0 秒表示立即开始）"""
        self.countdown_bar.schedule(step_name, int(cfg.auto_start_countdown.value), start)

    def _on_countdown_cancelled(self, step_name: str) -> None:
        InfoBar.info(
            self.tr("已取消自动开始"),
            self.tr("可在“{0}”页面手动开始").format(step_name),
            duration=INFOBAR_DURATION_INFO,
            position=InfoBarPosition.TOP,
            parent=self,
        )

    def addSubInterface(self, widget, objectName, text):
        # 添加子界面到堆叠控件和分段控件
        widget.setObjectName(objectName)
        self.stackedWidget.addWidget(widget)
        self.pivot.addItem(
            routeKey=objectName,
            text=text,
            onClick=lambda: self.stackedWidget.setCurrentWidget(widget),
        )

    def onCurrentIndexChanged(self, index):
        # 当堆叠控件的当前索引改变时，更新分段控件的当前项
        widget = self.stackedWidget.widget(index)
        if widget:
            self.pivot.setCurrentItem(widget.objectName())

    def closeEvent(self, event):
        # 关闭事件，关闭所有子界面
        self.task_creation_interface.close()
        self.transcription_interface.close()
        self.subtitle_optimization_interface.close()
        self.video_synthesis_interface.close()
        super().closeEvent(event)
