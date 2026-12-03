from typing import List, Optional, Union

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon
from qfluentwidgets import ComboBox, SettingCard
from qfluentwidgets.common.config import ConfigItem, qconfig


class GpuSettingCard(SettingCard):
    """GPU 选择卡片：第一项为“自动”(-1)，其余为 GPU 序号"""

    def __init__(
        self,
        configItem: ConfigItem,
        icon: Union[str, QIcon],
        title: str,
        gpu_names: List[str],
        content: Optional[str] = None,
        auto_text: str = "自动",
        parent=None,
    ):
        super().__init__(icon, title, content, parent)
        self.configItem = configItem

        self.comboBox = ComboBox(self)
        self.comboBox.setMinimumWidth(220)
        self.comboBox.addItem(auto_text, userData=-1)
        for index, name in enumerate(gpu_names):
            self.comboBox.addItem(f"GPU {index}: {name}", userData=index)

        # 保留已保存但当前未检测到的 GPU 序号，避免静默丢失配置
        saved = int(qconfig.get(configItem))
        if saved >= len(gpu_names):
            self.comboBox.addItem(f"GPU {saved}", userData=saved)

        self.hBoxLayout.addWidget(self.comboBox, 0, Qt.AlignRight)  # type: ignore
        self.hBoxLayout.addSpacing(16)

        self.setValue(saved)
        self.comboBox.currentIndexChanged.connect(self._onIndexChanged)
        configItem.valueChanged.connect(self.setValue)

    def _onIndexChanged(self, index: int):
        qconfig.set(self.configItem, int(self.comboBox.itemData(index)))

    def setValue(self, value: int):
        for i in range(self.comboBox.count()):
            if self.comboBox.itemData(i) == value:
                self.comboBox.setCurrentIndex(i)
                return
