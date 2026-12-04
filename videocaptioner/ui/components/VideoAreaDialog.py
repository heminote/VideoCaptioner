"""画面区域（裁剪 / 遮挡）编辑对话框"""

import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from PyQt5.QtCore import QPointF, QRectF, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ColorPickerButton,
    ComboBox,
    CompactSpinBox,
    ListWidget,
    MessageBoxBase,
    PushButton,
    Slider,
    StrongBodyLabel,
    SwitchButton,
    ToggleButton,
)
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.core.entities import (
    AreaRect,
    CoverRegion,
    CoverStyleEnum,
    SubtitleRenderModeEnum,
    VideoAreaConfig,
)
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.video_filters import (
    MIN_REGION_PX,
    extract_frame,
    probe_display_size,
    probe_duration,
)

logger = setup_logger("video_area_dialog")

CROP_COLOR = QColor(0, 200, 255)
COVER_COLOR = QColor(255, 80, 80)
HANDLE_SIZE = 8

ASPECT_PRESETS = [("自由", None), ("16:9", 16 / 9), ("9:16", 9 / 16), ("1:1", 1.0), ("4:3", 4 / 3), ("3:4", 3 / 4)]


class _Region:
    """对话框内部的区域数据（比例坐标）"""

    def __init__(self, kind: str, rect: QRectF, cover: Optional[CoverRegion] = None):
        self.kind = kind  # "crop" | "cover"
        self.rect = rect
        self.cover = cover or CoverRegion(AreaRect(0, 0, 1, 1))


class FrameThread(QThread):
    """在后台截取帧或渲染预览，避免阻塞界面"""

    done = pyqtSignal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job

    def run(self):
        try:
            self.done.emit(self.job() or "")
        except Exception as e:
            logger.exception(f"Frame job failed: {e}")
            self.done.emit("")


class RegionCanvas(QWidget):
    """显示视频帧并可拖拽绘制/移动/缩放区域"""

    regionsChanged = pyqtSignal()
    selectionChanged = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(560, 340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.frame: Optional[QPixmap] = None
        self.preview: Optional[QPixmap] = None
        self.src_w, self.src_h = 1920, 1080
        self.regions: List[_Region] = []
        self.selected = -1
        self.crop_aspect: Optional[float] = None
        self._drag_mode = ""  # move | resize:<handle> | draw
        self._drag_start = QPointF()
        self._drag_rect = QRectF()

    # ---------- 坐标换算 ----------
    def image_rect(self) -> QRectF:
        if self.src_w <= 0 or self.src_h <= 0:
            return QRectF(self.rect())
        scale = min(self.width() / self.src_w, self.height() / self.src_h)
        w, h = self.src_w * scale, self.src_h * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def to_widget(self, r: QRectF) -> QRectF:
        img = self.image_rect()
        return QRectF(img.x() + r.x() * img.width(), img.y() + r.y() * img.height(),
                      r.width() * img.width(), r.height() * img.height())

    def to_norm(self, p: QPointF) -> QPointF:
        img = self.image_rect()
        x = (p.x() - img.x()) / max(img.width(), 1)
        y = (p.y() - img.y()) / max(img.height(), 1)
        return QPointF(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))

    # ---------- 状态 ----------
    def set_frame(self, pixmap: QPixmap):
        self.frame = pixmap
        self.preview = None
        self.update()

    def set_preview(self, pixmap: Optional[QPixmap]):
        self.preview = pixmap
        self.update()

    def select(self, index: int):
        self.selected = index
        self.update()

    def _min_norm(self) -> tuple[float, float]:
        return MIN_REGION_PX / max(self.src_w, 1), MIN_REGION_PX / max(self.src_h, 1)

    def normalize_rect(self, r: QRectF, region: _Region) -> QRectF:
        """限制在画面内、不小于最小尺寸，裁剪区域按比例锁定"""
        r = r.normalized()
        mw, mh = self._min_norm()
        w, h = max(r.width(), mw), max(r.height(), mh)
        if region.kind == "crop" and self.crop_aspect:
            h = w * self.src_w / (self.crop_aspect * self.src_h)
            if h > 1.0:
                h = 1.0
                w = h * self.crop_aspect * self.src_h / self.src_w
        w, h = min(w, 1.0), min(h, 1.0)
        x = min(max(r.x(), 0.0), 1.0 - w)
        y = min(max(r.y(), 0.0), 1.0 - h)
        return QRectF(x, y, w, h)

    def max_rect_for_aspect(self, aspect: float) -> QRectF:
        """画面内居中的最大指定比例区域"""
        if self.src_w / self.src_h > aspect:
            w = aspect * self.src_h / self.src_w
            return QRectF((1 - w) / 2, 0, w, 1)
        h = self.src_w / (aspect * self.src_h)
        return QRectF(0, (1 - h) / 2, 1, h)

    # ---------- 绘制 ----------
    def _handles(self, wr: QRectF) -> dict:
        cx, cy = wr.center().x(), wr.center().y()
        pts = {
            "tl": (wr.left(), wr.top()), "t": (cx, wr.top()), "tr": (wr.right(), wr.top()),
            "l": (wr.left(), cy), "r": (wr.right(), cy),
            "bl": (wr.left(), wr.bottom()), "b": (cx, wr.bottom()), "br": (wr.right(), wr.bottom()),
        }
        s = HANDLE_SIZE
        return {k: QRectF(x - s / 2, y - s / 2, s, s) for k, (x, y) in pts.items()}

    def paintEvent(self, e):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        img = self.image_rect()

        shown = self.preview or self.frame
        if shown is None:
            painter.setPen(QColor(200, 200, 200))
            painter.drawText(self.rect(), Qt.AlignCenter, self.tr("正在加载视频画面…"))
            return
        if self.preview is not None:
            # 预览图尺寸可能是裁剪后的画面，按自身比例居中显示
            scaled = shown.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawPixmap((self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2, scaled)
            return
        painter.drawPixmap(img.toRect(), shown)

        crop = next((r for r in self.regions if r.kind == "crop"), None)
        if crop is not None:
            path = QPainterPath()
            path.addRect(img)
            inner = QPainterPath()
            inner.addRect(self.to_widget(crop.rect))
            painter.fillPath(path.subtracted(inner), QColor(0, 0, 0, 150))

        cover_no = 0
        for i, region in enumerate(self.regions):
            wr = self.to_widget(region.rect)
            color = CROP_COLOR if region.kind == "crop" else COVER_COLOR
            if region.kind == "cover":
                cover_no += 1
                fill = QColor(color)
                fill.setAlpha(70)
                painter.fillRect(wr, fill)
                label = self.tr("遮挡 {0}").format(cover_no)
            else:
                label = self.tr("裁剪")
            pen = QPen(color, 3 if i == self.selected else 2, Qt.SolidLine if i == self.selected else Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(wr)
            # 标签带深色底，避免与画面/遮挡色混在一起
            metrics = painter.fontMetrics()
            tag = QRectF(wr.left(), wr.top(), metrics.horizontalAdvance(label) + 10, metrics.height() + 4)
            painter.fillRect(tag, QColor(0, 0, 0, 180))
            painter.setPen(color)
            painter.drawText(tag, Qt.AlignCenter, label)
            if i == self.selected:
                painter.setBrush(QColor(255, 255, 255))
                for h in self._handles(wr).values():
                    painter.drawRect(h)
                painter.setBrush(Qt.NoBrush)

    # ---------- 鼠标交互 ----------
    def _hit_handle(self, pos: QPointF) -> str:
        if not (0 <= self.selected < len(self.regions)):
            return ""
        for name, h in self._handles(self.to_widget(self.regions[self.selected].rect)).items():
            if h.adjusted(-3, -3, 3, 3).contains(pos):
                return name
        return ""

    def _hit_region(self, pos: QPointF) -> int:
        if 0 <= self.selected < len(self.regions) and self.to_widget(self.regions[self.selected].rect).contains(pos):
            return self.selected
        for i in reversed(range(len(self.regions))):
            if self.to_widget(self.regions[i].rect).contains(pos):
                return i
        return -1

    def mousePressEvent(self, e: QMouseEvent):
        if self.frame is None or e.button() != Qt.LeftButton:
            return
        self.preview = None
        pos = QPointF(e.pos())
        handle = self._hit_handle(pos)
        if handle:
            self._drag_mode = f"resize:{handle}"
        else:
            hit = self._hit_region(pos)
            if hit >= 0:
                if hit != self.selected:
                    self.selected = hit
                    self.selectionChanged.emit(hit)
                self._drag_mode = "move"
            elif 0 <= self.selected < len(self.regions):
                self._drag_mode = "draw"
            else:
                return
        self._drag_start = self.to_norm(pos)
        self._drag_rect = QRectF(self.regions[self.selected].rect)
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent):
        pos = QPointF(e.pos())
        if not self._drag_mode:
            handle = self._hit_handle(pos)
            cursors = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor, "tr": Qt.SizeBDiagCursor,
                       "bl": Qt.SizeBDiagCursor, "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor,
                       "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor}
            if handle:
                self.setCursor(cursors[handle])
            elif self._hit_region(pos) >= 0:
                self.setCursor(Qt.SizeAllCursor)
            else:
                self.setCursor(Qt.CrossCursor if self.selected >= 0 else Qt.ArrowCursor)
            return

        region = self.regions[self.selected]
        p = self.to_norm(pos)
        dx, dy = p.x() - self._drag_start.x(), p.y() - self._drag_start.y()
        r = QRectF(self._drag_rect)
        if self._drag_mode == "move":
            r.translate(dx, dy)
            r.moveLeft(min(max(r.left(), 0.0), 1.0 - r.width()))
            r.moveTop(min(max(r.top(), 0.0), 1.0 - r.height()))
            region.rect = r
        elif self._drag_mode == "draw":
            region.rect = self.normalize_rect(QRectF(self._drag_start, p), region)
        else:
            handle = self._drag_mode.split(":", 1)[1]
            if "l" in handle:
                r.setLeft(r.left() + dx)
            if "r" in handle:
                r.setRight(r.right() + dx)
            if "t" in handle:
                r.setTop(r.top() + dy)
            if "b" in handle:
                r.setBottom(r.bottom() + dy)
            region.rect = self.normalize_rect(r, region)
        self.regionsChanged.emit()
        self.update()

    def mouseReleaseEvent(self, e: QMouseEvent):
        self._drag_mode = ""


class VideoAreaDialog(MessageBoxBase):
    """编辑合成时的画面裁剪与遮挡区域"""

    def __init__(
        self,
        video_path: str,
        area: VideoAreaConfig,
        subtitle_path: str = "",
        render_mode: SubtitleRenderModeEnum = SubtitleRenderModeEnum.ASS_STYLE,
        layout=None,
        ass_style: str = "",
        rounded_style: Optional[dict] = None,
        show_subtitles: bool = True,
        band=None,
        parent=None,
    ):
        super().__init__(parent)
        self.band = band
        self.video_path = video_path
        self.subtitle_path = subtitle_path
        self.render_mode = render_mode
        self.layout_mode = layout
        self.ass_style = ass_style
        self.rounded_style = rounded_style
        self.show_subtitles = show_subtitles
        self.duration = 0.0
        self._threads: List[FrameThread] = []
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="vc_area_"))
        self._syncing = False

        self._build_ui()
        self._load_regions(area)
        self._connect()
        self._load_video_info()

    # ---------- 界面 ----------
    def _build_ui(self):
        self.widget.setMinimumWidth(1040)

        header = QHBoxLayout()
        header.addWidget(StrongBodyLabel(self.tr("画面区域（裁剪 / 遮挡）"), self))
        header.addStretch(1)
        header.addWidget(BodyLabel(self.tr("启用"), self))
        self.enable_switch = SwitchButton(self)
        self.enable_switch.setOnText(self.tr("开"))
        self.enable_switch.setOffText(self.tr("关"))
        header.addWidget(self.enable_switch)
        self.viewLayout.addLayout(header)

        hint = CaptionLabel(
            self.tr("遮挡：模糊或填充原有硬字幕、水印、台标；裁剪：只保留选中的画面区域。先遮挡再裁剪，字幕按最终画面布局。"),
            self,
        )
        hint.setWordWrap(True)
        self.viewLayout.addWidget(hint)

        body = QHBoxLayout()
        body.setSpacing(16)

        left = QVBoxLayout()
        self.canvas = RegionCanvas(self)
        left.addWidget(self.canvas, 1)
        time_row = QHBoxLayout()
        self.time_slider = Slider(Qt.Horizontal, self)
        self.time_slider.setRange(0, 1000)
        self.time_label = CaptionLabel("00:00", self)
        self.time_label.setMinimumWidth(80)
        self.preview_button = ToggleButton(FIF.VIEW, self.tr("预览效果"), self)
        time_row.addWidget(CaptionLabel(self.tr("画面时间"), self))
        time_row.addWidget(self.time_slider, 1)
        time_row.addWidget(self.time_label)
        time_row.addWidget(self.preview_button)
        left.addLayout(time_row)
        self.status_label = CaptionLabel("", self)
        left.addWidget(self.status_label)
        body.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(BodyLabel(self.tr("区域"), self))
        self.region_list = ListWidget(self)
        self.region_list.setFixedHeight(150)
        right.addWidget(self.region_list)

        row = QHBoxLayout()
        self.add_crop_button = PushButton(FIF.FIT_PAGE, self.tr("裁剪"), self)
        self.add_cover_button = PushButton(FIF.ADD, self.tr("遮挡"), self)
        self.delete_button = PushButton(FIF.DELETE, self.tr("删除"), self)
        for b in (self.add_crop_button, self.add_cover_button, self.delete_button):
            row.addWidget(b)
        right.addLayout(row)

        row = QHBoxLayout()
        self.bottom15_button = PushButton(self.tr("遮挡底部 15%"), self)
        self.bottom25_button = PushButton(self.tr("遮挡底部 25%"), self)
        row.addWidget(self.bottom15_button)
        row.addWidget(self.bottom25_button)
        right.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(BodyLabel(self.tr("裁剪比例"), self))
        self.aspect_combo = ComboBox(self)
        self.aspect_combo.addItems([name if name != "自由" else self.tr("自由") for name, _ in ASPECT_PRESETS])
        row.addWidget(self.aspect_combo, 1)
        right.addLayout(row)

        right.addWidget(BodyLabel(self.tr("选中区域（像素）"), self))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.spin_boxes = {}
        for i, key in enumerate(("x", "y", "w", "h")):
            spin = CompactSpinBox(self)
            spin.setRange(0, 16384)
            spin.setMinimumWidth(100)
            grid.addWidget(CaptionLabel(key.upper(), self), i // 2, (i % 2) * 2)
            grid.addWidget(spin, i // 2, (i % 2) * 2 + 1)
            self.spin_boxes[key] = spin
        right.addLayout(grid)

        self.cover_options = QWidget(self)
        cover_layout = QVBoxLayout(self.cover_options)
        cover_layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(BodyLabel(self.tr("遮挡方式"), self))
        self.style_combo = ComboBox(self)
        self.style_combo.addItems([self.tr("模糊"), self.tr("纯色填充")])
        row.addWidget(self.style_combo, 1)
        cover_layout.addLayout(row)
        row = QHBoxLayout()
        self.strength_label = BodyLabel(self.tr("模糊强度"), self)
        self.strength_spin = CompactSpinBox(self)
        self.strength_spin.setRange(1, 100)
        self.color_button = ColorPickerButton(QColor("#000000"), self.tr("填充颜色"), self)
        row.addWidget(self.strength_label)
        row.addWidget(self.strength_spin)
        row.addWidget(self.color_button)
        row.addStretch(1)
        cover_layout.addLayout(row)
        right.addWidget(self.cover_options)
        right.addStretch(1)

        right_widget = QWidget(self)
        right_widget.setLayout(right)
        right_widget.setFixedWidth(300)
        body.addWidget(right_widget)
        self.viewLayout.addLayout(body, 1)

        self.yesButton.setText(self.tr("保存"))
        self.cancelButton.setText(self.tr("取消"))

    def _connect(self):
        self.canvas.regionsChanged.connect(self._on_canvas_changed)
        self.canvas.selectionChanged.connect(self._on_canvas_selection)
        self.region_list.currentRowChanged.connect(self._on_list_selection)
        self.add_crop_button.clicked.connect(self._add_crop)
        self.add_cover_button.clicked.connect(lambda: self._add_cover(QRectF(0.1, 0.75, 0.8, 0.15)))
        self.bottom15_button.clicked.connect(lambda: self._add_cover(QRectF(0.0, 0.85, 1.0, 0.15)))
        self.bottom25_button.clicked.connect(lambda: self._add_cover(QRectF(0.0, 0.75, 1.0, 0.25)))
        self.delete_button.clicked.connect(self._delete_selected)
        self.aspect_combo.currentIndexChanged.connect(self._on_aspect_changed)
        for spin in self.spin_boxes.values():
            spin.valueChanged.connect(self._on_spin_changed)
        self.style_combo.currentIndexChanged.connect(self._on_cover_options_changed)
        self.strength_spin.valueChanged.connect(self._on_cover_options_changed)
        self.color_button.colorChanged.connect(self._on_cover_options_changed)
        self.time_slider.sliderReleased.connect(self._load_frame)
        self.time_slider.valueChanged.connect(self._update_time_label)
        self.preview_button.toggled.connect(self._on_preview_toggled)
        self.enable_switch.checkedChanged.connect(lambda _: self._refresh_list())

    # ---------- 数据转换 ----------
    def _load_regions(self, area: VideoAreaConfig):
        self.enable_switch.setChecked(area.enabled)
        regions = []
        if area.crop is not None:
            c = area.crop
            regions.append(_Region("crop", QRectF(c.x, c.y, c.w, c.h)))
        for cover in area.covers:
            r = cover.rect
            regions.append(_Region("cover", QRectF(r.x, r.y, r.w, r.h), cover))
        self.canvas.regions = regions
        self._refresh_list(select=0 if regions else -1)

    def get_area(self) -> VideoAreaConfig:
        crop = None
        covers = []
        for region in self.canvas.regions:
            r = region.rect
            rect = AreaRect(round(r.x(), 5), round(r.y(), 5), round(r.width(), 5), round(r.height(), 5))
            if region.kind == "crop":
                crop = rect
            else:
                region.cover.rect = rect
                covers.append(region.cover)
        return VideoAreaConfig(enabled=self.enable_switch.isChecked(), crop=crop, covers=covers)

    # ---------- 列表/选择 ----------
    def _refresh_list(self, select: Optional[int] = None):
        self._syncing = True
        current = self.canvas.selected if select is None else select
        self.region_list.clear()
        cover_no = 0
        for region in self.canvas.regions:
            if region.kind == "crop":
                self.region_list.addItem(self.tr("裁剪区域"))
            else:
                cover_no += 1
                style = self.tr("模糊") if region.cover.style == CoverStyleEnum.BLUR else self.tr("填充")
                self.region_list.addItem(self.tr("遮挡 {0}（{1}）").format(cover_no, style))
        self._syncing = False
        current = min(current, len(self.canvas.regions) - 1)
        self.region_list.setCurrentRow(current)
        self.canvas.select(current)
        has_crop = any(r.kind == "crop" for r in self.canvas.regions)
        self.add_crop_button.setEnabled(not has_crop)
        self.aspect_combo.setEnabled(has_crop)
        self._sync_editor()

    def _on_list_selection(self, row: int):
        if self._syncing:
            return
        self.canvas.select(row)
        self._sync_editor()

    def _on_canvas_selection(self, index: int):
        self._syncing = True
        self.region_list.setCurrentRow(index)
        self._syncing = False
        self._sync_editor()

    def _selected(self) -> Optional[_Region]:
        i = self.canvas.selected
        return self.canvas.regions[i] if 0 <= i < len(self.canvas.regions) else None

    def _sync_editor(self):
        """把选中区域的数值同步到右侧编辑控件"""
        region = self._selected()
        self._syncing = True
        for key, spin in self.spin_boxes.items():
            spin.setEnabled(region is not None)
        self.delete_button.setEnabled(region is not None)
        if region is not None:
            r = region.rect
            sw, sh = self.canvas.src_w, self.canvas.src_h
            self.spin_boxes["x"].setRange(0, sw)
            self.spin_boxes["y"].setRange(0, sh)
            self.spin_boxes["w"].setRange(MIN_REGION_PX, sw)
            self.spin_boxes["h"].setRange(MIN_REGION_PX, sh)
            self.spin_boxes["x"].setValue(round(r.x() * sw))
            self.spin_boxes["y"].setValue(round(r.y() * sh))
            self.spin_boxes["w"].setValue(round(r.width() * sw))
            self.spin_boxes["h"].setValue(round(r.height() * sh))
        is_cover = region is not None and region.kind == "cover"
        self.cover_options.setVisible(is_cover)
        if is_cover:
            cover = region.cover  # type: ignore[union-attr]
            self.style_combo.setCurrentIndex(0 if cover.style == CoverStyleEnum.BLUR else 1)
            self.strength_spin.setValue(cover.strength)
            self.color_button.setColor(QColor(cover.color))
            blur = cover.style == CoverStyleEnum.BLUR
            self.strength_label.setVisible(blur)
            self.strength_spin.setVisible(blur)
            self.color_button.setVisible(not blur)
        self._syncing = False

    # ---------- 编辑 ----------
    def _add_crop(self):
        aspect = ASPECT_PRESETS[self.aspect_combo.currentIndex()][1]
        rect = self.canvas.max_rect_for_aspect(aspect) if aspect else QRectF(0.1, 0.1, 0.8, 0.8)
        self.canvas.regions.insert(0, _Region("crop", rect))
        self._after_edit(select=0)

    def _add_cover(self, rect: QRectF):
        self.canvas.regions.append(_Region("cover", rect, CoverRegion(AreaRect(0, 0, 1, 1))))
        self._after_edit(select=len(self.canvas.regions) - 1)

    def _delete_selected(self):
        i = self.canvas.selected
        if 0 <= i < len(self.canvas.regions):
            del self.canvas.regions[i]
            self._after_edit(select=max(0, i - 1) if self.canvas.regions else -1)

    def _after_edit(self, select: Optional[int] = None):
        if self.canvas.regions and not self.enable_switch.isChecked():
            self.enable_switch.setChecked(True)
        self.preview_button.setChecked(False)
        self._refresh_list(select)
        self.canvas.update()

    def _on_aspect_changed(self, index: int):
        aspect = ASPECT_PRESETS[index][1]
        self.canvas.crop_aspect = aspect
        crop = next((r for r in self.canvas.regions if r.kind == "crop"), None)
        if crop is not None and aspect:
            crop.rect = self.canvas.max_rect_for_aspect(aspect)
            self._on_canvas_changed()
            self.canvas.update()

    def _on_spin_changed(self, _value: int):
        region = self._selected()
        if self._syncing or region is None:
            return
        sw, sh = self.canvas.src_w, self.canvas.src_h
        s = self.spin_boxes
        rect = QRectF(s["x"].value() / sw, s["y"].value() / sh, s["w"].value() / sw, s["h"].value() / sh)
        region.rect = self.canvas.normalize_rect(rect, region)
        self.preview_button.setChecked(False)
        self.canvas.update()
        self._sync_editor()

    def _on_cover_options_changed(self, *_):
        region = self._selected()
        if self._syncing or region is None or region.kind != "cover":
            return
        region.cover.style = CoverStyleEnum.BLUR if self.style_combo.currentIndex() == 0 else CoverStyleEnum.FILL
        region.cover.strength = self.strength_spin.value()
        region.cover.color = self.color_button.color.name()
        self.preview_button.setChecked(False)
        self._refresh_list()

    def _on_canvas_changed(self):
        self.preview_button.setChecked(False)
        self._sync_editor()

    # ---------- 视频帧 ----------
    def _current_time(self) -> float:
        return self.duration * self.time_slider.value() / 1000

    def _update_time_label(self, *_):
        t = int(self._current_time())
        self.time_label.setText(f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}")

    def _run(self, job, callback):
        thread = FrameThread(job, self)
        thread.done.connect(callback)
        thread.finished.connect(lambda: self._threads.remove(thread) if thread in self._threads else None)
        self._threads.append(thread)
        thread.start()

    def _load_video_info(self):
        self.status_label.setText(self.tr("正在读取视频…"))

        def job():
            size = probe_display_size(self.video_path)
            self.duration = probe_duration(self.video_path)
            if size:
                self.canvas.src_w, self.canvas.src_h = size
            return "ok" if size else ""

        def done(result: str):
            if not result:
                self.status_label.setText(self.tr("无法读取视频，请检查文件"))
                return
            self.time_slider.setValue(300 if self.duration > 10 else 0)
            self._update_time_label()
            self._sync_editor()
            self._load_frame()

        self._run(job, done)

    def _load_frame(self):
        self.preview_button.setChecked(False)
        t = self._current_time()
        out = str(self._tmp_dir / f"frame_{int(t * 1000)}.png")
        self.status_label.setText(self.tr("正在截取画面…"))

        def done(path: str):
            if not path:
                self.status_label.setText(self.tr("截取画面失败"))
                return
            pixmap = QPixmap(path)
            self.canvas.src_w, self.canvas.src_h = pixmap.width(), pixmap.height()
            self.canvas.set_frame(pixmap)
            self.status_label.setText(
                self.tr("源画面 {0}×{1}。拖动绘制或调整选中区域").format(pixmap.width(), pixmap.height())
            )

        self._run(lambda: out if extract_frame(self.video_path, t, out) else "", done)

    def _on_preview_toggled(self, checked: bool):
        if not checked:
            self.canvas.set_preview(None)
            return
        from videocaptioner.core.asr.asr_data import ASRData
        from videocaptioner.core.subtitle.area_preview import render_area_preview

        area = self.get_area()
        area.enabled = True
        t = self._current_time()
        out = str(self._tmp_dir / f"preview_{int(t * 1000)}.png")
        self.status_label.setText(self.tr("正在生成预览…"))

        def job():
            asr_data = None
            if self.subtitle_path and Path(self.subtitle_path).exists():
                try:
                    asr_data = ASRData.from_subtitle_file(self.subtitle_path)
                except Exception as e:
                    logger.warning(f"Cannot load subtitle for preview: {e}")
            kwargs = {"layout": self.layout_mode} if self.layout_mode is not None else {}
            ok = render_area_preview(
                self.video_path, t, out, area, asr_data, self.render_mode,
                ass_style=self.ass_style, rounded_style=self.rounded_style,
                show_subtitles=self.show_subtitles, band=self.band, **kwargs,
            )
            return out if ok else ""

        def done(path: str):
            if not self.preview_button.isChecked():
                return
            if not path:
                self.status_label.setText(self.tr("预览生成失败"))
                self.preview_button.setChecked(False)
                return
            pixmap = QPixmap(path)
            self.canvas.set_preview(pixmap)
            self.status_label.setText(self.tr("预览：输出画面 {0}×{1}。再次点击返回编辑").format(pixmap.width(), pixmap.height()))

        self._run(job, done)

    def done(self, code):
        for thread in list(self._threads):
            thread.wait(5000)
        shutil.rmtree(self._tmp_dir, ignore_errors=True)
        super().done(code)
