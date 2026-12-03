"""画面区域（裁剪/遮挡）+ 字幕的单帧预览"""

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PIL import Image

from videocaptioner.core.entities import (
    SubtitleLayoutEnum,
    SubtitleRenderModeEnum,
    VideoAreaConfig,
)
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.video_filters import (
    build_area_graph,
    extract_frame,
    output_size,
    probe_display_size,
)

from .ass_renderer import ass_filter, build_ass_subtitle_file
from .rounded_renderer import layout_texts, render_subtitle_image, scaled_rounded_style

if TYPE_CHECKING:
    from videocaptioner.core.asr.asr_data import ASRData

logger = setup_logger("subtitle.area_preview")

SAMPLE_TEXT = ("字幕预览 Subtitle preview", "Subtitle preview 字幕预览")


def _pick_texts(asr_data: Optional["ASRData"], time_s: float) -> tuple[str, str]:
    """取预览时间点的字幕；该时间没有字幕时取最近的一条"""
    if asr_data is None or not asr_data.segments:
        return SAMPLE_TEXT
    t_ms = time_s * 1000
    seg = min(
        asr_data.segments,
        key=lambda s: 0 if s.start_time <= t_ms <= s.end_time else min(
            abs(s.start_time - t_ms), abs(s.end_time - t_ms)
        ),
    )
    return seg.text, seg.translated_text


def render_area_preview(
    video_path: str,
    time_s: float,
    output_png: str,
    area: Optional[VideoAreaConfig],
    asr_data: Optional["ASRData"] = None,
    render_mode: SubtitleRenderModeEnum = SubtitleRenderModeEnum.ASS_STYLE,
    layout: SubtitleLayoutEnum = SubtitleLayoutEnum.ORIGINAL_ON_TOP,
    ass_style: str = "",
    rounded_style: Optional[dict] = None,
    show_subtitles: bool = True,
    reference_height: int = 720,
) -> bool:
    """在 time_s 处渲染一帧：应用画面区域处理，并按当前样式叠加字幕"""
    size = probe_display_size(video_path)
    if not size:
        logger.error("Cannot read video size for preview")
        return False
    src_w, src_h = size
    out_w, out_h = output_size(area, src_w, src_h)
    area_graph = build_area_graph(area, src_w, src_h)
    text, translated = _pick_texts(asr_data, time_s)

    if not show_subtitles or render_mode == SubtitleRenderModeEnum.ROUNDED_BG:
        if not extract_frame(video_path, time_s, output_png, area_graph):
            return False
        if show_subtitles:
            style = scaled_rounded_style(rounded_style, layout, out_h, reference_height)
            primary, secondary = layout_texts(text, translated, layout)
            with Image.open(output_png) as frame:
                base = frame.convert("RGBA")
            overlay = render_subtitle_image(primary, secondary, base.width, base.height, style)
            base.alpha_composite(overlay)
            base.convert("RGB").save(output_png, "PNG")
        return True

    from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg

    # -ss 在 -i 之前时输出时间从 0 开始，因此字幕从 0 秒开始显示
    preview_data = ASRData([ASRDataSeg(text, 0, 10_000, translated_text=translated or "")])
    temp_ass, processed_ass = build_ass_subtitle_file(
        preview_data, ass_style, layout, out_w, out_h, reference_height
    )
    try:
        vf = ass_filter(processed_ass)
        if area_graph:
            vf = f"{area_graph},{vf}"
        return extract_frame(video_path, time_s, output_png, vf)
    finally:
        Path(temp_ass).unlink(missing_ok=True)
        if processed_ass != temp_ass:
            Path(processed_ass).unlink(missing_ok=True)
