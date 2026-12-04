"""视频下方独立字幕区域（字幕带）：尺寸计算与预览辅助。

字幕带位于画面下方，画布高度 = 画面高度 + 字幕带高度；字幕底部对齐在字幕带内，
字号仍按画面高度缩放（不随画布变高而变大）。
"""

import re
from typing import Iterable, List, Optional, Tuple

from PIL import Image, ImageEnhance, ImageFilter

from videocaptioner.core.entities import SubtitleBandConfig, SubtitleLayoutEnum

from .ass_utils import parse_ass_info
from .font_utils import get_ass_to_pil_ratio, get_font
from .styles import RoundedBgStyle
from .text_utils import wrap_text

# ASS 默认左右边距（像素，未缩放）
_ASS_MARGIN_LR = 10


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


def band_padding(video_h: int) -> int:
    """字幕与字幕带边缘的间距"""
    return _even(max(8, video_h * 0.03))


def is_band_active(band: Optional[SubtitleBandConfig]) -> bool:
    return band is not None and band.enabled


def ass_texts_for_layout(text: str, translated: str, layout: SubtitleLayoutEnum) -> Tuple[str, str]:
    """与 ASRData.to_ass 一致：返回 (Default 样式文本, Secondary 样式文本)"""
    translated = translated or ""
    if layout == SubtitleLayoutEnum.ONLY_ORIGINAL:
        return text, ""
    if layout == SubtitleLayoutEnum.ONLY_TRANSLATE:
        return translated or text, ""
    if not translated.strip():
        return text, ""
    if layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP:
        return text, translated
    return translated, text  # TRANSLATE_ON_TOP


def _resolve_band_height(
    band: SubtitleBandConfig, video_h: int, content_heights: Iterable[float]
) -> Tuple[int, int]:
    """返回 (字幕带高度, 内边距)；手动高度优先，否则按最高的字幕块自动计算"""
    pad = band_padding(video_h)
    if band.height_percent > 0:
        return _even(max(video_h * band.height_percent / 100, 2 * pad + 16)), pad
    tallest = max(content_heights, default=0.0)
    if tallest <= 0:
        return _even(video_h * 0.15), pad
    auto = tallest + 2 * pad
    return _even(min(max(auto, video_h * 0.08), video_h)), pad


def _ass_line_count(text: str, font_name: str, font_size: float, spacing: float, max_width: int) -> int:
    ratio = get_ass_to_pil_ratio(font_name)
    font = get_font(max(1, int(round(font_size / ratio))), font_name)
    return sum(
        len(wrap_text(part, font, max_width, spacing=spacing)) if part.strip() else 1
        for part in text.split("\n")
    )


def ass_band_layout(
    texts: List[Tuple[str, str]],
    scaled_style_str: str,
    out_w: int,
    video_h: int,
    band: SubtitleBandConfig,
) -> Tuple[int, int]:
    """计算 ASS 字幕带高度。texts 为每条字幕的 (Default 文本, Secondary 文本)"""
    info = parse_ass_info(scaled_style_str + "\n[Events]\n")
    primary = info.get_style("Default")
    secondary = info.get_style("Secondary")
    max_width = out_w - 2 * _ASS_MARGIN_LR

    def block(top: str, bottom: str) -> float:
        h = 0.0
        for text, style in ((top, primary), (bottom, secondary)):
            if text and text.strip():
                lines = _ass_line_count(text, style.font_name, style.font_size, style.spacing, max_width)
                h += lines * style.font_size + 2 * style.outline
        return h

    return _resolve_band_height(band, video_h, (block(a, b) for a, b in texts))


def set_ass_margin_v(style_str: str, margin_v: int) -> str:
    """把所有 Style 行的 MarginV 设为指定像素值（Format 第 22 个字段）"""

    def repl(match: "re.Match") -> str:
        parts = match.group(0).split(",")
        if len(parts) >= 23:
            parts[21] = str(int(margin_v))
        return ",".join(parts)

    return re.sub(r"^Style:.*$", repl, style_str, flags=re.MULTILINE)


def rounded_band_layout(
    texts: List[Tuple[str, str]],
    style: RoundedBgStyle,
    out_w: int,
    video_h: int,
    band: SubtitleBandConfig,
) -> Tuple[int, int]:
    """计算圆角背景字幕带高度。texts 为每条字幕的 (主文本, 副文本)"""
    from .rounded_renderer import measure_rounded_block

    return _resolve_band_height(
        band, video_h, (measure_rounded_block(a, b, out_w, style) for a, b in texts)
    )


def blurred_band_image(frame: Image.Image, band_h: int) -> Image.Image:
    """预览用：把画面放大裁切成字幕带大小，模糊并压暗，拼接到画面下方"""
    w, h = frame.size
    scale = max(w / frame.width, band_h / frame.height)
    resized = frame.resize((max(w, int(frame.width * scale)), max(band_h, int(frame.height * scale))))
    left = (resized.width - w) // 2
    top = (resized.height - band_h) // 2
    strip = resized.crop((left, top, left + w, top + band_h)).filter(ImageFilter.GaussianBlur(radius=24))
    strip = ImageEnhance.Brightness(strip).enhance(0.65)
    canvas = Image.new(frame.mode, (w, h + band_h))
    canvas.paste(frame, (0, 0))
    canvas.paste(strip, (0, h))
    return canvas
