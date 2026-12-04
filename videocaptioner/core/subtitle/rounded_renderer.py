"""Rounded background subtitle renderer"""

import os
import re
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

from PIL import Image, ImageDraw

from videocaptioner.core.entities import (
    SubtitleBandConfig,
    SubtitleLayoutEnum,
    VideoAreaConfig,
    VideoEncoderEnum,
    VideoTrim,
)
from videocaptioner.core.utils.hw_encoder import (
    INTERMEDIATE_NVENC_CQ,
    build_hwaccel_args,
    build_video_encode_args,
    resolve_encoder,
    run_with_cpu_fallback,
)
from videocaptioner.core.utils.logger import setup_logger
from videocaptioner.core.utils.video_filters import (
    CLEAN_METADATA_ARGS,
    build_area_graph,
    build_band_graph,
    chain_graphs,
    output_size,
    probe_display_size,
    trim_asr_data,
    trim_input_args,
    trimmed_duration,
)

from .band import blurred_band_image, is_band_active, rounded_band_layout
from .font_utils import FontType, get_font
from .styles import RoundedBgStyle
from .text_utils import hex_to_rgba, wrap_text

if TYPE_CHECKING:
    from videocaptioner.core.asr.asr_data import ASRData

logger = setup_logger("subtitle.rounded")


def _get_video_info(video_path: str) -> Tuple[int, int, float]:
    """获取视频分辨率和时长"""
    result = subprocess.run(
        ["ffmpeg", "-i", video_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0),
    )

    # 解析分辨率
    width, height = 0, 0
    if match := re.search(r"Stream.*Video:.* (\d{2,5})x(\d{2,5})", result.stderr):
        width, height = int(match.group(1)), int(match.group(2))
    else:
        raise ValueError(f"Cannot get video resolution: {video_path}")

    # 解析时长
    duration = 0.0
    if match := re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr):
        h, m, s = match.groups()
        duration = int(h) * 3600 + int(m) * 60 + float(s)

    return width, height, duration


def render_text_block(
    draw: ImageDraw.ImageDraw,
    texts: List[str],
    font: FontType,
    center_x: int,
    top_y: float,
    style: RoundedBgStyle,
) -> float:
    """
    渲染多行文本块（共享圆角背景）

    Args:
        draw: PIL ImageDraw 对象
        texts: 文本行列表
        font: 字体对象
        center_x: 水平中心位置
        top_y: 顶部 y 坐标
        style: 样式配置

    Returns:
        背景框高度
    """
    if not texts:
        return 0

    bg_color = hex_to_rgba(style.bg_color)
    text_color = hex_to_rgba(style.text_color)

    # 计算All行的尺寸和垂直偏移
    line_sizes = []
    line_offsets = []
    for text in texts:
        bbox = font.getbbox(text)
        text_width = bbox[2] - bbox[0]
        # 如果有字符间距，需要加上额外的宽度
        if style.letter_spacing > 0 and len(text) > 1:
            text_width += style.letter_spacing * (len(text) - 1)
        line_sizes.append((text_width, bbox[3] - bbox[1]))
        line_offsets.append(bbox[1])  # 记录垂直偏移，用于居中对齐

    max_width = max(w for w, h in line_sizes)
    line_height = max(h for w, h in line_sizes)
    total_height = line_height * len(texts) + style.line_spacing * (len(texts) - 1)

    # 绘制共享背景
    bg_width = max_width + style.padding_h * 2
    bg_height = total_height + style.padding_v * 2
    bg_left = center_x - bg_width // 2
    bg_top = top_y

    draw.rounded_rectangle(
        [bg_left, bg_top, bg_left + bg_width, bg_top + bg_height],
        radius=style.corner_radius,
        fill=bg_color,
    )

    # 绘制文本（补偿字体垂直偏移）
    y = bg_top + style.padding_v
    for i, text in enumerate(texts):
        w, h = line_sizes[i]
        x = center_x - w // 2
        y_offset = line_offsets[i]
        text_y = y - y_offset  # 补偿垂直偏移，使文本视觉居中

        # 如果有字符间距，逐字符绘制
        if style.letter_spacing > 0 and len(text) > 1:
            current_x = x
            for char in text:
                draw.text((current_x, text_y), char, font=font, fill=text_color)
                char_width = font.getbbox(char)[2] - font.getbbox(char)[0]
                current_x += char_width + style.letter_spacing
        else:
            # 无字符间距，一次性绘制（性能更好）
            draw.text((x, text_y), text, font=font, fill=text_color)

        y += line_height + style.line_spacing

    return bg_height


def _layout_block(primary_text: str, secondary_text: str, width: int, style: RoundedBgStyle):
    """换行并计算字幕块高度，返回 (font, 主文本行, 副文本行, 总高度, 主副间距)"""
    font = get_font(style.font_size, style.font_name)

    # 换行处理（额外留 10% 边距防止文字贴边）
    extra_margin = int(width * 0.1)
    primary_lines = (
        wrap_text(primary_text, font, width, style.padding_h, extra_margin=extra_margin)
        if primary_text
        else []
    )
    secondary_lines = (
        wrap_text(secondary_text, font, width, style.padding_h, extra_margin=extra_margin)
        if secondary_text
        else []
    )

    def calc_block_height(lines: List[str]) -> float:
        if not lines:
            return 0
        bbox = font.getbbox("测试Ag")
        line_h = bbox[3] - bbox[1]
        return line_h * len(lines) + style.line_spacing * (len(lines) - 1) + style.padding_v * 2

    gap = style.line_spacing if primary_lines and secondary_lines else 0
    total_height = calc_block_height(primary_lines) + gap + calc_block_height(secondary_lines)
    return font, primary_lines, secondary_lines, total_height, gap


def measure_rounded_block(primary_text: str, secondary_text: str, width: int, style: RoundedBgStyle) -> float:
    """字幕块（含背景内边距）的总高度"""
    return _layout_block(primary_text, secondary_text, width, style)[3]


def render_subtitle_image(
    primary_text: str,
    secondary_text: str,
    width: int,
    height: int,
    style: RoundedBgStyle,
) -> Image.Image:
    """
    渲染单帧字幕图像（透明背景）

    Args:
        primary_text: 主字幕文本
        secondary_text: 副字幕文本
        width: 图像宽度
        height: 图像高度
        style: 样式配置

    Returns:
        PIL Image 对象（RGBA 格式）
    """
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    font, primary_lines, secondary_lines, total_height, gap = _layout_block(
        primary_text, secondary_text, width, style
    )
    center_x = width // 2

    # 从底部计算起始位置
    bottom_y = height - style.margin_bottom
    start_y = bottom_y - total_height

    # 渲染文本块
    current_y = start_y
    if primary_lines:
        h = render_text_block(draw, primary_lines, font, center_x, current_y, style)
        current_y += h + gap
    if secondary_lines:
        render_text_block(draw, secondary_lines, font, center_x, current_y, style)

    return image


def render_preview(
    primary_text: str,
    secondary_text: str = "",
    width: Optional[int] = None,
    height: Optional[int] = None,
    style: Optional[RoundedBgStyle] = None,
    bg_image_path: Optional[str] = None,
    reference_height: int = 720,
    band: Optional[SubtitleBandConfig] = None,
) -> str:
    """
    渲染圆角背景字幕预览图

    Args:
        primary_text: 主字幕文本
        secondary_text: 副字幕文本
        width: 图片宽度（None=从bg_image_path自动获取）
        height: 图片高度（None=从bg_image_path自动获取）
        style: 圆角背景样式（包含reference_height，会根据height自动缩放）
        bg_image_path: 背景图片路径
        reference_height: 参考高度（固定720P）
    Returns:
        生成的预览图路径
    """
    if style is None:
        style = RoundedBgStyle()

    # 加载或创建背景
    if bg_image_path and Path(bg_image_path).exists():
        background = Image.open(bg_image_path).convert("RGB")
        # 如果未提供尺寸，从图片获取
        if width is None or height is None:
            width, height = background.size
    else:
        # 没有背景图片，使用默认尺寸或提供的尺寸
        if width is None:
            width = 1920
        if height is None:
            height = 1080
        background = Image.new("RGB", (width, height), (20, 20, 20))

    # 确保 width 和 height 不为 None（类型收窄）
    assert width is not None and height is not None

    # 从样式中获取参考高度，根据图片高度自动缩放样式
    scale_factor = height / reference_height

    if scale_factor != 1.0:
        style = replace(
            style,
            font_size=int(style.font_size * scale_factor),
            corner_radius=int(style.corner_radius * scale_factor),
            padding_h=int(style.padding_h * scale_factor),
            padding_v=int(style.padding_v * scale_factor),
            margin_bottom=int(style.margin_bottom * scale_factor),
            line_spacing=int(style.line_spacing * scale_factor),
            letter_spacing=int(style.letter_spacing * scale_factor),
        )

    # 渲染字幕并叠加
    canvas_height = height
    if is_band_active(band):
        band_h, pad = rounded_band_layout([(primary_text, secondary_text)], style, width, height, band)  # type: ignore[arg-type]
        background = blurred_band_image(background, band_h)
        style = replace(style, margin_bottom=pad)
        canvas_height = height + band_h
    subtitle_img = render_subtitle_image(primary_text, secondary_text, width, canvas_height, style)
    background.paste(subtitle_img, (0, 0), subtitle_img)

    # 保存到临时目录
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".png", delete=False) as tmp_file:
        background.save(tmp_file, "PNG")
        return tmp_file.name


def render_rounded_video(
    video_path: str,
    asr_data: "ASRData",
    output_path: str,
    rounded_style: Optional[dict] = None,
    layout: SubtitleLayoutEnum = SubtitleLayoutEnum.ONLY_ORIGINAL,
    crf: int = 23,
    preset: str = "medium",
    progress_callback: Optional[Callable] = None,
    reference_height: int = 720,
    video_encoder: VideoEncoderEnum = VideoEncoderEnum.CPU,
    encoder_gpu: int = -1,
    video_area: Optional[VideoAreaConfig] = None,
    trim: Optional[VideoTrim] = None,
    subtitle_band: Optional[SubtitleBandConfig] = None,
) -> None:
    """
    渲染圆角背景字幕到视频（分批overlay方案）

    核心流程: 直接分批overlay字幕PNG到原视频
    每批50个字幕，避免FFmpeg文件数量限制

    Args:
        video_path: 输入视频路径
        asr_data: 字幕数据
        output_path: 输出视频路径
        rounded_style: 圆角背景样式配置字典
        layout: 字幕布局
        crf: 视频质量参数
        preset: FFmpeg编码预设
        progress_callback: 进度回调 (progress: int, message: str)
        reference_height: 参考高度（固定720P）
        video_encoder: 视频编码器（AUTO/NVENC 不可用或失败时回退 CPU）
        encoder_gpu: NVENC 使用的 GPU 序号，-1 为自动
        video_area: 画面区域处理（遮挡/裁剪），在叠加字幕前应用
        trim: 只输出视频的一段，字幕会相应平移
        subtitle_band: 在画面下方增加独立字幕区域（画布变高）
    """
    # 检查字幕数据
    if not asr_data or not asr_data.segments:
        raise ValueError("Empty subtitle data, cannot render video")

    # 检查布局合理性
    if layout == SubtitleLayoutEnum.ONLY_TRANSLATE:
        has_translation = any(
            seg.translated_text and seg.translated_text.strip() for seg in asr_data.segments
        )
        if not has_translation:
            layout = SubtitleLayoutEnum.ONLY_ORIGINAL
    elif (
        layout == SubtitleLayoutEnum.TRANSLATE_ON_TOP
        or layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP
    ):
        has_translation = any(
            seg.translated_text and seg.translated_text.strip() for seg in asr_data.segments
        )
        if not has_translation:
            layout = SubtitleLayoutEnum.ONLY_ORIGINAL

    # 获取视频信息；裁剪后按输出画面尺寸生成字幕图片
    src_width, src_height, video_duration = _get_video_info(video_path)
    if trim is not None and trim.is_active:
        asr_data = trim_asr_data(asr_data, trim)
        video_duration = trimmed_duration(trim, video_duration)
        logger.info(f"Trim: {trim.describe()} ({len(asr_data.segments)} subtitle lines)")
    display = probe_display_size(video_path)
    if display:
        src_width, src_height = display
    width, height = output_size(video_area, src_width, src_height)
    style = scaled_rounded_style(rounded_style, layout, height, reference_height)

    # 字幕带：画布在画面下方加高，字幕底部对齐在字幕带内
    canvas_height = height
    pre_graph = build_area_graph(video_area, src_width, src_height)
    if is_band_active(subtitle_band):
        texts = [layout_texts(seg.text, seg.translated_text, layout) for seg in asr_data.segments]
        band_h, pad = rounded_band_layout(texts, style, width, height, subtitle_band)  # type: ignore[arg-type]
        style = replace(style, margin_bottom=pad)
        canvas_height = height + band_h
        pre_graph = chain_graphs(pre_graph, build_band_graph(width, height, band_h))
        logger.info(f"Subtitle band: {band_h}px below video -> {width}x{canvas_height}")
    area_graph = f"[0:v]{pre_graph}[base]" if pre_graph else ""
    if video_area is not None and video_area.is_active:
        logger.info(f"Video area: {video_area.describe()} -> {width}x{height}")

    with tempfile.TemporaryDirectory(prefix="rounded_subtitle_") as temp_dir:
        temp_path = Path(temp_dir)

        # 步骤1: 生成All字幕PNG (0-30%)
        logger.debug(f"Generating subtitle PNGs图片（共{len(asr_data.segments)}个，布局: {layout.value}）")
        subtitle_frames = []

        for i, seg in enumerate(asr_data.segments):
            primary, secondary = layout_texts(seg.text, seg.translated_text, layout)

            # 渲染字幕图片
            img = render_subtitle_image(primary, secondary, width, canvas_height, style)
            png_path = temp_path / f"subtitle_{i:06d}.png"
            img.save(png_path, "PNG")

            # 记录时间戳
            start_time = seg.start_time / 1000.0
            end_time = seg.end_time / 1000.0
            subtitle_frames.append((start_time, end_time, png_path))

            # 进度回调
            if progress_callback:
                progress = int((i + 1) / len(asr_data.segments) * 30)
                progress_callback(progress, f"生成字幕图片 {i + 1}/{len(asr_data.segments)}")

        # 步骤2: 分批overlay到视频 (30-100%)
        if Path(output_path).suffix.lower() == ".webm":
            encoder = VideoEncoderEnum.CPU
        else:
            encoder = resolve_encoder(video_encoder, encoder_gpu)

        run_with_cpu_fallback(
            encoder,
            lambda enc: _overlay_batches(
                video_path,
                output_path,
                subtitle_frames,
                temp_path,
                video_duration,
                enc,
                encoder_gpu,
                crf,
                preset,
                progress_callback,
                area_graph,
                trim,
            ),
        )

        logger.debug("Video synthesis complete")


def layout_texts(text: str, translated: str, layout: SubtitleLayoutEnum) -> Tuple[str, str]:
    """根据布局返回 (上方主文本, 下方副文本)"""
    translated = translated or ""
    if layout == SubtitleLayoutEnum.ONLY_ORIGINAL:
        return text, ""
    if layout == SubtitleLayoutEnum.ONLY_TRANSLATE:
        return translated, ""
    if layout == SubtitleLayoutEnum.ORIGINAL_ON_TOP:
        return text, translated
    return translated, text  # TRANSLATE_ON_TOP


def scaled_rounded_style(
    rounded_style: Optional[dict],
    layout: SubtitleLayoutEnum,
    height: int,
    reference_height: int = 720,
) -> RoundedBgStyle:
    """构建按画面高度缩放的圆角背景样式"""
    style_config = dict(rounded_style or {})
    style_config["layout"] = layout
    style = RoundedBgStyle(**style_config)
    scale_factor = height / reference_height
    if scale_factor == 1.0:
        return style
    return replace(
        style,
        font_size=int(style.font_size * scale_factor),
        corner_radius=int(style.corner_radius * scale_factor),
        padding_h=int(style.padding_h * scale_factor),
        padding_v=int(style.padding_v * scale_factor),
        margin_bottom=int(style.margin_bottom * scale_factor),
        line_spacing=int(style.line_spacing * scale_factor),
        letter_spacing=int(style.letter_spacing * scale_factor),
    )


def _overlay_batches(
    video_path: str,
    output_path: str,
    subtitle_frames: List[Tuple[float, float, Path]],
    temp_path: Path,
    video_duration: float,
    encoder: VideoEncoderEnum,
    encoder_gpu: int,
    crf: int,
    preset: str,
    progress_callback: Optional[Callable],
    area_graph: str = "",
    trim: Optional[VideoTrim] = None,
) -> None:
    """分批将字幕 PNG overlay 到视频上（片段截取与画面区域只在第一批应用）"""
    trim_args = trim_input_args(trim)
    logger.debug(f"Overlaying subtitle batches onto video (encoder: {encoder.value})")
    logger.info(f"Video encoder: {encoder.value}")
    BATCH_SIZE = 50
    current_video = video_path
    # 片段内没有字幕时也要输出一次（仅截取/区域处理）
    total_batches = max(1, (len(subtitle_frames) + BATCH_SIZE - 1) // BATCH_SIZE)

    for batch_idx in range(total_batches):
        start_idx = batch_idx * BATCH_SIZE
        end_idx = min((batch_idx + 1) * BATCH_SIZE, len(subtitle_frames))
        batch_frames = subtitle_frames[start_idx:end_idx]

        # 构建overlay滤镜链（画面区域处理只在第一批应用，后续批次已是处理后的视频）
        input_args = [*(trim_args or [])] if batch_idx == 0 else []
        input_args += ["-i", current_video]
        filter_parts = []
        base_label = "[0:v]"
        if batch_idx == 0 and area_graph:
            filter_parts.append(area_graph)
            base_label = "[base]"
        if not batch_frames:
            filter_parts.append(f"{base_label}null[v0]")

        for local_idx, (start, end, png_path) in enumerate(batch_frames):
            input_args.extend(["-i", str(png_path)])
            prev = f"[v{local_idx}]" if local_idx > 0 else base_label
            curr = f"[{local_idx + 1}:v]"
            out = f"[v{local_idx + 1}]"
            filter_parts.append(
                f"{prev}{curr}overlay=0:0:enable='between(t,{start},{end})'{out}"
            )

        filter_complex = ";".join(filter_parts)
        final_output = f"[v{len(batch_frames)}]"

        # 判断是否是最后一批
        is_last_batch = batch_idx == total_batches - 1
        batch_output = (
            output_path if is_last_batch else temp_path / f"batch_{batch_idx:03d}.mp4"
        )

        # 中间批次: CPU 用无损 x264，NVENC 用近无损 CQ
        if encoder == VideoEncoderEnum.NVENC:
            if is_last_batch:
                video_args = build_video_encode_args(encoder, crf, preset, encoder_gpu)
            else:
                video_args = build_video_encode_args(
                    encoder, crf, "ultrafast", encoder_gpu, nvenc_cq=INTERMEDIATE_NVENC_CQ
                )
        else:
            video_args = [
                "-c:v", "libx264",
                "-preset", "ultrafast" if not is_last_batch else preset,
                "-crf", "0" if not is_last_batch else str(crf),
                "-pix_fmt", "yuv420p",
            ]

        logger.debug(f"Processing batch {batch_idx + 1}/{total_batches}（{len(batch_frames)}个字幕）")
        # 构建 ffmpeg Command
        # -t 参数强制保持原视频时长，防止因 overlay ended而截断视频
        cmd = [
            "ffmpeg",
            "-y",
            *build_hwaccel_args(encoder, encoder_gpu),
            *input_args,
            "-filter_complex",
            filter_complex,
            "-map",
            final_output,
            "-map",
            "0:a?",
            "-t",
            str(video_duration),  # 强制保持原视频时长
            *video_args,
            "-c:a",
            "copy",
            *CLEAN_METADATA_ARGS,
            str(batch_output),
        ]

        if batch_idx == 0 or is_last_batch:
            cmd_str = subprocess.list2cmdline(cmd)
            logger.debug(f"FFmpeg cmd: {cmd_str}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=(
                getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            ),
        )

        if result.returncode != 0:
            logger.error(f"批次 {batch_idx + 1} 失败: {result.stderr}")
            raise RuntimeError(f"Subtitle processing failed（批次 {batch_idx + 1}）")

        # 更新进度 (30-100%)
        if progress_callback:
            progress = 30 + int((batch_idx + 1) / total_batches * 70)
            progress_callback(progress, f"合成视频 {batch_idx + 1}/{total_batches}")

        # 更新当前视频
        current_video = str(batch_output)
