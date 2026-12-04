"""视频画面区域处理（裁剪 / 遮挡）的 FFmpeg 滤镜构建与帧工具。

区域坐标以源画面比例 (0-1) 保存，渲染时换算为像素：
先应用遮挡区域（源画面坐标），再裁剪，最后由调用方绘制字幕。
"""

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Tuple

from videocaptioner.core.entities import (
    AreaRect,
    CoverStyleEnum,
    VideoAreaConfig,
    VideoTrim,
)
from videocaptioner.core.utils.logger import setup_logger

if TYPE_CHECKING:
    from videocaptioner.core.asr.asr_data import ASRData

logger = setup_logger("video_filters")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# 区域最小边长（像素），保证模糊滤镜与 yuv420p 可用
MIN_REGION_PX = 16

# 合成输出不继承源视频的元数据：全局/轨道标签与章节。
# 章节不受 -ss/-t 截取影响，继承后会使输出容器时长仍为原视频时长。
CLEAN_METADATA_ARGS = ["-map_metadata", "-1", "-map_chapters", "-1"]


@dataclass
class PixelRect:
    x: int
    y: int
    w: int
    h: int


def _even(value: float) -> int:
    return int(value) // 2 * 2


def to_pixel_rect(rect: AreaRect, src_w: int, src_h: int) -> PixelRect:
    """比例坐标 -> 偶数像素坐标，并限制在画面内"""
    x = _even(max(0.0, min(rect.x, 1.0)) * src_w)
    y = _even(max(0.0, min(rect.y, 1.0)) * src_h)
    x = min(x, _even(src_w - MIN_REGION_PX))
    y = min(y, _even(src_h - MIN_REGION_PX))
    w = _even(max(0.0, rect.w) * src_w)
    h = _even(max(0.0, rect.h) * src_h)
    w = max(MIN_REGION_PX, min(w, _even(src_w - x)))
    h = max(MIN_REGION_PX, min(h, _even(src_h - y)))
    return PixelRect(x, y, w, h)


def output_size(area: Optional[VideoAreaConfig], src_w: int, src_h: int) -> Tuple[int, int]:
    """应用区域处理后的输出画面尺寸"""
    if area is None or not area.is_active or area.crop is None:
        return src_w, src_h
    r = to_pixel_rect(area.crop, src_w, src_h)
    return r.w, r.h


def _hex_color(color: str) -> str:
    value = color.strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        value = "000000"
    return f"0x{value.upper()}"


def build_area_graph(
    area: Optional[VideoAreaConfig],
    src_w: int,
    src_h: int,
    in_label: str = "",
    out_label: str = "",
) -> str:
    """构建区域处理滤镜图。

    无标签时返回可直接用于 -vf 的单输入单输出滤镜图（调用方可在末尾追加 ",ass=..."）；
    指定 in_label/out_label 时用于 -filter_complex。区域未启用时返回空字符串。
    """
    if area is None or not area.is_active:
        return ""

    graph: List[str] = []
    cur = in_label

    def append(f: str) -> None:
        nonlocal cur
        cur = f"{cur}{f}" if (not cur or cur.endswith("]")) else f"{cur},{f}"

    for i, cover in enumerate(area.covers):
        r = to_pixel_rect(cover.rect, src_w, src_h)
        if cover.style == CoverStyleEnum.FILL:
            opacity = max(0.0, min(cover.opacity, 1.0))
            append(
                f"drawbox=x={r.x}:y={r.y}:w={r.w}:h={r.h}:"
                f"color={_hex_color(cover.color)}@{opacity:.2f}:t=fill"
            )
        else:
            # boxblur 半径需小于色度平面短边的一半（yuv420 下即区域短边的 1/4）
            radius = max(1, min(int(cover.strength), min(r.w, r.h) // 4 - 1))
            append(f"split[va{i}][vb{i}]")
            graph.append(cur)
            graph.append(f"[vb{i}]crop={r.w}:{r.h}:{r.x}:{r.y},boxblur={radius}:2[vm{i}]")
            cur = f"[va{i}][vm{i}]overlay={r.x}:{r.y}"

    if area.crop is not None:
        r = to_pixel_rect(area.crop, src_w, src_h)
        append(f"crop={r.w}:{r.h}:{r.x}:{r.y}")

    if cur == in_label:
        append("null")
    graph.append(cur + out_label)
    return ";".join(graph)


def build_band_graph(width: int, video_h: int, band_h: int, in_label: str = "", out_label: str = "") -> str:
    """在画面下方拼接字幕带：取画面中部放大裁切为字幕带大小，模糊并压暗作为背景"""
    radius = max(1, min(40, band_h // 4 - 1, width // 4 - 1))
    return (
        f"{in_label}split[bandm][bandb];"
        f"[bandb]scale={width}:{band_h}:force_original_aspect_ratio=increase,"
        f"crop={width}:{band_h},boxblur={radius}:2,"
        f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.35:t=fill[bandbg];"
        f"[bandm][bandbg]vstack{out_label}"
    )


def chain_graphs(first: str, second: str) -> str:
    """串联两个无标签的单输入单输出滤镜图"""
    if not first:
        return second
    if not second:
        return first
    return f"{first},{second}"


def trim_input_args(trim: Optional[VideoTrim]) -> List[str]:
    """片段截取的输入参数（需放在对应 -i 之前，输出时间戳从 0 开始）"""
    if trim is None or not trim.is_active:
        return []
    args = ["-ss", f"{trim.start_ms / 1000:.3f}"]
    if trim.end_ms > trim.start_ms:
        args += ["-t", f"{(trim.end_ms - trim.start_ms) / 1000:.3f}"]
    return args


def trimmed_duration(trim: Optional[VideoTrim], full_duration_s: float) -> float:
    """截取后的输出时长（秒）"""
    if trim is None or not trim.is_active:
        return full_duration_s
    end_s = trim.end_ms / 1000 if trim.end_ms > 0 else full_duration_s
    if full_duration_s > 0:
        end_s = min(end_s, full_duration_s)
    return max(0.0, end_s - trim.start_ms / 1000)


def trim_asr_data(asr_data: "ASRData", trim: Optional[VideoTrim]) -> "ASRData":
    """保留与片段重叠的字幕，裁到片段范围内并平移到从 0 开始"""
    from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg

    if trim is None or not trim.is_active:
        return asr_data
    start = trim.start_ms
    end = trim.end_ms if trim.end_ms > 0 else None
    segments = []
    for seg in asr_data.segments:
        if seg.end_time <= start or (end is not None and seg.start_time >= end):
            continue
        new_start = max(seg.start_time, start) - start
        new_end = (min(seg.end_time, end) if end is not None else seg.end_time) - start
        if new_end > new_start:
            segments.append(ASRDataSeg(seg.text, new_start, new_end, translated_text=seg.translated_text))
    return ASRData(segments)


def probe_display_size(video_path: str) -> Optional[Tuple[int, int]]:
    """获取视频显示尺寸（考虑旋转元数据，与 FFmpeg 自动旋转后的画面一致）"""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height:stream_tags=rotate:stream_side_data=rotation",
                "-of", "json", video_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=_NO_WINDOW,
        )
        streams = json.loads(result.stdout or "{}").get("streams") or []
        if not streams:
            return None
        stream = streams[0]
        width, height = int(stream["width"]), int(stream["height"])
        rotation = 0.0
        for side in stream.get("side_data_list") or []:
            if "rotation" in side:
                rotation = float(side["rotation"])
        if not rotation and stream.get("tags", {}).get("rotate"):
            rotation = float(stream["tags"]["rotate"])
        if int(abs(rotation)) % 180 == 90:
            width, height = height, width
        return width, height
    except Exception as e:
        logger.warning(f"ffprobe failed to read video size: {e}")
        return None


def probe_duration(video_path: str) -> float:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video_path],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=_NO_WINDOW,
        )
        return float(result.stdout.strip() or 0)
    except Exception:
        return 0.0


def extract_frame(
    video_path: str,
    time_s: float,
    output_png: str,
    vf: str = "",
) -> bool:
    """在指定时间截取一帧（可选应用滤镜）为 PNG"""
    Path(output_png).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, time_s):.3f}", "-i", video_path]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-frames:v", "1", output_png]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        creationflags=_NO_WINDOW,
    )
    if result.returncode != 0 or not Path(output_png).exists():
        logger.error(f"Frame extraction failed: {result.stderr.strip()[:500]}")
        return False
    return True
