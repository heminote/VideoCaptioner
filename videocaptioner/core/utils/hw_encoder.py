"""硬字幕合成使用的视频编码器选择（CPU libx264 / NVIDIA NVENC）。

ffmpeg 即使在没有 NVIDIA 显卡或驱动过旧时也会列出 h264_nvenc，
因此可用性通过一次极小的真实编码来判断，结果在进程内缓存。
"""

import functools
import os
import subprocess
from typing import Callable, List, TypeVar

from videocaptioner.core.entities import VideoEncoderEnum
from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("hw_encoder")

T = TypeVar("T")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# x264 preset -> NVENC preset (p1 最快 ... p7 最慢/质量最好)
_NVENC_PRESET_MAP = {
    "ultrafast": "p1",
    "superfast": "p1",
    "veryfast": "p2",
    "faster": "p3",
    "fast": "p3",
    "medium": "p4",
    "slow": "p5",
    "slower": "p6",
    "veryslow": "p7",
}

# 中间文件（如圆角背景模式的分批 overlay）使用的近无损 CQ
INTERMEDIATE_NVENC_CQ = 14

# NVENC 的 CQ 刻度比 x264 CRF 宽松：实测 1080p60 素材上 cq = crf + 5 时 SSIM 基本一致
NVENC_CQ_OFFSET = 5


@functools.lru_cache(maxsize=None)
def nvenc_available(gpu: int = -1) -> bool:
    """通过一次 0.1 秒的测试编码检查 h264_nvenc 是否真正可用"""
    cmd = [
        "ffmpeg", "-hide_banner", "-v", "error",
        "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
        "-frames:v", "1", "-c:v", "h264_nvenc",
    ]
    if gpu >= 0:
        cmd += ["-gpu", str(gpu)]
    cmd += ["-f", "null", "-"]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=_NO_WINDOW,
        )
    except Exception as e:
        logger.warning(f"NVENC probe failed to run: {e}")
        return False
    if result.returncode != 0:
        logger.warning(f"NVENC not available (GPU {gpu}): {result.stderr.strip()[:400]}")
        return False
    return True


def list_nvidia_gpus() -> List[str]:
    """返回 NVIDIA GPU 名称列表（顺序与 nvidia-smi 一致），失败时返回空列表"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=_NO_WINDOW,
        )
    except Exception:
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def resolve_encoder(encoder: VideoEncoderEnum, gpu: int = -1) -> VideoEncoderEnum:
    """把 AUTO/NVENC 解析为实际可用的编码器（NVENC 不可用时回退 CPU）"""
    if encoder == VideoEncoderEnum.CPU:
        return VideoEncoderEnum.CPU
    if nvenc_available(gpu):
        return VideoEncoderEnum.NVENC
    logger.warning("NVENC unavailable, falling back to CPU (libx264)")
    return VideoEncoderEnum.CPU


def build_video_encode_args(
    encoder: VideoEncoderEnum,
    crf: int,
    preset: str,
    gpu: int = -1,
    nvenc_cq: int | None = None,
) -> List[str]:
    """构建视频编码参数。encoder 应为已解析的 CPU 或 NVENC

    NVENC 默认使用 crf + NVENC_CQ_OFFSET 作为 CQ，可通过 nvenc_cq 直接指定。
    """
    if encoder == VideoEncoderEnum.NVENC:
        cq = nvenc_cq if nvenc_cq is not None else min(51, crf + NVENC_CQ_OFFSET)
        args = [
            "-c:v", "h264_nvenc",
            "-preset", _NVENC_PRESET_MAP.get(preset, "p4"),
            "-rc", "vbr",
            "-cq", str(cq),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ]
        if gpu >= 0:
            args += ["-gpu", str(gpu)]
        return args
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", preset]


def build_hwaccel_args(
    encoder: VideoEncoderEnum, gpu: int = -1, cuda_decode: bool = False
) -> List[str]:
    """构建解码硬件加速参数（放在 -i 之前）

    NVENC 编码时总是使用 CUDA 解码；CPU 编码时仅在 cuda_decode 为 True 时使用（保持原有行为）。
    """
    if encoder != VideoEncoderEnum.NVENC and not cuda_decode:
        return []
    args = ["-hwaccel", "cuda"]
    if gpu >= 0:
        args += ["-hwaccel_device", str(gpu)]
    return args


def run_with_cpu_fallback(
    encoder: VideoEncoderEnum, render: Callable[[VideoEncoderEnum], T]
) -> T:
    """使用指定编码器执行 render；NVENC 失败时自动用 CPU 重试一次"""
    if encoder != VideoEncoderEnum.NVENC:
        return render(encoder)
    try:
        return render(VideoEncoderEnum.NVENC)
    except Exception as e:
        logger.warning(f"NVENC encoding failed ({e}), retrying with CPU (libx264)")
        return render(VideoEncoderEnum.CPU)
