"""Tests for hard-subtitle video encoder selection (CPU / NVENC with fallback)."""

import shutil
import subprocess

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import SubtitleLayoutEnum, VideoEncoderEnum
from videocaptioner.core.subtitle import ass_renderer
from videocaptioner.core.utils import hw_encoder


def test_nvenc_args_map_quality_preset_and_gpu():
    args = hw_encoder.build_video_encode_args(VideoEncoderEnum.NVENC, 23, "slow", gpu=1)

    assert args[args.index("-c:v") + 1] == "h264_nvenc"
    assert args[args.index("-preset") + 1] == "p5"
    assert args[args.index("-cq") + 1] == str(23 + hw_encoder.NVENC_CQ_OFFSET)
    assert args[args.index("-gpu") + 1] == "1"
    explicit = hw_encoder.build_video_encode_args(VideoEncoderEnum.NVENC, 23, "slow", nvenc_cq=14)
    assert explicit[explicit.index("-cq") + 1] == "14"


def test_cpu_args_unchanged_and_no_gpu_flag():
    args = hw_encoder.build_video_encode_args(VideoEncoderEnum.CPU, 28, "medium", gpu=1)

    assert args == ["-c:v", "libx264", "-crf", "28", "-preset", "medium"]


def test_hwaccel_args():
    assert hw_encoder.build_hwaccel_args(VideoEncoderEnum.CPU) == []
    assert hw_encoder.build_hwaccel_args(VideoEncoderEnum.CPU, cuda_decode=True) == ["-hwaccel", "cuda"]
    assert hw_encoder.build_hwaccel_args(VideoEncoderEnum.NVENC, gpu=1) == [
        "-hwaccel", "cuda", "-hwaccel_device", "1",
    ]


@pytest.mark.parametrize(
    "requested, available, expected",
    [
        (VideoEncoderEnum.AUTO, True, VideoEncoderEnum.NVENC),
        (VideoEncoderEnum.AUTO, False, VideoEncoderEnum.CPU),
        (VideoEncoderEnum.NVENC, False, VideoEncoderEnum.CPU),
        (VideoEncoderEnum.CPU, True, VideoEncoderEnum.CPU),
    ],
)
def test_resolve_encoder(monkeypatch, requested, available, expected):
    monkeypatch.setattr(hw_encoder, "nvenc_available", lambda gpu=-1: available)

    assert hw_encoder.resolve_encoder(requested) == expected


def test_run_with_cpu_fallback_retries_on_nvenc_failure():
    calls = []

    def render(enc):
        calls.append(enc)
        if enc == VideoEncoderEnum.NVENC:
            raise RuntimeError("nvenc boom")
        return "ok"

    assert hw_encoder.run_with_cpu_fallback(VideoEncoderEnum.NVENC, render) == "ok"
    assert calls == [VideoEncoderEnum.NVENC, VideoEncoderEnum.CPU]


def test_run_with_cpu_fallback_does_not_retry_cpu_failure():
    def render(enc):
        raise RuntimeError("cpu boom")

    with pytest.raises(RuntimeError, match="cpu boom"):
        hw_encoder.run_with_cpu_fallback(VideoEncoderEnum.CPU, render)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_render_ass_video_with_forced_nvenc_produces_output(tmp_path, monkeypatch):
    """Forces the NVENC path; on machines where NVENC can't encode it must fall back to CPU."""
    video = tmp_path / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=320x240:d=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    monkeypatch.setattr(ass_renderer, "resolve_encoder", lambda enc, gpu=-1: VideoEncoderEnum.NVENC)
    out = tmp_path / "out.mp4"

    ass_renderer.render_ass_video(
        video_path=str(video),
        asr_data=ASRData([ASRDataSeg("hello", 0, 900)]),
        output_path=str(out),
        style_str="",
        layout=SubtitleLayoutEnum.ONLY_ORIGINAL,
        video_encoder=VideoEncoderEnum.NVENC,
    )

    assert out.exists() and out.stat().st_size > 0
