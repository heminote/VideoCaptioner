"""Tests for video area (crop / cover) filters and rendering."""

import json
import shutil
import subprocess

import pytest

from videocaptioner.core.asr.asr_data import ASRData, ASRDataSeg
from videocaptioner.core.entities import (
    AreaRect,
    CoverRegion,
    CoverStyleEnum,
    SubtitleLayoutEnum,
    SubtitleRenderModeEnum,
    VideoAreaConfig,
)
from videocaptioner.core.utils.video_filters import (
    MIN_REGION_PX,
    build_area_graph,
    output_size,
    to_pixel_rect,
)


def test_inactive_area_builds_no_filter():
    assert build_area_graph(None, 1280, 720) == ""
    disabled = VideoAreaConfig(enabled=False, crop=AreaRect(0, 0, 0.5, 0.5))
    assert build_area_graph(disabled, 1280, 720) == ""
    assert output_size(disabled, 1280, 720) == (1280, 720)
    assert build_area_graph(VideoAreaConfig(enabled=True), 1280, 720) == ""


def test_pixel_rect_is_even_and_clamped():
    r = to_pixel_rect(AreaRect(0.3333, 0.777, 0.9, 0.5), 1281, 721)

    assert all(v % 2 == 0 for v in (r.x, r.y, r.w, r.h))
    assert r.x + r.w <= 1281 and r.y + r.h <= 721
    tiny = to_pixel_rect(AreaRect(0.999, 0.999, 0.0, 0.0), 1280, 720)
    assert tiny.w == MIN_REGION_PX and tiny.h == MIN_REGION_PX
    assert tiny.x + tiny.w <= 1280 and tiny.y + tiny.h <= 720


def test_graph_applies_covers_before_crop_and_caps_blur_radius():
    area = VideoAreaConfig(
        enabled=True,
        crop=AreaRect(0.25, 0.0, 0.5625, 1.0),
        covers=[
            CoverRegion(AreaRect(0.0, 0.8, 1.0, 0.2), CoverStyleEnum.FILL, "#ff0000", 0.5),
            CoverRegion(AreaRect(0.0, 0.0, 0.025, 0.04), CoverStyleEnum.BLUR, strength=50),
        ],
    )

    graph = build_area_graph(area, 1280, 720)

    assert graph.index("drawbox") < graph.index("boxblur") < graph.rindex("crop=720:720:320:0")
    assert "color=0xFF0000@0.50" in graph
    # 32x28 region -> radius must stay below a quarter of the short side
    assert "boxblur=6:2" in graph
    assert output_size(area, 1280, 720) == (720, 720)


def test_labeled_graph_for_filter_complex():
    area = VideoAreaConfig(enabled=True, crop=AreaRect(0, 0, 0.5, 0.5))

    graph = build_area_graph(area, 1280, 720, "[0:v]", "[base]")

    assert graph == "[0:v]crop=640:360:0:0[base]"


def test_area_config_dict_round_trip():
    area = VideoAreaConfig(
        enabled=True,
        crop=AreaRect(0.1, 0.2, 0.3, 0.4),
        covers=[CoverRegion(AreaRect(0, 0.8, 1, 0.2), CoverStyleEnum.FILL, "#123456", 0.7, 9)],
    )

    restored = VideoAreaConfig.from_dict(json.loads(json.dumps(area.to_dict())))

    assert restored == area
    assert VideoAreaConfig.from_dict(None) == VideoAreaConfig()
    assert VideoAreaConfig.from_dict({"covers": [{"style": "bogus"}]}).covers[0].style == CoverStyleEnum.BLUR


requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed"
)


def _probe(path) -> list:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["streams"]


@pytest.fixture
def sample_video(tmp_path):
    video = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:d=1",
         "-pix_fmt", "yuv420p", "-c:v", "libx264", str(video)],
        check=True,
    )
    return video


CROP_AND_FILL = VideoAreaConfig(
    enabled=True,
    crop=AreaRect(0.25, 0.0, 0.5, 1.0),
    covers=[CoverRegion(AreaRect(0.0, 0.0, 1.0, 0.2), CoverStyleEnum.FILL, "#ff0000")],
)


@requires_ffmpeg
@pytest.mark.parametrize("mode", list(SubtitleRenderModeEnum))
def test_hard_subtitle_render_applies_crop_and_cover(tmp_path, sample_video, mode):
    from PIL import Image

    from videocaptioner.core.utils.video_utils import add_subtitles_with_style

    out = tmp_path / f"out_{mode.name}.mp4"
    add_subtitles_with_style(
        str(sample_video), ASRData([ASRDataSeg("hello", 0, 900)]), str(out), mode,
        SubtitleLayoutEnum.ONLY_ORIGINAL, video_area=CROP_AND_FILL,
    )

    video = next(s for s in _probe(out) if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (320, 360)
    frame = tmp_path / "frame.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-frames:v", "1", str(frame)], check=True)
    r, g, b = Image.open(frame).convert("RGB").getpixel((160, 20))
    assert r > 200 and g < 60 and b < 60


@requires_ffmpeg
def test_soft_subtitle_reencodes_only_when_area_active(tmp_path, sample_video):
    from videocaptioner.core.utils.video_utils import add_subtitles

    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:00,900\nhello\n", encoding="utf-8")

    with_area = tmp_path / "area.mp4"
    add_subtitles(str(sample_video), str(srt), str(with_area), soft_subtitle=True, video_area=CROP_AND_FILL)
    without_area = tmp_path / "plain.mp4"
    add_subtitles(str(sample_video), str(srt), str(without_area), soft_subtitle=True)

    streams = _probe(with_area)
    assert {s["codec_type"] for s in streams} == {"video", "subtitle"}
    assert next((s["width"], s["height"]) for s in streams if s["codec_type"] == "video") == (320, 360)
    assert next((s["width"], s["height"]) for s in _probe(without_area) if s["codec_type"] == "video") == (640, 360)


@requires_ffmpeg
def test_area_preview_renders_output_size(tmp_path, sample_video):
    from PIL import Image

    from videocaptioner.core.subtitle.area_preview import render_area_preview

    out = tmp_path / "preview.png"
    ok = render_area_preview(
        str(sample_video), 0.5, str(out), CROP_AND_FILL, ASRData([ASRDataSeg("hello", 0, 900)])
    )

    assert ok
    assert Image.open(out).size == (320, 360)
