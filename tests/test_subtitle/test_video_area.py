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
    VideoTrim,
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


def test_trim_shifts_and_clips_subtitles():
    from videocaptioner.core.utils.video_filters import trim_asr_data

    data = ASRData([
        ASRDataSeg("before", 0, 900),
        ASRDataSeg("straddles start", 900, 1500, translated_text="t"),
        ASRDataSeg("inside", 1600, 2000),
        ASRDataSeg("straddles end", 2800, 3500),
        ASRDataSeg("after", 3600, 4000),
    ])

    result = trim_asr_data(data, VideoTrim(start_ms=1000, end_ms=3000))

    assert [(s.text, s.start_time, s.end_time) for s in result.segments] == [
        ("straddles start", 0, 500), ("inside", 600, 1000), ("straddles end", 1800, 2000),
    ]
    assert result.segments[0].translated_text == "t"
    open_ended = trim_asr_data(data, VideoTrim(start_ms=3000))
    assert [(s.text, s.start_time) for s in open_ended.segments] == [("straddles end", 0), ("after", 600)]
    assert trim_asr_data(data, VideoTrim()) is data


def test_trim_input_args_and_duration():
    from videocaptioner.core.utils.video_filters import trim_input_args, trimmed_duration

    assert trim_input_args(VideoTrim()) == []
    assert trim_input_args(VideoTrim(1500, 4000)) == ["-ss", "1.500", "-t", "2.500"]
    assert trim_input_args(VideoTrim(1500, 0)) == ["-ss", "1.500"]
    assert trimmed_duration(VideoTrim(1500, 0), 10.0) == pytest.approx(8.5)
    assert trimmed_duration(VideoTrim(1000, 99_000), 10.0) == pytest.approx(9.0)


def _duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(out.strip())


@pytest.fixture
def long_video(tmp_path):
    video = tmp_path / "long.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=6",
         "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "250", str(video)],
        check=True,
    )
    return video


@pytest.fixture
def chaptered_video(tmp_path, long_video):
    """6 秒视频 + 3 个章节 + 全局/轨道标签，模拟 YouTube 下载的视频"""
    meta = tmp_path / "chapters.txt"
    meta.write_text(
        ";FFMETADATA1\n"
        + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={i * 2000}\nEND={(i + 1) * 2000}\ntitle=Part {i}\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )
    video = tmp_path / "chaptered.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(long_video), "-f", "ffmetadata", "-i", str(meta),
         "-map", "0", "-map_chapters", "1", "-c", "copy",
         "-metadata", "title=Source Title", "-metadata", "artist=Source Artist",
         "-metadata:s:v:0", "handler_name=Source Handler", str(video)],
        check=True,
    )
    return video


def _metadata(path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_chapters", "-show_entries",
         "format=duration:format_tags:stream=codec_type,duration:stream_tags", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


@requires_ffmpeg
@pytest.mark.parametrize("trim", [None, VideoTrim(start_ms=1000, end_ms=3000)])
@pytest.mark.parametrize("mode", [*SubtitleRenderModeEnum, "soft"])
def test_output_does_not_inherit_source_metadata(tmp_path, chaptered_video, mode, trim):
    """输出不继承源视频的标签与章节；回归：章节曾使截取后的容器时长仍为原视频时长"""
    from videocaptioner.core.utils.video_utils import add_subtitles, add_subtitles_with_style

    out = tmp_path / f"meta_{mode if mode == 'soft' else mode.name}.mp4"
    if mode == "soft":
        srt = tmp_path / "s.srt"
        srt.write_text("1\n00:00:01,500 --> 00:00:02,000\nhello\n", encoding="utf-8")
        add_subtitles(str(chaptered_video), str(srt), str(out), soft_subtitle=True, trim=trim)
    else:
        add_subtitles_with_style(
            str(chaptered_video), ASRData([ASRDataSeg("hello", 1500, 2000)]), str(out), mode,
            SubtitleLayoutEnum.ONLY_ORIGINAL, trim=trim,
        )

    meta = _metadata(out)
    assert meta.get("chapters", []) == []
    assert {s["codec_type"] for s in meta["streams"]} <= {"video", "audio", "subtitle"}
    tags = [meta["format"].get("tags", {})] + [s.get("tags", {}) for s in meta["streams"]]
    assert not any("Source" in str(v) for tag in tags for v in tag.values())
    expected = 2.0 if trim else 6.0
    assert float(meta["format"]["duration"]) == pytest.approx(expected, abs=0.15)
    assert max(float(s.get("duration", 0)) for s in meta["streams"]) <= expected + 0.2


@requires_ffmpeg
@pytest.mark.parametrize("mode", list(SubtitleRenderModeEnum))
def test_hard_subtitle_render_trims_video(tmp_path, long_video, mode):
    from videocaptioner.core.utils.video_utils import add_subtitles_with_style

    out = tmp_path / f"trim_{mode.name}.mp4"
    add_subtitles_with_style(
        str(long_video), ASRData([ASRDataSeg("only in first second", 0, 900)]), str(out), mode,
        SubtitleLayoutEnum.ONLY_ORIGINAL, trim=VideoTrim(start_ms=2000, end_ms=4500),
    )

    assert _duration(out) == pytest.approx(2.5, abs=0.15)


@requires_ffmpeg
def test_soft_subtitle_trim_is_frame_accurate_and_shifts_subtitles(tmp_path, long_video):
    from videocaptioner.core.utils.video_utils import add_subtitles

    srt = tmp_path / "s.srt"
    srt.write_text(
        "1\n00:00:02,500 --> 00:00:03,000\nhello\n\n2\n00:00:05,500 --> 00:00:05,900\nlater\n",
        encoding="utf-8",
    )
    out = tmp_path / "soft_trim.mp4"

    add_subtitles(str(long_video), str(srt), str(out), soft_subtitle=True, trim=VideoTrim(2000, 4000))

    assert _duration(out) == pytest.approx(2.0, abs=0.15)
    extracted = tmp_path / "out.srt"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-map", "0:s:0", str(extracted)], check=True)
    text = extracted.read_text(encoding="utf-8")
    assert "00:00:00,500 --> 00:00:01,000" in text
    assert "later" not in text
