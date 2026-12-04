"""Tests for the subtitle band (subtitles in a separate area below the video)."""

import json
import shutil
import subprocess

import pytest

from videocaptioner.core.asr.asr_data import DEFAULT_ASS_STYLE, ASRData, ASRDataSeg
from videocaptioner.core.entities import (
    AreaRect,
    SubtitleBandConfig,
    SubtitleLayoutEnum,
    SubtitleRenderModeEnum,
    VideoAreaConfig,
    VideoTrim,
)
from videocaptioner.core.subtitle.band import (
    ass_band_layout,
    ass_texts_for_layout,
    rounded_band_layout,
    set_ass_margin_v,
)
from videocaptioner.core.subtitle.styles import RoundedBgStyle

AUTO = SubtitleBandConfig(enabled=True)


def test_manual_band_height_is_percent_of_video_height():
    band_h, pad = ass_band_layout([("hi", "")], DEFAULT_ASS_STYLE, 1280, 720, SubtitleBandConfig(True, 25))

    assert band_h == 180
    assert pad % 2 == 0 and pad >= 8


def test_auto_band_height_grows_with_wrapped_and_bilingual_text():
    one = ass_band_layout([("short", "")], DEFAULT_ASS_STYLE, 640, 720, AUTO)[0]
    two = ass_band_layout([("short", "second line")], DEFAULT_ASS_STYLE, 640, 720, AUTO)[0]
    long_text = "a much longer subtitle line that has to wrap on a narrow video " * 3
    wrapped = ass_band_layout([("short", ""), (long_text, "")], DEFAULT_ASS_STYLE, 640, 720, AUTO)[0]

    assert one < two < wrapped <= 720
    assert all(h % 2 == 0 for h in (one, two, wrapped))


def test_rounded_band_height_fits_tallest_block():
    style = RoundedBgStyle(font_size=40)
    band_h, pad = rounded_band_layout([("one", ""), ("one", "two")], style, 1280, 720, AUTO)

    from videocaptioner.core.subtitle.rounded_renderer import measure_rounded_block

    assert band_h >= measure_rounded_block("one", "two", 1280, style) + 2 * pad - 2


def test_set_ass_margin_v_only_touches_style_lines():
    styled = set_ass_margin_v(DEFAULT_ASS_STYLE, 17)

    for line in styled.splitlines():
        if line.startswith("Style:"):
            assert line.split(",")[21] == "17"
    assert styled.count("\n") == DEFAULT_ASS_STYLE.count("\n")


def test_ass_texts_follow_layout():
    assert ass_texts_for_layout("en", "zh", SubtitleLayoutEnum.TRANSLATE_ON_TOP) == ("zh", "en")
    assert ass_texts_for_layout("en", "zh", SubtitleLayoutEnum.ORIGINAL_ON_TOP) == ("en", "zh")
    assert ass_texts_for_layout("en", "", SubtitleLayoutEnum.ONLY_TRANSLATE) == ("en", "")


requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed"
)


@pytest.fixture
def blue_video(tmp_path):
    video = tmp_path / "blue.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x2040c0:s=640x360:d=3",
         "-pix_fmt", "yuv420p", "-c:v", "libx264", str(video)],
        check=True,
    )
    return video


def _size_and_duration(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    s = data["streams"][0]
    return s["width"], s["height"], float(data["format"]["duration"])


def _white_rows(path, tmp_path):
    from PIL import Image

    frame = tmp_path / "frame.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.5", "-i", str(path), "-frames:v", "1", str(frame)],
                   check=True)
    img = Image.open(frame).convert("RGB")
    rows = [y for y in range(img.height) if any(min(img.getpixel((x, y))) > 200 for x in range(0, img.width, 2))]
    return img.height, rows


@requires_ffmpeg
@pytest.mark.parametrize("mode", list(SubtitleRenderModeEnum))
def test_band_render_extends_canvas_and_keeps_text_in_band(tmp_path, blue_video, mode):
    from videocaptioner.core.utils.video_utils import add_subtitles_with_style

    out = tmp_path / f"band_{mode.name}.mp4"
    add_subtitles_with_style(
        str(blue_video), ASRData([ASRDataSeg("Hello band", 0, 2500)]), str(out), mode,
        SubtitleLayoutEnum.ONLY_ORIGINAL, subtitle_band=SubtitleBandConfig(True, 30),
    )

    w, h, _ = _size_and_duration(out)
    assert (w, h) == (640, 360 + 108)
    _, rows = _white_rows(out, tmp_path)
    assert rows and min(rows) >= 360


@requires_ffmpeg
@pytest.mark.parametrize("mode", list(SubtitleRenderModeEnum))
def test_band_combines_with_crop_and_trim(tmp_path, blue_video, mode):
    from videocaptioner.core.utils.video_utils import add_subtitles_with_style

    out = tmp_path / f"band_crop_{mode.name}.mp4"
    add_subtitles_with_style(
        str(blue_video), ASRData([ASRDataSeg("Hi", 0, 2500)]), str(out), mode,
        SubtitleLayoutEnum.ONLY_ORIGINAL,
        video_area=VideoAreaConfig(enabled=True, crop=AreaRect(0.25, 0.0, 0.5, 1.0)),
        trim=VideoTrim(start_ms=1000, end_ms=2000),
        subtitle_band=SubtitleBandConfig(True, 20),
    )

    w, h, duration = _size_and_duration(out)
    assert (w, h) == (320, 360 + 72)
    assert duration == pytest.approx(1.0, abs=0.15)


@requires_ffmpeg
@pytest.mark.parametrize("mode", list(SubtitleRenderModeEnum))
def test_area_preview_shows_band(tmp_path, blue_video, mode):
    from PIL import Image

    from videocaptioner.core.subtitle.area_preview import render_area_preview

    out = tmp_path / "preview.png"
    ok = render_area_preview(
        str(blue_video), 0.5, str(out), None, ASRData([ASRDataSeg("Hello", 0, 900)]), mode,
        layout=SubtitleLayoutEnum.ONLY_ORIGINAL, band=SubtitleBandConfig(True, 25),
    )

    assert ok
    assert Image.open(out).size == (640, 360 + 90)


@requires_ffmpeg
def test_style_page_previews_show_band(tmp_path):
    from PIL import Image

    from videocaptioner.core.subtitle import render_ass_preview, render_preview

    bg = tmp_path / "bg.png"
    Image.new("RGB", (640, 360), (32, 64, 192)).save(bg)
    band = SubtitleBandConfig(True, 25)

    ass_png = render_ass_preview(DEFAULT_ASS_STYLE, ("Hello", "World"), str(bg), band=band)
    rounded_png = render_preview("Hello", "World", bg_image_path=str(bg), band=band)

    assert Image.open(ass_png).size == (640, 450)
    assert Image.open(rounded_png).size == (640, 450)
