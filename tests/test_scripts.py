"""Unit tests for video-gen-lab CLI utilities (mocked ffmpeg/ffprobe)."""

from pathlib import Path
import sys

import pytest
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import make_clip_contact_sheet  # noqa: E402
import make_comparison_grid  # noqa: E402
import slice_video_clips  # noqa: E402


def test_build_grid_rejects_mismatched_counts() -> None:
    with pytest.raises(ValueError, match="equal counts"):
        make_comparison_grid.build_grid(["a.mp4", "b.mp4"], ["OnlyOne"], "out.mp4")


def test_build_grid_rejects_single_input() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        make_comparison_grid.build_grid(["a.mp4"], ["A"], "out.mp4")


def test_build_grid_constructs_hstack_and_escapes_colons(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], check: bool = False) -> None:
        assert check is True
        recorded.append(cmd)

    monkeypatch.setattr(make_comparison_grid.subprocess, "run", fake_run)
    make_comparison_grid.build_grid(
        ["base.mp4", "lora.mp4"],
        ["Base: T2V", "LoRA's E6"],
        "grid.mp4",
        height=480,
        fps=16,
    )

    assert len(recorded) == 1
    cmd = recorded[0]
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "Base\\: T2V" in fc
    assert "LoRA\\'s E6" in fc
    assert "hstack=inputs=2[out]" in fc
    assert cmd[-1] == "grid.mp4"


def test_detect_scene_cuts_parses_and_sorts_pts_time(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyProc:
        stderr = (
            "[Parsed_showinfo_1] n:10 pts:1234 pts_time:5.500 pos:1\n"
            "[Parsed_showinfo_1] n:2 pts:200 pts_time:2.000 pos:2\n"
            "[Parsed_showinfo_1] n:10 pts:1234 pts_time:5.500 pos:1\n"
        )

    monkeypatch.setattr(slice_video_clips.subprocess, "run", lambda *a, **kw: DummyProc())
    assert slice_video_clips.detect_scene_cuts(Path("dummy.mp4")) == [2.0, 5.5]


def test_slice_video_scene_aware_skips_short_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slice_video_clips, "get_duration", lambda _src: 10.0)
    monkeypatch.setattr(slice_video_clips, "detect_scene_cuts", lambda _src, threshold=0.28: [2.0, 5.5])

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        calls.append(cmd)

    monkeypatch.setattr(slice_video_clips.subprocess, "run", fake_run)

    # Intervals after 0.15s margin: [0.15, 1.85] (1.7s, skip), [2.15, 5.35] (3.2s -> 1), [5.65, 9.85] (4.2s -> 1)
    clips = slice_video_clips.slice_video(
        Path("raw.mp4"),
        tmp_path / "clips",
        prefix="car",
        clip_sec=3.0,
        scene_aware=True,
        margin_sec=0.15,
    )

    assert len(clips) == 2
    assert [c.name for c in clips] == ["car_001.mp4", "car_002.mp4"]
    assert len(calls) == 2


def test_build_sheets_batches_clips_and_cleans_tmp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clips = [tmp_path / f"clip_{i:03d}.mp4" for i in range(1, 4)]
    for c in clips:
        c.write_bytes(b"")

    monkeypatch.setattr(
        make_clip_contact_sheet,
        "extract_triplet",
        lambda _clip, _tmp: Image.new("RGB", (90, 20), (100, 100, 100)),
    )

    out_dir = tmp_path / "sheets"
    sheets = make_clip_contact_sheet.build_sheets(clips, out_dir, per_sheet=2)

    assert [s.name for s in sheets] == ["sheet_01.png", "sheet_02.png"]
    assert all(s.exists() for s in sheets)
    assert not (out_dir / "_tmp_strips").exists()
