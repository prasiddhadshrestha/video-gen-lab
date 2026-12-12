"""Slice source videos into normalized, cut-free training clips for Wan 2.1 LoRA fine-tuning."""

import argparse
import re
import subprocess
from pathlib import Path


def get_duration(src: Path) -> float:
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(src),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(probe.stdout.strip())


def detect_scene_cuts(src: Path, threshold: float = 0.28) -> list[float]:
    proc = subprocess.run(
        [
            "ffmpeg", "-i", str(src),
            "-vf", f"select='gt(scene,{threshold})',showinfo",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    cuts = []
    for line in proc.stderr.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            cuts.append(float(m.group(1)))
    return sorted(set(cuts))


def slice_video(
    src: Path,
    out_dir: Path,
    prefix: str = "clip",
    clip_sec: float = 3.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    width: int = 832,
    height: int = 480,
    fps: int = 16,
    scene_aware: bool = False,
    scene_threshold: float = 0.28,
    margin_sec: float = 0.15,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_dur = get_duration(src)
    limit = min(total_dur, end_sec) if end_sec is not None else total_dur

    if scene_aware:
        cuts = [c for c in detect_scene_cuts(src, threshold=scene_threshold) if start_sec < c < limit]
        boundaries = [start_sec] + cuts + [limit]
        intervals = [
            (boundaries[i] + margin_sec, boundaries[i + 1] - margin_sec)
            for i in range(len(boundaries) - 1)
            if (boundaries[i + 1] - boundaries[i] - 2 * margin_sec) >= clip_sec
        ]
    else:
        intervals = [(start_sec, limit)]

    clips: list[Path] = []
    idx = 1
    vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps}"
    for seg_start, seg_end in intervals:
        t = seg_start
        while t + clip_sec <= seg_end + 1e-6:
            out_path = out_dir / f"{prefix}_{idx:03d}.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", f"{t:.2f}", "-t", f"{clip_sec:.2f}",
                    "-i", str(src), "-vf", vf, "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-an", str(out_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            clips.append(out_path)
            idx += 1
            t += clip_sec
    return clips


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice a video into normalized LoRA training clips.")
    parser.add_argument("--input", required=True, help="Source video path.")
    parser.add_argument("--out-dir", required=True, help="Output directory for clips.")
    parser.add_argument("--prefix", default="clip", help="Filename prefix.")
    parser.add_argument("--clip-sec", type=float, default=3.0, help="Duration of each clip in seconds.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds.")
    parser.add_argument("--end-sec", type=float, default=None, help="Optional end timestamp in seconds.")
    parser.add_argument("--scene-aware", action="store_true", help="Only slice inside cut-free intervals.")
    parser.add_argument("--scene-threshold", type=float, default=0.28, help="FFmpeg scene cut threshold.")
    args = parser.parse_args()

    clips = slice_video(
        Path(args.input),
        Path(args.out_dir),
        prefix=args.prefix,
        clip_sec=args.clip_sec,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        scene_aware=args.scene_aware,
        scene_threshold=args.scene_threshold,
    )
    print(f"Created {len(clips)} clips in {args.out_dir} (scene_aware={args.scene_aware})")


if __name__ == "__main__":
    main()
