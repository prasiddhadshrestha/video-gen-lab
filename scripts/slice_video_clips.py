"""Slice a source video into normalized training clips for Wan 2.1 LoRA fine-tuning."""

import argparse
import subprocess
from pathlib import Path


def slice_video(
    src: Path,
    out_dir: Path,
    clip_sec: float = 3.0,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    width: int = 832,
    height: int = 480,
    fps: int = 16,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(src),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    total_dur = float(probe.stdout.strip())
    limit = min(total_dur, end_sec) if end_sec is not None else total_dur

    clips: list[Path] = []
    t = start_sec
    idx = 1
    vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps}"
    while t + clip_sec <= limit + 1e-6:
        out_path = out_dir / f"clip_{idx:03d}.mp4"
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
    parser.add_argument("--clip-sec", type=float, default=3.0, help="Duration of each clip in seconds.")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds.")
    parser.add_argument("--end-sec", type=float, default=None, help="Optional end timestamp in seconds.")
    args = parser.parse_args()

    clips = slice_video(
        Path(args.input),
        Path(args.out_dir),
        clip_sec=args.clip_sec,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
    )
    print(f"Created {len(clips)} clips in {args.out_dir}")


if __name__ == "__main__":
    main()
