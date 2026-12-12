"""Stitch labeled comparison videos side-by-side using FFmpeg."""

import argparse
import subprocess
from pathlib import Path


def build_grid(inputs: list[str], labels: list[str], output: str, height: int = 480, fps: int = 16) -> None:
    if len(inputs) != len(labels):
        raise ValueError(f"Expected equal counts of inputs ({len(inputs)}) and labels ({len(labels)}).")
    if len(inputs) < 2:
        raise ValueError("Provide at least 2 videos to compare.")

    cmd = ["ffmpeg", "-y"]
    for path in inputs:
        cmd.extend(["-i", path])

    filter_parts = []
    stack_tags = []
    for idx, label in enumerate(labels):
        safe_label = label.replace(":", "\\:").replace("'", "\\'")
        tag = f"v{idx}"
        filter_parts.append(
            f"[{idx}:v]scale=-2:{height},fps={fps},"
            f"drawtext=text='{safe_label}':x=16:y=16:fontsize=24:fontcolor=white:"
            f"box=1:boxcolor=black@0.65:boxborderw=8[{tag}]"
        )
        stack_tags.append(f"[{tag}]")

    filter_parts.append(f"{''.join(stack_tags)}hstack=inputs={len(inputs)}[out]")
    filter_complex = ";".join(filter_parts)

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        output,
    ])
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a labeled side-by-side MP4 comparison grid.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Paths to input MP4 files.")
    parser.add_argument("--labels", nargs="+", required=True, help="Labels corresponding to each input.")
    parser.add_argument("--output", required=True, help="Output MP4 path.")
    parser.add_argument("--height", type=int, default=480, help="Target height in pixels.")
    parser.add_argument("--fps", type=int, default=16, help="Output frame rate.")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    build_grid(args.inputs, args.labels, args.output, height=args.height, fps=args.fps)
    print(f"Saved comparison grid to {args.output}")


if __name__ == "__main__":
    main()
