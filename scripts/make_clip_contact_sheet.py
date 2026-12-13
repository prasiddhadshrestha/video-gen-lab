"""Generate numbered start/mid/end contact-sheet PNGs for rapid dataset curation."""

import argparse
import math
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def extract_triplet(clip: Path, tmp_dir: Path) -> Image.Image:
    out_strip = tmp_dir / f"{clip.stem}.jpg"
    vf = "select='eq(n,0)+eq(n,24)+eq(n,47)',scale=240:-1,tile=3x1"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(clip),
            "-vf", vf, "-vsync", "0", "-q:v", "4", str(out_strip),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return Image.open(out_strip).convert("RGB")


def build_sheets(clips: list[Path], out_dir: Path, per_sheet: int = 12) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_strips"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sheets: list[Path] = []
    font = ImageFont.load_default()
    num_sheets = math.ceil(len(clips) / per_sheet)

    for s_idx in range(num_sheets):
        batch = clips[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        strips = [(c.stem, extract_triplet(c, tmp_dir)) for c in batch]
        row_h = max(img.height for _, img in strips) + 6
        label_w = 110
        strip_w = max(img.width for _, img in strips)
        canvas = Image.new("RGB", (label_w + strip_w, row_h * len(strips)), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)

        for r_idx, (name, img) in enumerate(strips):
            y = r_idx * row_h
            draw.text((8, y + row_h // 2 - 6), name, fill=(255, 220, 80), font=font)
            canvas.paste(img, (label_w, y + 3))

        sheet_path = out_dir / f"sheet_{s_idx + 1:02d}.png"
        canvas.save(sheet_path)
        sheets.append(sheet_path)

    for f in tmp_dir.glob("*.jpg"):
        f.unlink()
    tmp_dir.rmdir()
    return sheets


def main() -> None:
    parser = argparse.ArgumentParser(description="Build start/mid/end contact sheets for MP4 clips.")
    parser.add_argument("--clips-dir", required=True, help="Directory containing MP4 clips.")
    parser.add_argument("--out-dir", required=True, help="Output directory for sheet PNGs.")
    parser.add_argument("--glob", nargs="+", default=["*.mp4"], help="Glob patterns to include.")
    parser.add_argument("--per-sheet", type=int, default=12, help="Clips per contact sheet.")
    args = parser.parse_args()

    clips_dir = Path(args.clips_dir)
    clips = sorted({p for pat in args.glob for p in clips_dir.glob(pat)})
    sheets = build_sheets(clips, Path(args.out_dir), per_sheet=args.per_sheet)
    print(f"Generated {len(sheets)} sheets for {len(clips)} clips in {args.out_dir}")


if __name__ == "__main__":
    main()
