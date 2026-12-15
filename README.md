# video-gen-lab

> **I fine-tuned Wan2.1 on 12 car clips and got a backwards-driving Porsche. Rewriting the captions to name camera direction, with the same video clips, gave two forward-driving cars on the same seed and prompt. Because this is one seed per prompt, it is a visual result; motion and CLIP scores moved in opposite directions on the two test prompts.**

[![CI](https://github.com/prasiddhadshrestha/video-gen-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/prasiddhadshrestha/video-gen-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
**Live Comparison:** [`prasi.dev/projects#videogen`](https://prasi.dev/projects#videogen)

Empirical Colab `L4` / `A100` lab for text-to-video (`Wan2.1-T2V-1.3B`), image-to-video (`Wan2.1-I2V-14B-480P`), and `musubi-tuner` video LoRA fine-tuning.

![Coastal Lamborghini Base vs I2V vs LoRA E6 Frames](docs/assets/coastal_comparison_frames.png)

*Coastal (`seed=42`, `35` steps): `Base T2V` fuses two cars into one conjoined vehicle; `LoRA E6` separates both cars cleanly with a sweeping chase camera.*

![Entangled vs Disentangled LoRA E6 Comparison Frames](docs/assets/tunnel_comparison_frames.png)

*Frames `0`, `40`, and `79` (`seed=42`, `35` steps, `CFG=6.0`): `Entangled LoRA E6` renders one car facing the camera in a rear-chase tunnel prompt; `Disentangled LoRA E6` fixes both vehicles to drive forward.*

---

## What Actually Surprised Me (First Principles)

1. **Uniform captions caused a backwards Porsche:** The 12 training clips were skewed `8:2` (front-facing rolling shots vs. rear-chase tracking shots), and all 12 shared one generic caption (`vgl_style, dynamic cinematic motion...`). Splitting captions into explicit `front-facing rolling shot` vs. `rear-chase tracking shot` tags gave two forward-driving cars on the same seed without changing a single training frame (one seed per prompt; the frame strip above shows it. Flow and CLIP scores were mixed: Tunnel flow `+51%`, Coastal flow `-51%`). The disentangled run also trained longer (96 steps vs 72 of 120 for E6) and its captions add scene details, so the gap is not attributable to disentanglement alone. **Next test:** render `8` seeds per prompt for both LoRAs and count forward vs. backward cars by eye.
2. **Finishing diffusion did not mean surviving VRAM (`21.35 / 22.03 GiB` OOM, from Colab logs, not committed):** `Wan2.1-T2V-1.3B` completed all `35` denoising steps on L4 and then crashed inside `AutoencoderKLWan.decode`. Diffusion denoises tiny compressed latents; at the end, the 3D VAE expands `81` frames into `480x832` `float32` pixels. Leaving the DiT + text encoder in VRAM tipped L4 over the edge; `pipe.enable_model_cpu_offload()` cleared it.
3. **`3.0s @ 16fps` (`48` frames) got silently skipped (from Colab logs, not committed):** A 3D temporal VAE compresses 4-frame chunks plus 1 anchor frame, so every valid clip length must equal `4k + 1` (`45` or `49`). `48` failed the dataloader filter silently until `target_frames` was lowered to `[45]`.
4. **Epoch 6 beat Epoch 10 (from Colab logs, not committed):** On 12 clips (`120` steps), Epoch 10 overfit a white/yellow racing-stripe artifact onto the Lamborghini, whereas Epoch 6 kept clean paint and motion.

---

## Verified Telemetry (`results/`)

### Phase 1: Base Inference & Memory Scaling (`seed=42`, `81` frames @ `480x832`)
| Track | Steps | CFG | Latency (s) | Peak VRAM (GB) | Memory Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `T2V-1.3B` | 20 | 6.0 | `302.33` | `10.71` | `cpu_offload` (L4 22.0 GB) |
| `T2V-1.3B` | 35 | 6.0 | `491.54` | `10.74` | `cpu_offload` (L4 22.0 GB) |
| `T2V-1.3B` | 35 | 8.0 | `491.16` | `10.74` | `cpu_offload` (L4 22.0 GB) |
| `I2V-14B-480P` | 35 | 5.0 | `664.68` | `34.60` | `cpu_offload` (A100 40 GB) |

*Full-VRAM A100 (`cuda_full`) runs are also archived in `results/ablation_metrics.json`.*

### Phase 2 & 3: Entangled vs. Disentangled LoRA (`seed=42`, `35` steps, `CFG=6.0`)
| Variant | CLIP Temporal Sim | Flow Mean (px/frame) | Flow Jitter | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| `Base T2V (Coastal)` | `0.9654` | `3.496` | `1.606` | Fused two cars into one conjoined vehicle |
| `Entangled LoRA E6 (Coastal)` | `0.9654` | `3.551` | `1.949` | Cleanly separated cars + sweeping chase cam |
| `Disentangled LoRA E6 (Coastal)` | **`0.9796`** | `1.729` | **`0.962`** | Higher CLIP sim and lower jitter, with half the motion (`-51%` flow) |
| `Entangled LoRA E6 (Tunnel)` | `0.9710` | `1.548` | `0.518` | Backwards Porsche bug (one car faces camera) |
| `Disentangled LoRA E6 (Tunnel)` | `0.9648` | **`2.336`** | `1.203` | Visual result: both cars drive forward (`+51%` flow, single seed) |

*Note:* Higher CLIP temporal similarity and lower jitter on Coastal come with half the motion (`1.729` vs. `3.551` px/frame), so they may reflect a calmer camera rather than better coherence.

---

## Repository Structure

```text
video-gen-lab/
├── notebooks/
│   ├── 01_t2v_vs_i2v_ablation.ipynb       # T2V-1.3B vs SDXL + I2V-14B step/CFG sweep
│   ├── 02_wan21_lora_finetune.ipynb       # Clip normalization, latent/T5 cache, LoRA train
│   ├── 03_eval_and_grid_export.ipynb      # Seed-matched Base vs LoRA eval & hstack grid
│   └── 04_caption_ablation_and_eval.ipynb # Heading-aware caption ablation + CLIP/flow eval
├── scripts/
│   ├── slice_video_clips.py               # Scene-aware cut-free clip slicer (832x480 @ 16fps)
│   ├── make_clip_contact_sheet.py         # Start/mid/end contact-sheet PNG curation tool
│   └── make_comparison_grid.py            # FFmpeg hstack + drawtext comparison builder
├── results/
│   ├── ablation_metrics.json              # Phase 1 latency & VRAM telemetry
│   └── eval_metrics_04.json               # Phase 3 CLIP temporal sim & optical flow telemetry
├── docs/assets/
│   └── tunnel_comparison_frames.png       # Model-generated frame strip (Frames 0, 40, 79)
├── tests/
│   └── test_scripts.py                    # 6 unit tests for slicer, contact sheet & grid CLI
├── RESEARCH_PLAN.md
└── LORA_EXPERIMENT_02.md
```

## Quickstart & Data Boundary

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -v  # 6 passed (mocked ffmpeg/ffprobe)
```

* **Data / IP Boundary:** Raw source video clips and `.safetensors` LoRA weights are excluded via `.gitignore` and absent from git history. Only the pipeline scripts, notebooks, JSON telemetry, and model-generated comparison frames are published.
