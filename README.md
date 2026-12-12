# video-gen-lab

Colab-native empirical lab for raw text-to-video, image-to-video, and video LoRA fine-tuning (**Wan 2.1**) within L4/A100 VRAM constraints.

## Motivation

Raw 1.3B text-to-video (`Wan2.1-T2V-1.3B`) often exhibits multi-subject morphing, phantom background artifacts, and locked camera motion when prompted with complex scenes from scratch. This lab isolates and measures three levers to fix that:

1. **Composition Decoupling (`01_t2v_vs_i2v_ablation.ipynb`):** Compare raw T2V against **Keyframe → Image-to-Video (`Wan2.1-I2V`)** on identical prompts and seeds, logging peak VRAM (`torch.cuda.max_memory_allocated()`) and wall-clock latency.
2. **Targeted Video LoRA Fine-Tuning (`02_wan21_lora_finetune.ipynb`):** Prepare a 10–20 clip dataset (normalized to 480p / 16 fps + trigger-word captions), pre-cache latents/text embeddings, and train a `Wan2.1` LoRA using `musubi-tuner` with `--fp8_base` and `--gradient_checkpointing`.
3. **Controlled Evaluation & Side-by-Side Export (`03_eval_and_grid_export.ipynb`):** Run identical seeds across Base T2V, I2V, and Base + LoRA, then render a labeled `ffmpeg` comparison grid and JSON metrics summary.

## Repository Structure

```text
video-gen-lab/
├── notebooks/
│   ├── 01_t2v_vs_i2v_ablation.ipynb     # T2V vs I2V + CFG/step sweep
│   ├── 02_wan21_lora_finetune.ipynb     # Dataset prep, latent caching, LoRA training
│   └── 03_eval_and_grid_export.ipynb    # Base vs I2V vs LoRA evaluation & grid
├── scripts/
│   └── make_comparison_grid.py          # FFmpeg hstack + burn-in label utility
├── RESEARCH_PLAN.md                     # Hypotheses, VRAM budget, & experiment log
└── README.md
```

## Colab Runtime Notes

* **L4 (22.03 GiB usable VRAM):** Always use `pipe.enable_model_cpu_offload()` on `Wan2.1` so `vae.decode` in `float32` doesn't OOM after diffusion finishes.
* **A100 (40–80 GB VRAM):** Can keep `pipe.to("cuda")` for inference and run `t2v-1.3B` or `t2v-14B` LoRA training with `--fp8_base`.
* **Persistence:** All notebooks mount Google Drive (`/content/drive/MyDrive/video_gen_lab`) so checkpoints and `.mp4` renders survive runtime disconnects.
