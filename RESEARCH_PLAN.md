# Research Plan & Experiment Log

## Hypotheses

1. **H1 (Composition Decoupling):** Generating a clean keyframe first (SDXL / Flux) and animating it via `Wan2.1-I2V-14B-480P` eliminates most subject-merging and geometry drift compared to raw `Wan2.1-T2V-1.3B` on multi-subject prompts.
2. **H2 (Step / CFG Frontier):** Beyond ~30–35 inference steps on `Wan2.1-T2V-1.3B`, visual gains plateau while compute-unit burn scales linearly; `guidance_scale` above `7.0` increases oversaturation and sky artifacts.
3. **H3 (Style / Motion LoRA):** Training a rank-16/32 `networks.lora_wan` adapter on 10–20 normalized 3–5s clips (with `discrete_flow_shift=3.0`) transfers camera motion and lighting style onto `Wan2.1-T2V-1.3B` without destroying prompt adherence.

## Colab Compute & VRAM Budget

| Track | GPU | Est. CUs/hr | Key Memory Guard |
| :--- | :--- | :--- | :--- |
| `01_t2v_vs_i2v_ablation` | L4 (22 GB) / A100 | 1.5–3.0 (L4) | `enable_model_cpu_offload()` before `vae.decode` |
| `02_wan21_lora_finetune` | A100 (40 GB) / L4 | 5.3–10.6 (A100) | Pre-cache latents + `--fp8_base` + `--gradient_checkpointing` |
| `03_eval_and_grid_export` | L4 / CPU | 1.5–3.0 (L4) | `ffmpeg` `hstack` + `drawtext` |

## Experiment Log

- [ ] Baseline `Wan2.1-T2V-1.3B` (seed 42, 35 steps, 480x832) — *initial baseline observed: subject morphing & sky artifacts*
- [ ] `01_t2v_vs_i2v_ablation` sweep (steps 20/35/50, CFG 4.0/6.0/8.0, T2V vs I2V)
- [ ] `02_wan21_lora_finetune` (10–20 clips, 500–1000 steps)
- [ ] `03_eval_and_grid_export` side-by-side comparison video
