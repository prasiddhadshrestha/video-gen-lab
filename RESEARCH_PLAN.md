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

- [x] Baseline `Wan2.1-T2V-1.3B` (seed 42, 35 steps, 480x832) — *initial baseline observed: subject morphing & sky artifacts from `"neon-lit"` prompt*
- [x] `01_t2v_vs_i2v_ablation` sweep (T2V-1.3B steps 20/35, CFG 6.0/8.0 on L4; SDXL + I2V-14B-480P on A100)
- [x] `02_wan21_lora_finetune` (12 curated cut-free clips, 10 epochs / 120 steps, `--fp8_base`, `7m 05s` on A100)
- [x] `03_eval_and_grid_export` side-by-side comparison (`Base T2V` vs. `I2V-14B` vs. `LoRA Epoch 10`, plus `Epoch 6` & night-tunnel generalization)

### Notebook 01 Measured Telemetry (`ablation_metrics.json`)

| Track | Steps | CFG | Seed | Latency (s) | Peak VRAM (GB) | Memory Mode | File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `T2V-1.3B` | 20 | 6.0 | 42 | 302.33 | 10.71 | `cpu_offload (22.0 GB)` | `t2v_1.3b_s20_cfg6.0_seed42.mp4` |
| `T2V-1.3B` | 35 | 6.0 | 42 | 491.54 | 10.74 | `cpu_offload (22.0 GB)` | `t2v_1.3b_s35_cfg6.0_seed42.mp4` |
| `T2V-1.3B` | 35 | 8.0 | 42 | 491.16 | 10.74 | `cpu_offload (22.0 GB)` | `t2v_1.3b_s35_cfg8.0_seed42.mp4` |
| `I2V-14B-480P` | 35 | 5.0 | 42 | 664.68 | 34.60 | `cpu_offload` (A100) | `i2v_14b_s35_cfg5.0_seed42.mp4` |

### Notebook 01 Empirical Findings

1. **System RAM Cliff (`53.0 GB` on L4):** Even with `enable_model_cpu_offload()`, loading `Wan2.1-I2V-14B-480P` (`bfloat16` transformer shards + `float32` VAE + `float32` CLIPVisionModel) OOM-killed the L4 kernel at shard `8/14` (`53 GB` System RAM limit). Running on A100 High-RAM succeeded and still peaked at **`34.60 GB` GPU VRAM**.
2. **Step vs. CFG Cost:** Scaling `T2V-1.3B` from `20 → 35` steps increased latency linearly (`302.3s → 491.5s`), while increasing `guidance_scale` from `6.0 → 8.0` added **zero** latency or VRAM overhead (`491.5s` vs `491.2s`).
3. **H1 Partially Refuted (Keyframe Bottleneck):** Running SDXL below its native 1024px training resolution (`512x896`) produced a low-detail single concept car (`keyframe_sdxl.png`). `Wan2.1-I2V-14B` produced dramatically better overtake motion and camera physics than `T2V-1.3B`, **but** inherited the missing second car from the weak keyframe. I2V decoupling only wins when the keyframe is generated at native resolution (e.g., SDXL `768x1344` or Flux).

### Notebook 02 & 03 Measured Results (`LORA_EXPERIMENT_02`)

* **Training (`musubi-tuner`, A100):** `12` curated clips (`832x480`, `target_frames=45`), `rank=16`, `lr=2e-4`, `--fp8_base` → **`120/120` steps in `7m 05s`** (`3.58s/it`, final `avr_loss=0.121`).
* **Controlled Showdown (`seed=42`, `35` steps, `CFG=6.0`, A100):**
  * **Base `Wan2.1-T2V-1.3B` (`2m 06s`):** Fused both cars into a single conjoined yellow-Lambo-front / open-roadster-rear vehicle.
  * **Base + LoRA Epoch 10 (`2m 18s`):** Cleanly separated both cars with a sweeping low-angle chase cam (`00:00 → 00:04`) and zero police/skyscraper bleed, though a side-stripe artifact appeared on the yellow Lambo.
  * **Base + LoRA Epoch 6 (Sweet Spot):** Preserved the clean two-car separation and sweeping chase cam **without** Epoch 10's side-stripe artifact.
  * **Generalization (Unseen Night Tunnel, Epoch 6):** Transferred wet-asphalt reflections, headlight/taillight bloom, and overhead tunnel strip lighting cleanly onto a Porsche 911 + Ferrari prompt (with minor opposite-facing directionality between the two cars).

### Notebook 04 Measured Results (Caption Disentanglement Ablation, `rank=32, alpha=16`)

| Variant | CLIP Temporal Sim | Flow Mean (px/frame) | Flow Jitter | Visual Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `Base T2V (Coastal)` | 0.9654 | 3.496 | 1.606 | Conjoined Lambo/roadster fusion |
| `Entangled LoRA E6 (Coastal)` | 0.9654 | 3.551 | 1.949 | Separated cars, sweeping chase cam, clean yellow |
| `Disentangled LoRA E6 (Coastal)` | **0.9796** | 1.729 | **0.962** | Smoothest temporal consistency; black car flipped rear-chase while yellow Lambo held front-3/4 |
| `Entangled LoRA E6 (Tunnel)` | 0.9710 | 1.548 | 0.518 | **Backwards Porsche bug:** Porsche faces camera, Ferrari faces away |
| `Disentangled LoRA E6 (Tunnel)` | 0.9648 | **2.336** | 1.203 | **Bug fixed:** Both Porsche & Ferrari drive away cleanly into tunnel (+51% motion) |

### Notebook 05 Measured Results (`Wan2.1-VACE-1.3B`, Frame-0 Locked to `768x1344` SDXL Keyframe)

* **Goal:** Hold model size constant at `1.3B` and combine native-res Frame-0 keyframe conditioning with the 12-clip *NFS/Asphalt* LoRA (`adapter_weights=0.6`), compared directly against `I2V (14B)` on the identical `keyframe_sdxl_768x1344.png` (`seed=42`).
* **Visual Verdict (`vace_vs_i2v14b_grid.mp4`):**
  * **`I2V (14B)`:** Highest geometric fidelity; holds the front-3/4 tracking angle steady as the coastal cliff & ocean cove reveal behind.
  * **`VACE Base (1.3B)`:** Sweeps to a front-on hero angle with the yellow car pulling ahead, with minor `1.3B` front-fascia drift by frame 40–79.
  * **`VACE 1.3B + LoRA E6 (0.6)`:** Preserves the sharp Frame-0 keyframe, then executes a full **180° sweeping orbit** (`00:02`) into a **rear-chase pursuit cam** (`00:03–00:04`) chasing the yellow Lambo after the blue supercar—isolating the exact camera-motion prior learned from the 12 *NFS/Asphalt* clips.
