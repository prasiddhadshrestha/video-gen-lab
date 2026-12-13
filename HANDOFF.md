# Agent & Portfolio Handoff: `video-gen-lab`

> **Purpose:** Complete technical, empirical, and compliance handoff for transforming this 1-day Colab video-generation exploration (`prasiddhadshrestha/video-gen-lab`, currently **private**) into a public, portfolio-ready engineering project and reusable knowledge-base entry.

---

## 1. Repository & Artifact Map

### Git Repository (`main`, PRs #1–#12 merged with `--merge`)
| Path | Role |
| :--- | :--- |
| [README.md](README.md) | Project overview, architecture, and Colab runtime notes |
| [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | Hypotheses, VRAM budget, and all measured telemetry tables |
| [LORA_EXPERIMENT_02.md](LORA_EXPERIMENT_02.md) | Dataset curation log, pre-training predictions, and failure modes |
| [notebooks/01_t2v_vs_i2v_ablation.ipynb](notebooks/01_t2v_vs_i2v_ablation.ipynb) | `Wan2.1-T2V-1.3B` step/CFG sweep vs. SDXL + `Wan2.1-I2V-14B-480P` |
| [notebooks/02_wan21_lora_finetune.ipynb](notebooks/02_wan21_lora_finetune.ipynb) | Clip normalization, latent/T5 caching, `musubi-tuner` LoRA training |
| [notebooks/03_eval_and_grid_export.ipynb](notebooks/03_eval_and_grid_export.ipynb) | Controlled `seed=42` Base vs. LoRA eval + FFmpeg `hstack` grid |
| [notebooks/04_caption_ablation_and_eval.ipynb](notebooks/04_caption_ablation_and_eval.ipynb) | Heading-aware caption disentanglement (`rank=32`) + CLIP/flow eval |
| [scripts/slice_video_clips.py](scripts/slice_video_clips.py) | FFmpeg `--scene-aware` cut-free clip slicer (`832x480 @ 16fps`) |
| [scripts/make_clip_contact_sheet.py](scripts/make_clip_contact_sheet.py) | Start/mid/end frame-triplet PNG contact-sheet generator |
| [scripts/make_comparison_grid.py](scripts/make_comparison_grid.py) | FFmpeg `hstack` + `drawtext` side-by-side comparison builder |

### Local Artifacts (Not Committed — Excluded by `.gitignore`)
* **Google Drive (`MyDrive/video_gen_lab/`):** `01_ablation/`, `02_lora_train/`, `03_eval/`, `04_disentangled_lora/`, `04_eval/`
* **Local Downloads:**
  * `Downloads\video-gen-lab\` — Clean copies of `01`–`04` `.ipynb` files
  * `Downloads\video_gen_lab_outputs\video_gen_lab\01_ablation\` — `ablation_metrics.json`, `keyframe_sdxl.png`, 4 ablation `.mp4`s
  * `Downloads\video_gen_lab_eval\video_gen_lab\03_eval\` — `comparison_grid.mp4`, `eval_base_t2v.mp4`, `eval_lora_t2v.mp4`
  * `Downloads\video_gen_lab_bonus\` — `eval_lora_epoch6_seed42.mp4`, `eval_lora_epoch6_night_tunnel.mp4`
  * `Downloads\video_gen_lab_04\04_eval\` — `eval_metrics_04.json`, `disentangled_e6_coastal.mp4`, `disentangled_e6_tunnel.mp4`, `tunnel_entangled_vs_disentangled.mp4`

---

## 2. Core Stack & Verified Experimental Telemetry

* **Engines:** `Wan-AI/Wan2.1-T2V-1.3B` & `Wan2.1-I2V-14B-480P` (3D causal VAE `Wan2.1_VAE` + `UMT5-XXL` + flow-matching DiT + `CLIPVisionModel`), `stabilityai/stable-diffusion-xl-base-1.0`, `kohya-ss/musubi-tuner` (`networks.lora_wan`), Hugging Face `diffusers` + `peft`, `open_clip` (`ViT-B-32` / `laion2b_s34b_b79k`), OpenCV Farneback optical flow, and `FFmpeg`.

### Phase 1: T2V-1.3B vs. SDXL + I2V-14B (`seed=42`, `81` frames @ `480x832`)
| Track | Steps | CFG | Latency (s) | Peak VRAM (GB) | Memory Mode |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `T2V-1.3B` | 20 | 6.0 | 302.33 | 10.71 | `cpu_offload` (L4 22.0 GB) |
| `T2V-1.3B` | 35 | 6.0 | 491.54 | 10.74 | `cpu_offload` (L4 22.0 GB) |
| `T2V-1.3B` | 35 | 8.0 | 491.16 | 10.74 | `cpu_offload` (L4 22.0 GB) |
| `I2V-14B-480P` | 35 | 5.0 | 664.68 | 34.60 | `cpu_offload` (A100 40 GB) |

### Phase 2 & 3: Dataset Curation, LoRA Training, & Causal Caption Ablation
* **Dataset:** `143` scene-cut-free clips extracted across 4 reference videos → visually filtered via contact sheets down to **12 pure car-in-motion clips** (`a6_005`, `ref1_008`–`009`, `ref2_004`–`012`; zero AI-slop stock footage, zero ESRB/logos, zero mid-clip jump cuts).
* **Training:**
  * **Exp 02 (`rank=16, alpha=16`, `10` epochs = `120` steps, `--fp8_base`, A100):** `7m 05s` (`3.58s/it`), final `avr_loss=0.121`.
  * **Exp 04 (`rank=32, alpha=16`, `8` epochs = `96` steps, heading-aware captions, A100):** `5m 41s` (`3.60s/it`), final `avr_loss=0.116`.
* **Evaluation (`seed=42`, `35` steps, `CFG=6.0`):**

| Variant | CLIP Temporal Sim | Flow Mean (px/frame) | Flow Jitter | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| `Base T2V (Coastal)` | 0.9654 | 3.496 | 1.606 | Fused Lambo + roadster into one conjoined vehicle |
| `Entangled LoRA E6 (Coastal)` | 0.9654 | 3.551 | 1.949 | Cleanly separated cars + sweeping chase cam (beat Epoch 10's stripe overfit) |
| `Disentangled LoRA E6 (Coastal)` | **0.9796** | 1.729 | **0.962** | Highest temporal coherence, half the jitter; black car flipped rear-chase |
| `Entangled LoRA E6 (Tunnel)` | 0.9710 | 1.548 | 0.518 | **Backwards Porsche bug:** Porsche faces camera, Ferrari faces away |
| `Disentangled LoRA E6 (Tunnel)` | 0.9648 | **2.336** | 1.203 | **Bug fixed:** Both cars drive forward away from camera (+51% motion) |

---

## 3. Genuine Engineering Surprises (Knowledge Base Core)

1. **The `float32` VAE Decode VRAM Cliff (L4 `21.35 / 22.03 GiB`):** `Wan2.1-T2V-1.3B` finished 100% of all 35 diffusion steps on L4, then OOM'd inside `AutoencoderKLWan.decode` because `pipe.to("cuda")` left the DiT + text encoder in VRAM while decoding 81 frames in `float32`. `enable_model_cpu_offload()` resolved it cleanly.
2. **The `53.0 GB` System RAM Staging Cliff on L4:** Even *with* `enable_model_cpu_offload()`, loading `Wan2.1-I2V-14B` (`bfloat16` DiT shards + `float32` VAE + `float32` CLIPVisionModel) hit L4's 53 GB System RAM ceiling at shard `8/14`, causing a silent Linux OOM-kill (`AsyncIOLoopKernelRestarter`). On A100 High-RAM, `I2V-14B` still peaked at **`34.60 GB` GPU VRAM**—showing how large 81-frame 3D attention activations are even under offloading.
3. **Prompt Sensitivity > Hyperparameter Sweeps:** Removing two words (`"neon-lit"`) eliminated floating sky lightning artifacts in `T2V-1.3B` immediately, whereas scaling `steps` (`20 → 35`, +63% latency) or `CFG` (`6.0 → 8.0`, zero latency/VRAM cost) did not fix composition.
4. **Garbage Keyframe In = High-Budget Garbage Out:** `I2V-14B` had dramatically better overtake physics than `1.3B`, **but** running `SDXL` below its native 1024px training resolution (`512x896`) produced a blurry single concept car (`keyframe_sdxl.png`), which `I2V-14B` faithfully animated into a random open-cockpit racer.
5. **The `4k+1` Frame-Count Trap:** Slicing `3.0s @ 16fps` produces `48` frames, while Wan 2.1's 3D VAE requires `4k+1` (`45` or `49`). `target_frames = [49]` would have silently skipped all 12 clips; lowering to `[45]` fixed it.
6. **Uniform Captions Entangle Opposing Headings:** Our 12 clips were skewed `8:2` (front-facing approaching vs. rear-chase). Uniform captions (`vgl_style, dynamic cinematic motion, high detail`) caused the LoRA to hedge on unseen multi-car prompts by rendering one car forward and one backwards (`Entangled E6 Tunnel`). Relabeling captions with explicit camera headings (`front-facing rolling shot` vs. `rear-chase tracking shot`)—without changing a single pixel of video—fixed the backwards-Porsche bug.
7. **Epoch 6 Beat Epoch 10:** On 12 clips (`120` steps), Epoch 10 began overfitting a white/yellow racing-stripe artifact from `ref2_009`/`012` onto the Lamborghini, whereas Epoch 6 kept clean paint and full style transfer.

---

## 4. Public-Release Compliance & Next Steps for Downstream Agents

### Copyright / IP Compliance (Required Before Making Repo Public)
* **Do NOT publish** the raw game-trailer source clips (`a6_*`, `ref1_*`, `ref2_*`) or the `.safetensors` LoRA weights trained on copyrighted *Asphalt 6* / *NFS* trailers to public GitHub or Hugging Face. `.gitignore` already excludes `*.mp4` and `*.safetensors`—verify git history (`git log --stat`) has zero media/weight blobs before flipping visibility to `public`.
* **Safe to publish:** All Python scripts, notebooks (`01`–`04`), markdown research logs, JSON telemetry (`ablation_metrics.json`, `eval_metrics_04.json`), and the synthetic AI-generated comparison `.mp4`s (`comparison_grid.mp4`, `tunnel_entangled_vs_disentangled.mp4`) as portfolio demo media.
* **If public weights are desired:** Re-run Notebook 02 using self-recorded HUD-off gameplay or verified CC0 real-world driving footage.

### Recommended Next Actions for a Polish / Portfolio Agent
1. **Commit Verified Metrics:** Add `results/ablation_metrics.json` and `results/eval_metrics_04.json` (plus a matplotlib/static chart of Epoch/Metric comparisons) into the repo.
2. **Add Unit Tests (`tests/`):** Add lightweight `pytest` coverage for `scripts/slice_video_clips.py` (interval math / `4k+1` safety), `scripts/make_comparison_grid.py` (FFmpeg filter-graph construction), and `scripts/make_clip_contact_sheet.py`.
3. **Sync `README.md`:** Update `README.md` to include Notebook 04, the 3 helper scripts in `scripts/`, and a concise summary table of the key findings from `RESEARCH_PLAN.md`.
4. **Next Technical Frontier (Optional):** Add `05_vace_physics_control.ipynb` using `Wan2.1-VACE` (depth + optical-flow conditioning from a deterministic 3D driving simulator) to enforce rigid-body vehicle physics rather than relying solely on LoRA priors.

---

## 5. Branch Split (`main` vs. `exp/camera-angle-control`)

* **`main` (Original Discovery Story — Intact):** Preserves the original `coastal_comparison_frames.png` (`512x896` sub-native SDXL keyframe middle panel) alongside the Backwards-Porsche Tunnel fix (`tunnel_comparison_frames.png`), matching what is live on `prasi.dev/projects#videogen`.
* **`exp/camera-angle-control` (Dedicated Camera-Choreography Branch):** Isolates the follow-up experiments (`CAMERA_CONTROL.md`, `768x1344` native SDXL keyframe, `05_vace_keyframe_plus_lora.ipynb`, `vace_comparison_frames.png`, and `vace_vs_i2v14b_grid.mp4` showing `I2V-14B` steady cam vs. `VACE 1.3B + LoRA E6` 180-degree *NFS* rear-chase orbit).
* **For Downstream Git / Portfolio Agents:** Keep `main` and `exp/camera-angle-control` as separate branches unless explicitly asked to promote `exp/camera-angle-control` onto `prasi.dev` as a second/follow-up showcase card.
