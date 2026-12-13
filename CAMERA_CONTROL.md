# Experiment Branch: Camera-Angle Control & Keyframe Quality (`exp/camera-angle-control`)

> **Branch Scope:** Isolated follow-up investigation kept separate from `main` so the original `512x896` discovery arc on `main` stays intact.

## 1. What This Branch Investigates
Two follow-up questions raised after the main `video-gen-lab` run:
1. **Was `I2V-14B` weak, or was its upstream `SDXL` keyframe starved?**  
   In `main`, `SDXL` ran at `512x896` (~0.45 MP), producing a blurry single concept car that `I2V-14B` animated into an open-cockpit hallucination. Restoring `SDXL` to native `768x1344` (~1.03 MP) produced a razor-sharp yellow Murciélago Roadster + blue supercar (`keyframe_sdxl_768x1344.png`), turning `I2V-14B` into a clean *Top Gear*-style coastal clip (`651.42s`, `54.94 GB` peak VRAM on A100-80GB).
2. **Can a `1.3B` model combine Frame-0 locking with our 12-clip *NFS/Asphalt* LoRA for dynamic camera choreography?**  
   Using `Wan2.1-VACE-1.3B` (`notebooks/05_vace_keyframe_plus_lora.ipynb`), we locked Frame 0 to `keyframe_sdxl_768x1344.png` (`mask=0` on frame 0, `255` on frames 1–80) and loaded `LoRA E6` at `adapter_weights=0.6`.

## 2. Key Visual Findings (`docs/assets/vace_comparison_frames.png`)
Starting from the **exact same `keyframe_sdxl_768x1344.png` (`seed=42`)**:
* **`I2V (14B)`:** Highest chassis fidelity, **but conservative camera**—holds the front-3/4 tracking angle steady while the coastal cliff & ocean cove reveal behind.
* **`VACE Base (1.3B)`:** Orbits to a front-on hero angle as the yellow car pulls ahead, with minor `1.3B` front-fascia drift by frames 40–79.
* **`VACE 1.3B + LoRA E6 (0.6)`:** Preserves the sharp Frame-0 Murciélago Roadster (`00:00–00:01`), then executes a **full 180° sweeping orbit (`00:02`) into a *NFS / Asphalt* rear-chase pursuit cam (`00:03–00:04`)**, chasing the yellow Lambo after the blue supercar.

## 3. Local Media Artifacts (Not Committed to Git)
* `Downloads\video_gen_lab_05\05_vace_lora\vace_vs_i2v14b_grid.mp4` (`I2V-14B` | `VACE Base 1.3B` | `VACE 1.3B + LoRA E6`)
* `Downloads\video_gen_lab_01_fair\comparison_grid_fair.mp4` (`Base T2V 1.3B` | `I2V-14B 768x1344` | `LoRA E6 1.3B`)
