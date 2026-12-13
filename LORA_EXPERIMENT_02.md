# Experiment 02: Teaching a 1.3B Video DiT Arcade-Racing Cinematography

> **Status:** Pre-training brief locked before running `notebooks/02_wan21_lora_finetune.ipynb` on A100.

## 1. What We Are Doing Now
In Notebook 01, raw `Wan2.1-T2V-1.3B` (`seed=42`) produced clean dusk coastal visuals once `"neon-lit"` was removed, **but** both supercars stayed locked at a stiff, conveyor-belt spacing with flat lighting. Meanwhile, `Wan2.1-I2V-14B` showed genuine overtake physics (`34.60 GB` peak VRAM), proving the motion prior exists at scale—just not cleanly in raw 1.3B T2V.

In **Experiment 02**, we test whether a lightweight **rank-16 `networks.lora_wan` adapter** (`lr=2e-4`, `discrete_flow_shift=3.0`, `--fp8_base`) trained on **12 curated, cut-free clips** for **10 epochs (120 steps)** can transfer **wet-asphalt reflections, headlight bloom, and dynamic multi-car camera sweeps** onto `Wan2.1-T2V-1.3B` without needing a 14B model.

---

## 2. Dataset Curation Pipeline (Zero AI Slop, Zero Jump Cuts)

To avoid **model collapse** (training on recycled AI stock footage) and **camera-teleportation artifacts** (training on fast trailer cuts), we built a two-stage local curation pipeline:

1. **Scene-Aware Slicing (`scripts/slice_video_clips.py --scene-aware`):**
   * Ran FFmpeg scene-cut detection (`gt(scene, 0.28)`) with a `0.15s` safety margin across 4 source videos (*Asphalt 6* intro, *NFS Hot Pursuit*, *NFS Most Wanted*, *MotorTrend World's Greatest Drag Race*).
   * Extracted **143 cut-free 3.0s clips** normalized to `832x480 @ 16fps` (48 frames, audio stripped).
2. **Bulk Contact-Sheet Curation (`scripts/make_clip_contact_sheet.py`):**
   * Rendered start/mid/end frame triplets (`eq(n,0)+eq(n,24)+eq(n,47)`) into labeled PNG sheets.
   * Rejected ESRB rating screens, Gameloft/EA logos, empty mountain establishing shots (`ref1_003`–`007`), fast montage dissolves, and host-talking / black-fade runway clips (`ref3`).

### Final 12-Clip Curated Set (`vgl_style`)
| Clip ID | Source | Visual Role |
| :--- | :--- | :--- |
| `a6_005` | *Asphalt 6* Intro | Yellow Murciélago, red Ferrari, white Aston Martin in blue tunnel |
| `ref1_008` | *NFS Hot Pursuit* | Red supercar on mountain pass with smooth tracking pan |
| `ref1_009` | *NFS Hot Pursuit* | Mountain highway chase with police helicopter |
| `ref2_004` | *NFS Most Wanted* | Silver Porsche 911 cruising wet downtown street |
| `ref2_005` | *NFS Most Wanted* | Police Charger pursuit on wet asphalt, flashing lights |
| `ref2_006` | *NFS Most Wanted* | Police Charger approaching camera, headlight bloom |
| `ref2_007` | *NFS Most Wanted* | Black McLaren MP4-12C & silver Porsche **side-by-side** |
| `ref2_008` | *NFS Most Wanted* | Police Charger & Police Corvette **side-by-side** |
| `ref2_009` | *NFS Most Wanted* | White Lamborghini Aventador low-angle side pass |
| `ref2_010` | *NFS Most Wanted* | Black Ford Raptor + urban street chase |
| `ref2_011` | *NFS Most Wanted* | Police Charger pack rolling down wet street |
| `ref2_012` | *NFS Most Wanted* | Blue Shelby Cobra, Black McLaren, and Raptor **side-by-side** |

---

## 3. Honest Pre-Training Expectations & Failure Modes

### Expected Wins
* **Lighting & Specular Grade:** `ref2_004`–`012` share a cohesive wet-asphalt reflection and headlight-bloom aesthetic; `Base + LoRA` should look noticeably punchier than `Base T2V` by **Epoch 4–6**.
* **Multi-Car Framing & Sweep:** Four of the 12 clips feature multi-car side-by-side rolling shots (`a6_005`, `ref2_007`, `008`, `012`), which should loosen the conveyor-belt lockstep seen in Notebook 01.

### Known Risks & Failure Modes to Watch
1. **Concept Bleed (Police Lightbars & Skyscrapers):** 5 of the 12 clips contain police Chargers/Corvettes or downtown buildings. With uniform default captions (`vgl_style, dynamic cinematic motion, high detail`), later epochs (**8–10**) may bleed police lightbars or city skyscrapers into our *"coastal highway"* eval prompt.
2. **Overfitting Sweet Spot (`120` total steps):** At `12 clips × 10 epochs`, **Epoch 6 or Epoch 8** will likely outperform Epoch 10 before the LoRA memorizes specific `ref_2` street intersections.
3. **The `4k+1` Frame-Count Trap (Caught Pre-Run):** `3.0s @ 16fps` yields `48` frames, whereas Wan 2.1's 3D VAE requires `4k+1` frames. Setting `target_frames = [49]` would have silently skipped all 12 clips; fixed to `target_frames = [45]` in PR #8.

---

## 4. What We Are Genuinely Excited to See
* **120-step steering sensitivity:** Can just 12 clips (36 seconds of curated video!) measurably shift the motion and lighting prior of a 1.3B flow-matching DiT on `seed=42`?
* **The Epoch Curve in Notebook 03:** Watching `Base T2V` vs. `LoRA` side-by-side in `comparison_grid.mp4`—and seeing the exact checkpoint where style transfer peaks before concept bleed or motion stiffness kicks in.
