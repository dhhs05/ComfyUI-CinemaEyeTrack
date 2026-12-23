# ComfyUI-CinemaEyeTrack (`v1.2.2`)

**Void Carbon & Smoked Crimson** (**Nodes 2.0 / Vue.js compatible**) studio **eye tracking, hybrid 3D gaze estimation, VAE-legible driving video rendering, reference eye retargeting, interactive keyframe gaze editing, and closed-loop faceswap eye auditing** for ComfyUI.

Engineered specifically for modern video/image faceswap and character-edit pipelines (**MiniMax H3 Masked / Fun ControlNet**, **FLUX 2–3 Klein Image Edit**, and **Qwen Image 2.1**).

## Latest in v1.2.2 (Void Carbon Theme & Nodes 2.0)
- **Void Carbon & Smoked Crimson Signature Theme + Nodes 2.0 (Vue.js Frontend) Compatibility:** Restyled both node cards, 2D Gaze Pad, Eye Radar SVG, and full-screen Gaze Editor & Swap Critic modal to the signature IPS/VA-tuned **Void Carbon & Smoked Crimson** palette (`#261419` / `#100f11` / `#0b0a0c` / `#070608` / `#b85364`), plus hardened `safeWidgets()` guards, `addDOMWidget` / `addCustomWidget` + `removeWidget()`, `getBounding()` auto-sizing, and bidirectional `widget.setValue()` Subgraph Parameter Panel sync.

## Previous Release (v1.2.0 — VRAM & RAM Optimization)
- **Zero Idle VRAM (`engine_l2cs.py`):** L2CS-Net Gaze360 automatically offloads from CUDA back to CPU RAM immediately after `track_video_sequence()` completes (re-loads to GPU in `<15 ms` on demand), freeing 100% of idle VRAM during diffusion sampling. Added `POST /cinema_eyetrack/clear_cache` to release sessions and L2CS completely on demand.
- **Automatic Low-RAM Wired-Output Optimization (−80% to −90% RAM):** Both `CinemaEyeGazeTracker` and `CinemaEyeGazeEditorAndCritic` inspect ComfyUI's live `PROMPT` graph + JS-synced `wired_outputs` (Reroute/bypass/`SetNode→GetNode`/mute aware) to skip allocating and rendering unwired heavy video buffers (`h3_eye_driving_video`, `retargeted_ref_eyes`, `eye_mask`, `periocular_mask`, `debug_overlay`, `bad_frames_mask`, `critic_overlay`) and reuse `driving_images` zero-copy when `reference_face` is unwired.
- **Zero-Spike Pre-Allocation & Single-Keyed Byte-Bounded Cache:** Eliminated the 4× float32 temporary spike in `_tensor_to_u8_batch`, fixed per-frame `_extract_mask_frame` slicing, replaced `list.append` + `np.stack` with pre-allocated `np.empty` buffers, and upgraded `_EYE_TRACK_CACHE` to a single-keyed (`session_id` alias) `≤ 3`-session / `≤ 1.5 GiB` LRU cache with modal canvas teardown on close.

---

## Included Nodes (2-Node Suite)

### 1. `CinemaEyeGazeTracker` (*Cinema Eye & Gaze Tracker*)
- **Commercial-Safe Default Engine (`mediapipe_hybrid_apache2` — Apache-2.0):**
  - Runs Google MediaPipe FaceLandmarker (`face_landmarker.task`) extracting **478 3D landmarks** (including 10 dedicated iris landmarks `468–477`), **52 ARKit blendshapes**, and 4×4 facial transform matrix (with automatic `ai-edge-litert` fallback if `mediapipe.tasks` is absent).
  - Solves stable 6-DoF head pose via `SOLVEPNP_EPNP` initialization + `SOLVEPNP_ITERATIVE` refinement on 6 canonical landmarks.
  - **Hybrid Eye-in-Head Gaze:** Combines deterministic iris-in-canthus horizontal offset (`yaw`) with ARKit `eyeLookUp`/`eyeLookDown` blendshape pitch (`pitch`, immune to eyelid-following vertical under-read).
  - Supports **W7-G2 single-frame camera calibration**, **biological conjugate eye lock**, **4-state `AngleKalman2D` saccade-preserving smoothing**, **EAR + blendshape blink gating**, and **saccade velocity tagging**.
- **Steep-Profile Neural Fusion (`mediapipe_plus_l2cs` — Apache-2.0 + MIT):**
  - Blends in self-contained PyTorch ResNet50 **L2CS-Net Gaze360** (`models/gaze/L2CSNet_gaze360.pkl`) automatically when head yaw exceeds `±20°` or eye aperture confidence drops.
- **Opt-In Non-Commercial Fallback (`facepoints_gnm_nc` — CC BY-NC 4.0):**
  - Explicitly flagged non-commercial opt-in hook for `myned-ai/facepoints` 620-point HRNet-W48 weights with hard EAR blink clamping.
- **Side-Profile & Silhouette Resilience (`v1.1.0`):**
  - **`profile_occlusion_guard`:** Automatically detects side-profile turns (`|head_yaw| >= 36°` cross-checked against perspective eye-width foreshortening and 3D `z`-depth) and excludes the nose-occluded far eye from gaze weighting, blink gating, `h3_eye_driving_video`, `eye_mask`, and `periocular_mask`.
  - **`silhouette_gap_fill`:** Bridges `>78°` MediaPipe silhouette drop-outs via smoothstep interpolation (or `face_mask` centroid-tracked hold) + standalone GPU **L2CS-Net Gaze360** inference so `h3_eye_driving_video` never flashes black.
- **8 Outputs:**
  1. `h3_eye_driving_video` (`IMAGE`) — VAE-legible driving sequence (`h3_vae_bold`, `mediapipe_enhanced`, `iris_gaze_rays`, `crease_plus_eyes`) scaled via `vae_patch_scale` to survive 16× VAE / 32× DiT patch compression.
  2. `retargeted_ref_eyes` (`IMAGE`) — Target `reference_face` eyes warped to match the driving gaze, blink closure, and orbital tension (ideal for FLUX Klein / Qwen Image 2.1 / H3 Image Edit keyframe prep).
  3. `eye_mask` (`MASK`) — Tight anatomical eyeball + lid aperture mask.
  4. `periocular_mask` (`MASK`) — Full periocular expression band (brows, lid creases, crow's-feet, tear troughs, glabella).
  5. `eye_expression_prompt` (`STRING`) — Deterministic positive-phrasing viewer-perspective gaze & expression prompt snippet.
  6. `eye_track_data` (`EYE_TRACK_DATA`) — Structured session bundle passed to Node 2.
  7. `telemetry_json` (`STRING`) — Full tracking, license, blink, and saccade JSON report.
  8. `debug_overlay` (`IMAGE`) — VFX HUD overlay with iris rings, 3D gaze vectors, and live yaw/pitch/EAR badges.

### 2. `CinemaEyeGazeEditorAndCritic` (*Cinema Eye Gaze Editor & Swap Critic*)
- **Interactive AusBoss Full-Screen Modal (`PromptServer` HTTP Routes):**
  - Scrub frames along a 60 FPS telemetry timeline plotting Yaw°, Pitch°, Blink bars, Keyframe diamonds, and Critic Fail flags.
  - Drag gaze vectors directly on the viewport or 2D Gaze Pad, **click `🎯 Pin Target (x,y)` directly on any object/co-actor in frame** (with vestibulo-ocular head-pose inversion and keyframeable `target_xy` / `target_depth` for moving targets), force clean blinks (`Auto` | `Force Open` | `Force Blink`), and dial periocular expression deltas (`Squint`, `Wide Eyes`, `Brow +/-`) with `Smoothstep` / `Linear` / `Step` keyframe interpolation.
  - Live `<25 ms` single-frame server preview across all 6 layers (`Debug`, `H3 VAE`, `Ref Eyes`, `Swap Critic`, `Eye Mask`, `Peri Mask`) + one-click selective upstream `↻ Refresh`.
- **Closed-Loop Swap Critic:**
  - Wire optional `generated_images` from your MiniMax H3 / FLUX Klein / Qwen 2.1 faceswap output to compute exact 3D spherical gaze MAE (°), blink sync mismatches, and periocular expression deltas.
  - Automatically outputs **`bad_frames_mask`** (`[T, H, W]` periocular mask strictly on failing frames, black on passing frames) ready for targeted second-pass eye repair.

---

## Models Used (Zero Extra Pip Installs Required)

| Model File | Path | License | Role |
| :--- | :--- | :--- | :--- |
| `face_landmarker.task` | `ComfyUI/models/mediapipe/` | **Apache-2.0** | Default 478-pt 3D landmarks + 10 iris pts + 52 ARKit blendshapes |
| `L2CSNet_gaze360.pkl` | `ComfyUI/models/gaze/` | **MIT** | Optional neural gaze fallback on steep profiles |
| `facepoints` *(opt-in)* | `ComfyUI/models/facepoints/` | **CC BY-NC 4.0** | Non-commercial opt-in high-density landmark fallback |
