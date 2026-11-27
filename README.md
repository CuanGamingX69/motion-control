# Motion Control

Animate a character image with a motion reference video.

Routes, in order:

1. **Dreamina Motion Transfer** (browser) — Recreate Lite 4–15s, Standard 4–30s, 720p default, 1080p optional. Character JPG/PNG ≤ 10 MB, motion MP4/MOV ≤ 100 MB, optional prompt ≤ 2500 chars.
2. **Wan 2.2 Animate** (open, Apache 2.0) — Move mode animates a character image with a driving video; Mix mode replaces the performer in existing footage. 14B, 28 steps, CFG 5.5, euler, motion strength 0.75. FP8 on 16 GB at 512×768, BF16 on 24 GB at 720×1280. Free GPU via Google Colab (quantized Wan2GP, 480p) or Kaggle.
3. **Google Flow** (fallback) — Frames to Video, character as first frame, motion described in text only. 8s per generation.

## Files

- `SKILL.md` — the full skill: routes, input rules, prompt rules, generation, QC checks.
- `skill.yaml` — skill metadata.
- `scripts/motion_control_prep.py` — validates extensions/sizes, ffprobes both inputs, trims motion to the route limit, writes `motion_trimmed.mp4`, a 6-frame contact sheet, and `manifest.json`.
- `local_engine/face_swap_dance.py` — **Local Engine v3**: renders a dancing video with OpenCV + ffmpeg only, no external web. YuNet landmark upper-face swap (model downloaded once, 228 KB, then offline). Verified 27 Nov 2026: Warung Girl × LovaLook dance, 15 s, 720×1280. See `local_engine/README.md` for the honest limits.

## Known limits (verified 27 Nov 2026)

- No public Dreamina API for motion transfer was found; that route is browser-only.
- Dreamina file upload was BLOCKED in the Muse cloud browser (Environment 1 and 2): every upload attempt failed and the page only showed "File tidak dapat diunggah. Coba lagi." Sign-in worked, cost showed 268 credits against a 321 balance, no credits were spent. The Recreate UI has no "Use URL" import.
- No local Wan run is possible on a VM with no GPU.

## Web console

A companion web tool ("Motion Control") holds jobs: character upload, motion specs, readiness checks, auto prompt writer, per-route handoff cards (Dreamina / Colab Wan / Flow / Kling), result attachment and a 4-point QC checklist.
