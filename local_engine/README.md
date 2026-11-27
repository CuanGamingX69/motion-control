# Motion Control Local Engine — face-swap dance, no external web

Renders a 15-second dancing video locally with **OpenCV + ffmpeg only**.
No website, API, login, credit or quota at render time. The YuNet face
detector model (`yunet.onnx`, 228 KB) is downloaded once on first run and
then runs offline forever.

## What it does

- Motion video = the real dance, frame by frame (LovaLook reference).
- Character image = the face source (Warung Girl).
- Output = 15 s mp4, same resolution/duration/audio as the motion video.

## How it works (v3)

1. YuNet DNN detects the face and 5 landmarks (eyes, nose, mouth corners)
   in every frame — stable even when the dancer laughs, tilts or turns.
2. A similarity transform maps the character's landmarks onto the dancer's.
3. Only the **upper face** (brows–eyes–nose bridge) is swapped; the
   dancer's own mouth, chin and jaw stay, so expressions stay real.
4. Landmarks are smoothed over time; a missed detection reuses the last
   good landmarks for up to 12 frames. Blending is Poisson
   (`seamlessClone`).

## Usage

```bash
python3 face_swap_dance.py <character.jpg> <motion_15s.mp4> <output.mp4>
```

Needs: Python 3.10+, `opencv-python-headless` (4.10+), `numpy`, `ffmpeg`.

## Honest limits (verified 27 Nov 2026)

- v1 (rigid box paste): double face on turned heads — failed QC.
- v2 (Haar eye alignment): eye detector picked wrong pairs on laughing
  frames, face smeared — failed QC.
- v3 (YuNet landmarks, upper-face only): watchable, no glitches, dance
  motion exact — but identity transfer is subtle: the result still reads
  mostly as the reference dancer, because mouth/chin/jaw (kept on
  purpose) carry a lot of identity. A full-body re-render would need a
  diffusion model (GPU / API) — that is out of scope for this engine.
- v4 (`face_swap_dance_v4.py`): real full-face swap via InsightFace
  INSwapper + ArcFace embedding + YuNet tracking. Identity transfer
  measured: swapped face vs source character 0.799 cosine, vs original
  dancer 0.211 — the character actually reads as the character now,
  while pose/expression stay the dancer's. Needs `insightface` +
  `onnxruntime` and models in `~/.insightface/models/` (buffalo_l +
  inswapper_128.onnx, 529 MB, downloaded once, then offline). Slow on a
  CPU-only VM (~4–6 s/frame); run long renders in the background.
  Two traps: the source embedding MUST go through the model's `emap`
  matrix first (raw embedding = generic face), and inswapper input is
  RGB in [-1,1] while its output is RGB in [0,1] — use the official
  `INSwapper.get()`, do not re-implement it.

```bash
python3 face_swap_dance_v4.py <character.jpg> <motion.mp4> <output.mp4>
```
