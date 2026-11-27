#!/usr/bin/env python3
"""Local Engine v4 -- real face swap (InsightFace inswapper) + YuNet tracking.

Usage: face_swap_dance_v4.py <char_image> <motion_mp4> <out_mp4> [--max-frames N]

Pipeline (all local, no external web at render time):
  - YuNet (OpenCV DNN) detects + tracks 5 face landmarks per frame (fast,
    proven on LovaLook/Nay Kz: 24/24 sampled frames).
  - Source identity: ArcFace embedding from FaceAnalysis (buffalo_l) on the
    character image, computed once.
  - Swap: official InsightFace INSwapper.get() -- the embedding is passed
    through the model's learned `emap` matrix first; feeding the raw
    embedding (v4 test 1) silently produces a generic third face.
    INSwapper also does its own paste-back mask + color handling.
  - Landmark EMA smoothing + reuse-last-landmarks (<=12 missed frames),
    same stabilizer as v3.
  - Output: 720x1280 (or source size if smaller), original fps, audio kept.
  - KEYFRAME MODE (v4.1, default every 3rd frame): the GAN (inswapper)
    is the bottleneck (~5 s/frame on this 1.5-CPU VM, resolution-independent)
    while detection + paste-back are ~0.5 s. So the GAN runs only on
    keyframes; intermediate frames re-warp the last swapped 128x128 face
    with the CURRENT frame's landmark transform and blend with a feathered
    ellipse mask. Expression stays frozen <=2 frames (~80 ms) -- invisible
    on slow motion, ~2.5x faster overall.

Models (downloaded once, then offline):
  - local_engine/models/yunet.onnx            (228 KB, opencv_zoo)
  - ~/.insightface/models/buffalo_l/*          (FaceAnalysis, ~330 MB)
  - ~/.insightface/models/inswapper_128.onnx   (529 MB, deepinsight v0.7)
"""
import argparse, os, subprocess, sys, tempfile, time

import cv2
import numpy as np


def log(*a):
    print(*a, flush=True)


class TargetFace:
    """Minimal shim: INSwapper.get only reads .kps from the target face."""

    def __init__(self, kps):
        self.kps = np.asarray(kps, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("char_img")
    ap.add_argument("motion_mp4")
    ap.add_argument("out_mp4")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--keyframe-every", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    model_dir = os.environ.get(
        "LOCAL_ENGINE_MODELS",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
    )
    yunet_path = os.path.join(model_dir, "yunet.onnx")
    if not os.path.exists(yunet_path):
        yunet_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "models", "yunet.onnx"
        )
    det = cv2.FaceDetectorYN_create(yunet_path, "", (320, 320), 0.9, 0.3, 5000)

    # --- source identity (official FaceAnalysis, once) ---
    import insightface
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    char = cv2.imread(args.char_img)
    if char is None:
        sys.exit(f"cannot read {args.char_img}")
    src_faces = app.get(char)
    if not src_faces:
        sys.exit("no face in character image")
    src_face = max(src_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    log("source face bbox:", [round(float(v), 1) for v in src_face.bbox],
        "emb norm:", round(float(np.linalg.norm(src_face.normed_embedding)), 3))

    swapper = insightface.model_zoo.get_model(
        os.path.expanduser("~/.insightface/models/inswapper_128.onnx")
    )
    log("swapper:", type(swapper).__name__)

    # --- motion video ---
    cap = cv2.VideoCapture(args.motion_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        n_frames = min(n_frames, args.max_frames)
    W, H = 720, 1280
    tmpdir = tempfile.mkdtemp(prefix="_dance4_")
    nosound = os.path.join(tmpdir, "nosound.mp4")
    writer = cv2.VideoWriter(
        nosound, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
    )

    from insightface.utils.face_align import norm_crop2

    def paste_fake(frame, fake128, kps):
        _, M = norm_crop2(frame, np.asarray(kps, dtype=np.float32), 128)
        Minv = cv2.invertAffineTransform(M)
        warped = cv2.warpAffine(fake128, Minv, (frame.shape[1], frame.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask128 = np.zeros((128, 128), np.uint8)
        cv2.ellipse(mask128, (64, 70), (48, 58), 0, 0, 360, 255, -1)
        mask128 = cv2.GaussianBlur(mask128, (21, 21), 0)
        wmask = cv2.warpAffine(mask128, Minv, (frame.shape[1], frame.shape[0]),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        m = (wmask.astype(np.float32) / 255.0)[..., None]
        return (warped * m + frame * (1 - m)).astype(np.uint8)

    def detect_kps(frame):
        det.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = det.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])
        return np.array([(f[4], f[5]), (f[6], f[7]), (f[8], f[9]),
                         (f[10], f[11]), (f[12], f[13])], np.float32)

    smoothed = None
    missed = 0
    swapped = 0
    fake128 = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= n_frames:
            break
        i += 1
        frame = cv2.resize(frame, (W, H))
        kps = detect_kps(frame)
        if kps is not None:
            smoothed = kps if smoothed is None else 0.6 * smoothed + 0.4 * kps
            missed = 0
        elif smoothed is not None and missed < 12:
            missed += 1
            kps = smoothed
        else:
            writer.write(frame)
            continue
        try:
            if (i - 1) % args.keyframe_every == 0 or fake128 is None:
                fake128, _M = swapper.get(frame, TargetFace(smoothed), src_face,
                                          paste_back=False)
                swapped += 1
            out = paste_fake(frame, fake128, smoothed)
        except Exception as e:
            log(f"frame {i}: swap failed ({e}), keeping original")
            out = frame
        writer.write(out)
        if i % 30 == 0:
            log(f"frame {i}/{n_frames} swapped={swapped} {time.time()-t0:.0f}s")
    cap.release()
    writer.release()
    log(f"wrote {i} frames, swapped {swapped} -> {nosound}")

    # --- mux original audio ---
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", nosound, "-i", args.motion_mp4,
         "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", args.out_mp4],
        check=True,
    )
    log(f"OUT: {args.out_mp4}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
