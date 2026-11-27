#!/usr/bin/env python3
"""Motion Control Local Engine v3 — landmark-aligned upper-face swap.

Fully self-contained: OpenCV YuNet face detector (5 landmarks) + ffmpeg.
Model file (yunet.onnx, 228 KB) was downloaded once and lives in
local_engine/models/ — after that, everything runs offline forever.
No external website, API, login, credit or quota at render time.

v3 design (learned from v1/v2 QC failures):
  * Haar eye detection is unreliable on expressive faces -> YuNet DNN
    landmarks (eyes, nose, mouth corners) are stable even when the
    dancer laughs, tilts or turns her head.
  * A static smiling source face cannot copy an open laughing mouth ->
    only the UPPER face (brows/eyes/nose bridge) is swapped; the
    dancer's own mouth, chin and jaw stay, so expressions stay real.
  * Landmarks are smoothed over time (EMA) to kill jitter; a missed
    detection reuses the last good landmarks for up to 12 frames.
"""
import sys, cv2, numpy as np, subprocess, os

BASE = os.path.dirname(os.path.abspath(__file__))
CHAR = sys.argv[1] if len(sys.argv) > 1 else "char_smiling_frame.jpg"
MOTION = sys.argv[2] if len(sys.argv) > 2 else "motion_trimmed.mp4"
OUT = sys.argv[3] if len(sys.argv) > 3 else "warung_girl_dance_15s.mp4"
MODEL = os.path.join(BASE, "models", "yunet.onnx")
MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

def ensure_model():
    if os.path.exists(MODEL) and os.path.getsize(MODEL) > 100_000:
        return
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    print("downloading YuNet model (once, 228 KB) ...", flush=True)
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, MODEL)
    assert os.path.getsize(MODEL) > 100_000, "model download failed"

ensure_model()
det = cv2.FaceDetectorYN_create(MODEL, "", (320, 320), 0.9, 0.3, 5000)

def landmarks(img):
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    return np.array([(f[4], f[5]), (f[6], f[7]), (f[8], f[9]),
                     (f[10], f[11]), (f[12], f[13])], float)  # L eye, R eye, nose, L mouth, R mouth

char = cv2.imread(CHAR)
src = landmarks(char)
assert src is not None, "no face in character image"
print("char landmarks:", src.astype(int).tolist(), flush=True)

# upper-face mask in character coordinates: polygon from above the brows
# down to just below the nose tip, feathered.
eye_mid = (src[0] + src[1]) / 2
eye_d = np.linalg.norm(src[1] - src[0])
nose = src[2]
mask0 = np.zeros(char.shape[:2], np.uint8)
top = eye_mid - np.array([0, eye_d * 0.95])
pts = np.array([
    [eye_mid[0] - eye_d * 0.95, top[1]],
    [eye_mid[0] + eye_d * 0.95, top[1]],
    [eye_mid[0] + eye_d * 0.85, nose[1] + eye_d * 0.12],
    [eye_mid[0] - eye_d * 0.85, nose[1] + eye_d * 0.12],
], np.int32)
cv2.fillPoly(mask0, [pts], 255)
mask0 = cv2.GaussianBlur(mask0, (25, 25), 0)

cap = cv2.VideoCapture(MOTION)
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
tmp = "/tmp/_dance3_nosound.mp4"
vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
last, missed, done, swapped = None, 0, 0, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cur = landmarks(frame)
    if cur is None:
        missed += 1
        if last is None or missed > 12:
            vw.write(frame); done += 1; continue
        cur = last
    else:
        missed = 0
    cur = cur if last is None else 0.4 * cur + 0.6 * last
    last = cur
    M = cv2.estimateAffinePartial2D(src, cur, method=cv2.RANSAC, ransacReprojThreshold=3)[0]
    if M is None:
        vw.write(frame); done += 1; continue
    warped = cv2.warpAffine(char, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wmask = cv2.warpAffine(mask0, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ys, xs = np.where(wmask > 30)
    if len(xs) == 0:
        vw.write(frame); done += 1; continue
    try:
        frame = cv2.seamlessClone(warped, frame, wmask, (int(xs.mean()), int(ys.mean())), cv2.NORMAL_CLONE)
        swapped += 1
    except cv2.error:
        pass
    vw.write(frame); done += 1
    if done % 90 == 0:
        print(f"frame {done}/{n} swapped={swapped} missed={missed}", flush=True)
cap.release(); vw.release()
print(f"wrote {done} frames, swapped {swapped} -> {tmp}", flush=True)
r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-i", MOTION,
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "20", "-c:a", "aac", "-shortest", OUT], capture_output=True, text=True)
print(r.stdout, r.stderr, flush=True)
print("OUT:", OUT, flush=True)
