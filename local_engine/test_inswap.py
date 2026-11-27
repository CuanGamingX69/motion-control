#!/usr/bin/env python3
"""v4 test: YuNet landmarks + ArcFace embedding + inswapper, one frame at a time."""
import sys, cv2, numpy as np, onnxruntime as ort, os
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("LOCAL_ENGINE_MODELS", os.path.join(BASE, "models"))
det = cv2.FaceDetectorYN_create(os.path.join(MODEL_DIR, "yunet.onnx"), "", (320, 320), 0.9, 0.3, 5000)
rec = ort.InferenceSession(os.path.join(MODEL_DIR, "w600k_r50.onnx"), providers=["CPUExecutionProvider"])
swap = ort.InferenceSession(os.path.join(MODEL_DIR, "inswapper_128.onnx"), providers=["CPUExecutionProvider"])

TPL112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                   [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)

def landmarks(img):
    det.setInputSize((img.shape[1], img.shape[0]))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda r: r[2] * r[3])
    return np.array([(f[4], f[5]), (f[6], f[7]), (f[8], f[9]),
                     (f[10], f[11]), (f[12], f[13])], np.float32)

def align(img, kps, size):
    dst = TPL112 * (size / 112.0)
    M = cv2.estimateAffinePartial2D(kps, dst, method=cv2.RANSAC, ransacReprojThreshold=3)[0]
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR), M

def blob(bgr):
    # inswapper_128 expects RGB in [0,1] (verified empirically: [-1,1] input -> degenerate mask output)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb / 255.0).transpose(2, 0, 1)[None]

def rec_blob(bgr):
    # ArcFace recognition (w600k_r50) expects RGB in [-1,1] -- NOT the same as inswapper!
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    return ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None]

def embedding(char_img):
    kps = landmarks(char_img)
    assert kps is not None, "no face in character image"
    aligned, _ = align(char_img, kps, 112)
    emb = rec.run(None, {"input.1": rec_blob(aligned)})[0][0]
    return emb / (np.linalg.norm(emb) + 1e-9)

def swap_frame(frame, emb):
    kps = landmarks(frame)
    if kps is None:
        return frame, False
    aligned128, M = align(frame, kps, 128)
    out = swap.run(None, {"target": blob(aligned128), "source": emb[None].astype(np.float32)})[0][0]
    swapped128 = np.clip(out.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
    swapped128 = cv2.cvtColor(swapped128, cv2.COLOR_RGB2BGR)
    # feathered face mask on the 128 aligned face
    mask128 = np.zeros((128, 128), np.uint8)
    cv2.ellipse(mask128, (64, 70), (48, 58), 0, 0, 360, 255, -1)
    mask128 = cv2.GaussianBlur(mask128, (21, 21), 0)
    Minv = cv2.invertAffineTransform(M)
    warped = cv2.warpAffine(swapped128, Minv, (frame.shape[1], frame.shape[0]),
                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wmask = cv2.warpAffine(mask128, Minv, (frame.shape[1], frame.shape[0]),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = (wmask.astype(np.float32) / 255.0)[..., None]
    return (warped * m + frame * (1 - m)).astype(np.uint8), True

if __name__ == "__main__":
    char = cv2.imread(sys.argv[1])
    emb = embedding(char)
    print("embedding norm:", float(np.linalg.norm(emb)), flush=True)
    for path in sys.argv[2:]:
        frame = cv2.imread(path)
        out, ok = swap_frame(frame, emb)
        name = os.path.splitext(os.path.basename(path))[0] + "_v4swap.jpg"
        cv2.imwrite(name, out)
        print(path, "->", name, "swapped" if ok else "SKIPPED", flush=True)
