#!/usr/bin/env python3
"""Prepare motion-control inputs for Dreamina / Wan 2.2 Animate.

Usage:
  python3 motion_control_prep.py --character IMG --motion VIDEO \
      --outdir ~/workspace/motion-control/2026-11-27-test --mode lite

Checks sizes and durations, trims the motion video to the mode limit,
and writes a contact sheet plus manifest.json. No generation happens here.
"""
import argparse
import json
import os
import subprocess
import sys


LIMITS = {
    "lite": {"max_seconds": 15, "max_mb": 100},
    "standard": {"max_seconds": 30, "max_mb": 100},
    "wan": {"max_seconds": 30, "max_mb": 200},
}


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr.strip())
    return r.stdout


def probe(path):
    out = run(["ffprobe", "-v", "quiet", "-print_format", "json",
               "-show_format", "-show_streams", path])
    return json.loads(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--character", required=True)
    p.add_argument("--motion", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--mode", choices=list(LIMITS), default="lite")
    args = p.parse_args()
    lim = LIMITS[args.mode]
    os.makedirs(args.outdir, exist_ok=True)

    for path, kinds in [(args.character, (".jpg", ".jpeg", ".png")),
                        (args.motion, (".mp4", ".mov", ".avi"))]:
        if not os.path.isfile(path):
            print(f"FAIL missing file: {path}", file=sys.stderr)
            return 2
        if not path.lower().endswith(kinds):
            print(f"FAIL bad extension for {path}, expected {kinds}", file=sys.stderr)
            return 2
        size_mb = os.path.getsize(path) / 1e6
        if size_mb > (10 if path == args.character else lim["max_mb"]):
            print(f"FAIL too large: {path} {size_mb:.1f} MB", file=sys.stderr)
            return 2

    cinfo = probe(args.character)
    minfo = probe(args.motion)
    vstream = next(s for s in minfo["streams"] if s["codec_type"] == "video")
    duration = float(minfo["format"]["duration"])
    width, height = int(vstream["width"]), int(vstream["height"])
    trimmed = min(duration, lim["max_seconds"])

    out_video = os.path.join(args.outdir, "motion_trimmed.mp4")
    if duration > lim["max_seconds"]:
        run(["ffmpeg", "-y", "-v", "error", "-i", args.motion,
             "-t", str(lim["max_seconds"]), "-c", "copy", out_video])
    else:
        run(["ffmpeg", "-y", "-v", "error", "-i", args.motion,
             "-c", "copy", out_video])

    sheet = os.path.join(args.outdir, "motion_contact_sheet.jpg")
    run(["ffmpeg", "-y", "-v", "error", "-i", out_video,
         "-vf", "fps=1,scale=320:-1,tile=3x2", "-frames:v", "1", sheet])

    cstream = next(s for s in cinfo["streams"] if s["codec_type"] == "video")
    manifest = {
        "mode": args.mode,
        "character": {"file": args.character,
                      "size_mb": round(os.path.getsize(args.character) / 1e6, 2),
                      "width": int(cstream["width"]), "height": int(cstream["height"])},
        "motion": {"file": args.motion, "duration_s": round(duration, 2),
                   "trimmed_s": round(trimmed, 2), "width": width, "height": height,
                   "aspect": f"{width}:{height}",
                   "trimmed_file": out_video},
        "contact_sheet": sheet,
        "ready_for_dreamina": duration <= 30 and trimmed >= 4,
        "note": "Trimmed to mode limit. Use trimmed file for upload.",
    }
    with open(os.path.join(args.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
