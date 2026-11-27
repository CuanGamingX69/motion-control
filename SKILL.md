# Motion Control

## Pick the route

- Use Dreamina Motion Transfer first when the user has a character image and a motion video and wants a finished clip without installing anything.
- Use Wan 2.2 Animate when the user wants a repeatable open route or a character replacement inside existing footage and has a capable GPU or a hosted GPU.
- Use Google Flow only as a fallback when Dreamina is unavailable or its credits are gone, because Flow invents motion from a text prompt and does not transfer motion from a reference video.
- Ask the user which route to use only when the choice changes cost or quality in a way they have not already settled.

## Prepare the inputs

- Ask for two files when either is missing, a character image and a motion reference video.
- Accept a character image only as JPG or PNG and only when it is 10 MB or smaller.
- Accept a motion video only as MP4 or MOV and only when it is 100 MB or smaller.
- Keep the character image to one clear character with face, hair, clothing and full body visible when the motion needs legs or arms.
- Keep the motion video to one clear performance with one person, a locked camera, visible joints and a simple sequence of actions.
- Trim the motion video before upload when it is longer than the route allows.
- Run `scripts/motion_control_prep.py` on both files before any generation and read its manifest before choosing Lite or Standard.
- Fix any file the script flags as too large, too long or unreadable instead of uploading it and hoping the site trims it correctly.

## Write the motion prompt

- Write the prompt in English and keep it under 2500 characters.
- Name the character image as the only source for face, hair, clothing, proportions and visual style.
- Name the motion video as the only source for rhythm, body positions and timing.
- Describe the action as one short ordered sequence with a clear start pose, two or three moves and a clear end pose.
- State the camera separately from the body motion and say locked off at eye level unless the user asks for camera movement.
- State the setting, lighting and framing in one short sentence.
- End the prompt by forbidding extra people, duplicated limbs, changed clothing, text, logos and watermarks.
- Keep the prompt to one performance when the motion video contains several unrelated actions, and trim the video to that one performance first.

## Generate in Dreamina

- Open Dreamina Motion Transfer in a browser task and pass the prepared character image, the prepared motion video and the written prompt.
- Choose Recreate Lite when the motion video is 4 to 15 seconds and choose Recreate Standard when it is 4 to 30 seconds.
- Choose 720p by default and choose 1080p only when the user asks for it or the clip is a hero post.
- Check the credit cost shown on the Dreamina page before confirming generation and report it to the user when it is not free.
- Sign in only through the browser task and never paste a password or a one time code into chat.
- Download the finished video before closing the browser task and save it under `~/workspace/motion-control/` with the character name and the date in the file name.

## Check the result

- Read the finished video with `ffprobe` and confirm duration, resolution and file size.
- Extract frames at the start, middle and end and read them back yourself.
- Confirm the face, clothing and proportions match the character image through the whole clip.
- Confirm the body follows the motion video in order and that hands, feet and limbs stay intact.
- Confirm no extra person, text, logo or watermark appeared.
- Report a failed check plainly with the timestamp where it breaks and simplify the prompt or trim the motion video before regenerating.
- Hand the video over as an attachment with its duration, resolution and the route used.

## Use Wan 2.2 Animate when Dreamina is not the right fit

- Use Wan 2.2 Animate 14B for character animation and character replacement, released 19 September 2025 under Apache 2.0.
- Choose Move mode to animate a character image with a driving video and choose Mix mode to replace the performer inside existing footage while keeping the scene.
- Keep the driving video between 2 and 30 seconds, under 200 MB, in MP4, AVI or MOV, with smallest side over 200 pixels, biggest side under 2048 pixels and aspect ratio between 1 to 3 and 3 to 1.
- Keep the same limits for the reference image where they apply.
- Run it in ComfyUI with the WanVideoWrapper nodes and the official Animate workflow when a GPU is available.
- Use FP8 weights on a 16 GB card at 512 by 768 and BF16 weights on a 24 GB card at 720 by 1280.
- Start with 28 steps, CFG 5.5, euler sampler and motion strength 0.75, then adjust only one setting at a time.
- Do not attempt a local run on this VM, because it has no GPU and no torch installed, so a local run is not possible here.
- Use a hosted GPU or a hosted Wan Animate space instead and record which host, model file and settings were used.

## Run Wan 2.2 Animate on Google Colab

- Use Google Colab at colab.research.google.com when the user asks for a free GPU, because Colab is the Google notebook service with a GPU and Google Labs itself has no GPU notebook.
- Expect a free Colab GPU to be a T4 with about 15 GB VRAM, 15 to 30 hours per week, a 12 hour session cap, a 90 minute idle timeout, no GPU guarantee and ephemeral disk, so save every finished video to Google Drive before the session ends.
- Do not load the full 28 GB Animate 14B BF16 model on a free T4, because it will run out of memory.
- Use Wan2GP with INT8 or FP8 quantization plus CPU offload, or a GGUF Q4 or Q5 Animate model, at 480p in 832 by 480 or 480 by 832, 49 to 81 frames and about 20 steps.
- Use the ready notebook topslave wan2.2-google-colab for the full Wan 2.2 suite, section 6 for Animate, and select A100 for the full 14B models or T4 or L4 only for the 5B model.
- Use the Skquark notebook Wan2.2_Animate_Colab.ipynb as the second ready notebook for Animate only.
- Enable the offload flags offload_model, convert_model_dtype and t5_cpu when the notebook offers them, drop resolution to 832 by 480 on an out of memory error, and switch to the 5B model only when Animate itself is not needed.
- Use Colab Pro at 9.99 dollars per month only when the user asks for it, because Pro unlocks occasional L4 and A100 access and a free T4 does not guarantee either.
- Use Kaggle Notebooks as the free alternative when Colab gives no GPU, because Kaggle publishes about 30 GPU hours per week and 12 hour sessions, but each Kaggle GPU is still a 15 GB T4, so the same quantized 480p limits apply.
- Mount Google Drive first, download only the Animate model, upload the prepared character image and trimmed motion video, run section 6, then copy the output to Drive and download it to `~/workspace/motion-control/` with the character name and the date in the file name.
- Record the Colab GPU shown by nvidia-smi, the notebook used, the model file, the resolution and the steps, because a later run on a different GPU will not reproduce the same result.

## Fall back to Google Flow

- Use Flow Frames to Video with the character image as the first frame when no true motion transfer route is available.
- Describe the motion in words in the Flow prompt, because Flow has no motion reference video input.
- Use Omni 1.2 Flash at 720p in 9 by 16 for the cheapest run and record the credit cost before generating.
- Keep each Flow generation to 8 seconds and extend it only when the user asks for a longer clip.

## Stay inside the rules

- Use only a character image and a motion video the user owns or has permission to use.
- Use only an original character or an adult the user has consent from, and never animate a real person without their consent.
- Never present a motion transfer result as frame by frame motion capture data or as an editable rig, because the output is a generated video only.
- Never claim a local Wan run succeeded when it was not run, and never claim Dreamina is free when the page shows a credit cost.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Websites

- [Dreamina Motion Transfer](https://dreamina.capcut.com/id-id/ai-video/photo-motion-transfer-ai) for the browser route, with character image plus motion video plus prompt.
- [Dreamina Character Animation](https://dreamina.capcut.com/id-id/ai-video/character-animation-motion-reference) for the same workflow described from the character side.
- [Kling Motion Control on WeShop](https://www.weshop.ai/id/models/kling-motion-control) for an alternative paid route, with 50 credits per second at 720p Standard and 75 credits per second at 1080p Pro, output 3 to 10 seconds and reference video 3 to 30 seconds.
- [Wan 2.2 Animate guide](https://aiofm.info/en/guides/wan-2-2-animate) for the open ComfyUI route, model files, VRAM needs and sampler settings.
- [Wan2.2 Google Colab notebook](https://github.com/topslave/wan2.2-google-colab) for the full suite, section 6 for Animate 14B, with A100 recommended for 14B models.
- [Wan2.2 Animate Colab notebook](https://github.com/Skquark/AEI-Colab-Notebooks) for the Animate only notebook Wan2.2_Animate_Colab.ipynb.

## What this is verified on

- Screenshot match on 27 November 2026, the Dreamina page uses the same Indonesian labels as the screenshot, the same JPG and PNG 10 MB character limit, the same MP4 and MOV under 30 second 100 MB motion limit and the same optional prompt up to 2500 characters.
- Dreamina Lite accepts a motion video of 4 to 15 seconds and Standard accepts 4 to 30 seconds, both default to 720p and offer 1080p.
- Wan 2.2 Animate limits, modes, VRAM needs and sampler settings were checked against the Wan guides on 27 November 2026.
- No Dreamina public API for motion transfer was found, so the Dreamina route is browser only and is not presented as an API.
- No local Wan run was done on this VM, because it has no GPU, so the local route is recorded as not possible here and not as tested.
- Dreamina file upload BLOCKED in cloud browser on 27 November 2026, both Environment 1 and Environment 2, for the 15 second Warung Girl test. Sign in worked, the Recreate Motion Transfer page opened with Standard and 720P, the cost showed 268 credits against a 321 balance, and no credits were spent. Every upload attempt for the character JPG and the motion MP4 failed, and plain clicks only showed the Dreamina toast that the file could not be uploaded. The Recreate UI has no Use URL import, only upload, reuse avatar and pick from Assets. Do not retry the same cloud upload, do not ask the user to upload from their phone, and use the Colab Wan route or the Flow fallback instead.
- User direction 27 Nov 2026 ~15:18 WIB: everything must be built by the agent itself, no external web, so no such blocks. The in-progress web-artifact Generate upgrade (HF Spaces backends) was cancelled the same day.
- Local Engine v3 VERIFIED 27 Nov 2026 (see `local_engine/`): YuNet landmark upper-face swap, OpenCV + ffmpeg only, model downloaded once (228 KB) then offline. Rendered Warung Girl x LovaLook dance, 15.00 s, 720x1280, 6.4 MB, 431/450 frames swapped. QC: no double face, no smearing, dance motion exact — but identity transfer is subtle (result still reads mostly as the reference dancer, mouth/chin/jaw are kept on purpose). v1 (rigid box paste) and v2 (Haar eye alignment) both failed QC and were not delivered. Anonymous Hugging Face ZeroGPU quota was exhausted the same day; IA7Cast Space errored twice; Wan-AI Space is 401-gated — do not retry any of those without an HF token or a later-day quota reset.
- Local Engine v4 VERIFIED 27 Nov 2026 (`local_engine/face_swap_dance_v4.py`): real face swap via official InsightFace INSwapper (inswapper_128.onnx, 529 MB) + ArcFace embedding (buffalo_l w600k_r50) + YuNet per-frame landmark tracking. Identity transfer measured by ArcFace cosine: swapped face vs Hikari Yagi 0.799, vs original dancer 0.211 (same-person threshold ~0.4). Two traps found while building it, both now documented in the script: (1) the source embedding MUST pass through the model's learned `emap` matrix (`latent = normed_embedding @ emap`, renormalized) — feeding the raw embedding silently produces a generic third face (self-swap cosine ~0.05); use the official `INSwapper.get()`, do not re-implement it. (2) inswapper input blob is RGB in [-1,1] (`blobFromImage` scale 1/127.5, mean 127.5, swapRB) while its output is RGB in [0,1] (`clip(255*out)`); feeding [0,1] input gives a plausible-looking but identity-less face. Slow on this CPU VM (~4-6 s/frame, 241-frame 10 s clip ≈ 20 min) — v4.1 keyframe mode (GAN every 3rd frame, re-warp between) cuts that to ~1.7 s/frame, ≈ 7 min for the same clip. Batch renders in the background. Models live in `~/.insightface/models/` (buffalo_l + inswapper_128.onnx), downloaded once, then offline; YuNet stays in `local_engine/models/`.
