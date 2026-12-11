# OpenEMMA - start here

**In one sentence:** OpenEMMA asks an off-the-shelf VLM to drive on nuScenes by
prompting alone. It copies the *interface* of Waymo's EMMA ([EMMA.pdf](../EMMA.pdf): everything
in and out as text, chain-of-thought before the plan) but none of its training.

There is no model here, no training code and no action head. The whole method is
[main.py](../main.py) (prompts + parsing) and [utils.py](../utils.py) (integration + drawing).

---

## What happens per frame

nuScenes keyframes are 2 Hz, so one step = 0.5 s. A scene of 40 frames gives 20 planning
frames (10 steps of history + 10 steps of future are needed around each).

```
front camera, current frame only (*)  +  last 10 [speed, curvature] pairs as text
   │
   ├─ call 1  "describe the scene"                         ~ EMMA R1
   ├─ call 2  "which road users matter, and why"           ~ EMMA R2 + R3, in words, no coordinates
   ├─ call 3  "what is your intent" + last frame's intent  ~ EMMA R4, no route given
   └─ call 4  answers 1-3 + history -> "10 future [speed, curvature] pairs"
                 │  regex; up to 3 x 3 retries; frame skipped if nothing parses
                 ▼
        integrate speed/curvature -> 5 s path -> draw on image, ADE vs ground truth
```

(*) GPT-4o gets the last 10 frames; local models get one image, although every prompt says
"images taken over the past 5 seconds". Each call re-encodes the image; nothing is cached.

---

## Run it (F5 config or shell)

| F5 config | shell | what |
|---|---|---|
| 01a | `study/scripts/run.sh demo` | README command: Qwen2-VL-7B, scenes 0103 + 1077 |
| 01b | `study/scripts/run.sh demo-full` | README GIFs: 0061 + 0103 + 1077 with YOLO3D boxes |
| 02a-02d | `study/scripts/run.sh compare qwen\|qwen3.5\|llava\|gpt` | one VLM on all 10 mini scenes |
| - | `study/scripts/run.sh eval LABEL=DIR ...` | fair L2 + coverage vs a no-image baseline, any runs |
| 03a + 03b | `study/scripts/run.sh results` | both analyses on the 2026-12-06 comparison runs |
| - | `study/scripts/run.sh gif DIR` | `.mp4` -> README-style `.gif` |

Results go to `<model>_results/openemma/<timestamp>/`: annotated frames, per-frame reasoning
(`*_logs.txt`), `.npy` plans, `ade_results.jsonl`, one `.mp4` per scene.

Environment: one `uv` venv, `.venv` (Python 3.10, torch 2.6, transformers 5.20.2,
flash-linear-attention for Qwen3.5). nuScenes v1.0-mini is linked at `datasets/NuScenes`.

---

## Results from 2026-12-06

- **README demo, reproduced** (Qwen2-VL-7B instead of GPT-4o, YOLO3D boxes on):
  [scene-0061.gif](../qwen_results/openemma/20261206-212638/scene-0061.gif),
  [scene-0103.gif](../qwen_results/openemma/20261206-212638/scene-0103.gif),
  [scene-1077.gif](../qwen_results/openemma/20261206-212638/scene-1077.gif), and
  [README vs ours, side by side](../qwen_results/openemma/20261206-212638/readme_vs_ours.jpg).
  Same frames and boxes; the paths differ slightly because the VLM differs.
- **Which VLM is best:** Qwen3.5-4B (2.51 m avg L2), then LLaVA-1.6 (3.30 m) and Qwen2-VL
  (3.46 m). A camera-free "keep the last speed and curvature" baseline gets 1.22 m. Why:
  [01, Part B](01_HOW_IT_COMPARES.md).

---

## Seven things that will bite you

1. **The planner is beaten by "keep the last speed and curvature".** See
   [01](01_HOW_IT_COMPARES.md). Qwen2-VL and LLaVA start their plan with the *oldest* history
   pair in 65-70 % of frames, so they miss any recent braking or acceleration.
2. **The plan exists only if the VLM writes `[v, k]` pairs in the right format.** Unparseable
   frames are skipped silently, so the repo's ADE averages over different frames per model.
3. **main.py's ADE is mistimed.** `np.linspace(0, 10, 10)` puts predicted point k at 0.556·k s
   while ground-truth point k is at 0.5·(k+1) s. `study/scripts/eval_l2.py` re-integrates on
   the correct grid.
4. **"Speed" is metres per 0.5 s step** (4.3 = 8.6 m/s); curvature is sent ×100. No units
   are given to the model.
5. **YOLO3D is drawing only.** The boxed image is never sent to the VLM; on the `gpt` path
   the boxes are always drawn, elsewhere only with `--yolo3d`.
6. **Model selection is by substring.** `--model-path qwen` tries a hard-coded
   `/root/.../Qwen2.5-VL-3B` and falls back to Qwen2-VL-7B; `llama` is never loaded.
7. **`main.py` defines `vlm_inference` twice.** The second copy, at the bottom of the file,
   handles only Qwen (with thinking left on). `python main.py` never reaches it, but
   `import main` from another script does, and silently gets the wrong function.

## What was changed here (all opt-in, defaults unchanged)

- `--model-path qwen3.5 --model-dir DIR`: Qwen3.5-4B with thinking off. On call 4 only, the
  prompt gets "Reply with only the 10 pairs." and the answer is pre-filled with `[`; without
  them call 4 often ends in unparseable text (see [01](01_HOW_IT_COMPARES.md)).
- `--scenes` (comma-separated) and `--yolo3d` (boxes for local models too).
- `OPENAI_API_KEY` is read from the environment instead of a placeholder in the code.
- `llava/model/multimodal_encoder/clip_encoder.py`: builds the CLIP tower from its config so
  transformers 5 can load LLaVA-1.6; the checkpoint's own fine-tuned tower weights still load
  (checked tensor by tensor).
