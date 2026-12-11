# The OpenEMMA pipeline, and what it leaves out of EMMA

**In one paragraph.** OpenEMMA asks an off-the-shelf VLM four questions per frame about the
current front-camera image, then asks it to continue a list of past (speed, curvature) numbers.
The repo's own code parses those numbers, integrates them into a 5 s path, draws it and scores
it. Nothing is trained. Waymo's EMMA ([EMMA.pdf](../EMMA.pdf)) uses the same "everything is
text" idea but **fine-tunes** Gemini on real trajectories, with surround video and a route
command as inputs.

---

## 1. The pipeline, stage by stage

| # | stage | what happens | code |
|---|---|---|---|
| 1 | load the VLM | Qwen2-VL-7B (`qwen`), Qwen3.5-4B, LLaVA-1.6 or GPT-4o via API | [main.py:284](../main.py#L284) |
| 2 | load nuScenes | walk each scene's keyframes (2 Hz) along `next`; keep **only `CAM_FRONT`**: image path, ego pose, camera calibration | [main.py:338-379](../main.py#L338-L379) |
| 3 | motion history | speed = distance moved per 0.5 s step; curvature from 3 consecutive positions | [main.py:400-404](../main.py#L400-L404), [utils.py:246](../utils.py#L246) |
| 4 | sliding window | for frame `i`: 10 past keyframes (5 s) as input, 10 future keyframes as ground truth; 40 keyframes give 20 frames | [main.py:426-440](../main.py#L426-L440) |
| 5 | drawing canvas | load the current image; with `--yolo3d` (always on the `gpt` path) draw YOLO3D boxes on it | [main.py:449-452](../main.py#L449-L452) |
| 6 | calls 1-3 | scene description, critical objects, intent (fed the previous frame's intent) | [main.py:181-225](../main.py#L181-L225) |
| 7 | call 4 | answers 1-3 + 10 past `[speed, curvature]` pairs -> a text answer meant to contain 10 future pairs, e.g. `[4.5, -0.1], [4.4, 0.0], ...` | [main.py:230-262](../main.py#L230-L262) |
| 8 | parse | regex for `[number, number]`; keep the first 10; if none, rerun all four calls (up to 3 times), then skip the frame | [main.py:454-473](../main.py#L454-L473) |
| 9 | integrate | speed and curvature -> 10 (x, y) points in the global frame, starting at the current pose | [main.py:484](../main.py#L484), [utils.py:275](../utils.py#L275) |
| 10 | draw | offset ±0.865 m for the car's width, project into the image, blue dots + corridor | [main.py:491](../main.py#L491), [utils.py:211](../utils.py#L211) |
| 11 | score | ADE at 1/2/3 s against the logged future (mistimed, see section 3) | [main.py:496-540](../main.py#L496-L540) |
| 12 | save | per frame: image, plot, `.npy` plan, `_logs.txt`; per scene: `.mp4` at 2 fps | [main.py:513](../main.py#L513), [main.py:556](../main.py#L556) |

**Per frame, as a flow**

```
current front image + 10 past [speed, curvature] pairs
   │
   ├─ call 1  image + "describe the scene"                   -> scene text
   ├─ call 2  image + "which road users matter, and why"     -> objects text
   ├─ call 3  image + "your intent?" + last frame's intent   -> intent text
   └─ call 4  image + texts 1-3 + the 10 pairs               -> a text answer
                 │                                              "[4.5, -0.1], [4.5, -0.1], ..."
                 ▼
     regex -> integrate -> 5 s path -> draw, score, save
```

Call 4's answer is a **string**, generated token by token like any other text: ten bracketed
`[speed, curvature]` pairs, one per future 0.5 s step (speed in metres per step, curvature
×100). Nothing guarantees that format, so the code pulls the numbers out with a regex.

---

## 2. What the VLM actually receives

| call | image | text it gets | numbers it gets |
|---|---|---|---|
| 1-3 | current front frame (local models); last 10 frames (GPT-4o) | a fixed question; call 3 adds the previous intent | none |
| 4 | the same | answers 1-3 | 10 past `[speed, curvature]` pairs, no units |

Every call re-encodes the image; nothing is cached between calls. Local models' answers are
capped at 128 tokens, so descriptions stop mid-sentence.

**Computed but never used**

- **YOLO3D boxes**: drawn on the output only, never sent to the VLM.
- **Past (x, y) positions**: formatted into `obs_waypoints_str`, then dropped.
- **The system message** (curvature sign, lane keeping, following distance): sent only on the
  `gpt` path; local models never see it.
- **The other 11 sensors and all nuScenes annotations**, including the scene's human
  description.

---

## 3. Quirks that affect results

| quirk | effect |
|---|---|
| "speed" is metres per 0.5 s step, curvature ×100, no units given | the model must guess what the numbers mean |
| intent is fed back every frame | one wrong guess ("turn left") lasts the whole scene |
| leading intent question ("turn left, turn right, or go straight?") | invites the model to pick an offered option |
| plan exists only if the text parses | frames silently skipped; Qwen3.5 needs a `[` pre-fill |
| `np.linspace(0, 10, 10)` in the integrator | predicted point k sits at 0.556·k s, ground truth at 0.5·(k+1) s: ADE inflated |
| `range(scene_length - TTL_LEN)` | the last possible window of each scene is skipped |
| `vlm_inference` defined twice | `import main` from another script gets the wrong, Qwen-only copy |

---

## 4. EMMA, as the paper describes it

- **Model:** Gemini 1.0 Nano-1, **fine-tuned**. A random-init version scores worse (nuScenes
  average L2 0.37 vs 0.32 m); pre-training on Waymo's internal data helps more (EMMA+, 0.29 m).
- **Inputs:** surround-view camera **video**, a **router command** ("go straight", "turn
  left"), and past ego positions as (x, y) text in bird's-eye view.
- **Output:** future (x, y) waypoints as text. The only label is the car's own future
  (self-supervised).
- **Chain of thought:** R1 scene, R2 critical objects **with BEV coordinates**, R3 their
  behaviour, R4 one of 12 meta decisions, generated in **one output before the waypoints**,
  with automatically produced training labels. Worth +6.7 % on the internal set. Note: the
  nuScenes result (0.32 m) used **no** chain of thought.
- **Generalist:** 3D detection and road graph co-trained in the same model, as text.
- **Inference:** sampling several trajectories and taking the median helps on WOMD; on nuScenes
  it reports top-1.

---

## 5. What OpenEMMA is missing compared with EMMA

| aspect | EMMA | OpenEMMA | consequence |
|---|---|---|---|
| **training** | Gemini fine-tuned on real trajectories | none | the VLM treats call 4 as text continuation and copies the history list |
| **cameras** | surround-view video | one front image (local); 10 front frames (GPT-4o) | no rear or side view; local models see no motion |
| **route** | router command as input | none | the VLM invents the intent |
| **ego history** | past (x, y) waypoints, ego-centric | (speed, curvature) pairs; positions dropped | no position context; unit-less numbers |
| **output** | (x, y) waypoints | (speed, curvature), integrated by code | always smooth, but errors compound over 5 s |
| **reasoning** | R1-R4 in one trained output, objects with coordinates | 3 separate untrained prompts, words only, intent fed back | descriptions never constrained to the image |
| **perception** | detection and road graph co-trained | YOLO3D drawn, not used | no structured scene input |
| **decoding** | trained format; sampling + median on WOMD | one greedy answer, regex, retries | parse failures; no uncertainty |
| **evaluation** | nuScenes protocol (2 s history -> 3 s), full val | 10 mini scenes, 5 s history, mistimed ADE | numbers not comparable |

---

## 6. What the gap costs (measured)

On all 10 nuScenes-mini scenes, time-corrected L2 averaged over 1/2/3 s
([01_HOW_IT_COMPARES.md](01_HOW_IT_COMPARES.md)):

| | avg L2 |
|---|---|
| EMMA (paper, full val, its own protocol) | 0.32 m |
| keep the last speed and curvature (no camera) | 1.22 m |
| OpenEMMA + Qwen3.5-4B | 2.51 m |
| OpenEMMA + LLaVA-1.6-7B | 3.30 m |
| OpenEMMA + Qwen2-VL-7B | 3.46 m |

The EMMA row is not directly comparable (different split, horizon and protocol), but the order
of magnitude is the point: without training, the pipeline loses even to "keep going".

---

## 7. What it would take to move toward EMMA

1. **Fine-tune** the VLM on nuScenes train to output future (x, y) waypoints (EMMA's Equation 2).
2. Give it a **route command** and **ego-centric past waypoints** with units.
3. Feed **several frames** (or surround cameras), not one image.
4. Generate reasoning and plan in **one pass**, with structured critical objects (positions),
   or drop the reasoning: EMMA's nuScenes result did not use it.
5. Score with the standard protocol on the full val split.
