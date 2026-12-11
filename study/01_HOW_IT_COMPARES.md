# How OpenEMMA compares

Part A places OpenEMMA next to the paper it imitates and the two VLAs you know. Part B is the
measured bake-off between the VLMs OpenEMMA can drive with.

---

## A. OpenEMMA vs EMMA vs Alpamayo 2 Edge vs Qwen-Drive 1.0

| | **OpenEMMA** | **EMMA** ([PDF](../EMMA.pdf)) | **Alpamayo 2 Edge** | **Qwen-Drive 1.0** |
|---|---|---|---|---|
| what it is | zero-shot prompt pipeline | fine-tuned MLLM | trained VLA | expert + heads on a frozen VLM |
| backbone | any VLM (Part B) | Gemini 1.0 Nano-1 | Cosmos3-Edge 2.45 B | Qwen3.5-4B |
| training | **none** | SFT on logs, + CoT, + generalist tasks | by NVIDIA | expert + heads |
| cameras | front; local VLMs see **1 image** | surround video | 6 incl. rear, 22 frames | 3 front × 4 timesteps |
| ego state | 10 × (speed, κ) as text | (x, y) history as text | 57 delta tokens | ego vector -> adaLN |
| route | **none**, the VLM guesses | router command as text | prompt text | nav one-hot -> adaLN |
| reasoning -> plan | 3 calls, passed on as text | CoT in the same output | expert reads the CoT's KV | optional mode |
| plan made by | LLM writes numbers, regex | LLM writes waypoints | flow-matching expert | flow-matching expert |
| action space | (speed, κ) × 10, integrated | (x, y) waypoints | (accel, κ) × 64, unicycle | (x, y, heading) × 50 |
| horizon | 5 s @ 2 Hz | 3 s (nuScenes), 5 s (internal) | 6.4 s @ 10 Hz | 5 s @ 10 Hz |
| per frame, 3090 | ~15 s (4 calls, 7 B) | - | 0.93 s eager | ~2 s |

**EMMA in five lines.** Gemini Nano-1 fine-tuned so that camera video + router command + past
(x, y) in, future (x, y) out, all as plain text. The only label is the car's own future
(self-supervised). Chain-of-thought R1-R4 (scene, critical objects with BEV coordinates, their
behaviour, one of 12 meta decisions) is auto-labelled and adds 6.7 % on Waymo's 24 M-scenario
set; the scene description alone adds 0 %. nuScenes average L2 0.32 m (0.29 m with internal
pre-training) vs 0.35 m for ego-status-only BEV-Planner.

**What to take away**

1. **OpenEMMA tests a weaker claim than EMMA.** EMMA: text is enough as an action space *if you
   fine-tune*. OpenEMMA: a general VLM can already do it. Part B: the best VLM averages
   2.51 m L2 on nuScenes-mini, a camera-free "keep going" baseline 1.22 m (EMMA reports
   0.32 m on the full val set under its own protocol, so only the order of magnitude compares).
2. **Why Edge and Qwen-Drive moved the plan out of the vocabulary.** OpenEMMA's plan exists only
   if the LLM writes `[v, k]` pairs in the right format. Qwen3.5-4B, Qwen-Drive's own backbone,
   cannot do this step at all until its answer is pre-filled with `[` (Part B). Qwen-Drive
   never asks it for numbers; its expert reads the KV caches.
3. **The action space is a text cousin of Edge's.** (speed, κ) integrated with a heading is
   always smooth, like Edge's (accel, κ) unicycle and unlike Qwen-Drive's free waypoints.
4. **No route, and reasoning reaches the plan only as text.** Your Edge study found the route
   moves plans by metres; here the VLM invents the intent and carries it frame to frame.

---

## B. Which VLM drives OpenEMMA best

All 10 nuScenes-mini scenes, 204 planning frames per model, the same prompts, scored with
[eval_l2.py](scripts/eval_l2.py) (time-corrected L2) and
[analyze_copying.py](scripts/analyze_copying.py). GPT-4o was not run: it needs your
`OPENAI_API_KEY` (F5 config 02d).

| | keep-last baseline (no camera) | **Qwen3.5-4B** | LLaVA-1.6-7B | Qwen2-VL-7B |
|---|---|---|---|---|
| L2 @ 1 s (m) | **0.40** | 1.22 | 1.56 | 1.54 |
| L2 @ 2 s (m) | **1.11** | 2.46 | 3.25 | 3.24 |
| L2 @ 3 s (m) | **2.15** | 3.86 | 5.10 | 5.60 |
| average (m) | **1.22** | **2.51** | 3.30 | 3.46 |
| frames where it beats the baseline | - | 39 % | 29 % | 30 % |
| best of the three VLMs on | - | 5/10 scenes | 2/10 | 3/10 |
| 1st predicted pair = **1st** history pair (5 s old) | - | 23 % | 70 % | 65 % |
| 1st predicted pair = **last** history pair | - | 11 % | 3 % | 4 % |
| call-4 retries | - | 0 % (with `[` pre-fill) | 13 % | 0 % |
| seconds per frame, 3090 | - | 18 | 28 | 13 |

**Verdict.** Qwen3.5-4B is the best of the three, and none of them is good: all are 2-3×
worse than "keep the last speed and curvature", which never looks at the camera. Each VLM
beats that baseline on only 2 of 10 scenes.

**Why**

1. **Call 4 is a text-continuation task, and the models treat it as one.** Qwen2-VL and LLaVA
   restart the history list: their first predicted pair *is* the first history pair, from 5 s
   ago, in 65-70 % of frames. Whenever the car sped up or slowed down in those 5 s, they plan
   with the old speed. In scene-0103 the car brakes from 4.5 to 0.75 m per step and both keep
   predicting 4.5.
2. **Qwen3.5 copies the stale start far less (23 %),** so its plans stay closer to the current
   motion. That is where its lead comes from (scene-0061: 1.47 m vs 4.48 m for Qwen2-VL;
   scene-0757: 1.14 vs 3.54). Its plans are simple: 35 % repeat one pair ten times, the rest
   are mostly steady ramps.
3. **Format is fragile.** Qwen3.5 cannot do call 4 without help: on the real code path, 0 of
   3 probe frames parse, because it opens with a markdown "**Analysis:**" (despite "Write the
   raw text not markdown") and the 128-token cap ends it before any numbers. "Reply with only
   the 10 pairs." alone does not fix it; pre-filling the answer with `[` does (3/3). LLaVA
   needs a retry on 13 % of frames; Qwen2-VL never.
4. **Nothing here shows the camera helping the plan.** The descriptions I sampled read
   plausibly (see any `*_logs.txt`), but they reach call 4 only as text, and a camera-free
   baseline wins.

**How far to trust this.** 10 scenes. Qwen3.5 beats Qwen2-VL on 6 of the 8 non-tied scenes
and LLaVA on 7 of 9: consistent, but not decisive (sign test p ≈ 0.29 and 0.18). LLaVA
samples at temperature 0.2, the Qwen models decode greedily. Qwen3.5 alone got the format
sentence and the `[` pre-fill. GPT-4o, the model behind the README GIFs, is the only one that
would see 10 frames instead of 1.
