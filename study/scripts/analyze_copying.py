"""Why the VLMs score the way they do: per-scene errors and what the first predicted pair copies.

    .venv/bin/python study/scripts/analyze_copying.py LABEL=DIR[,DIR...] [LABEL=DIR[,DIR...] ...]

For each frame, the history pairs are rebuilt exactly as main.py prints them to the model
(speed = metres per 0.5 s step, curvature x 100, both rounded to 0.1). The first predicted pair is
then checked against the last and the first history pair.
"""
import os
import sys
import json
from math import atan2

import numpy as np
from nuscenes import NuScenes

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from eval_l2 import rollout, scene_poses, errors, HORIZONS, OBS_LEN, FUT_LEN
from utils import EstimateCurvatureFromTrajectory


def scene_dirs(rdirs):
    out = {}
    for rdir in rdirs.split(","):
        path = os.path.join(rdir, "ade_results.jsonl")
        for line in open(path) if os.path.exists(path) else []:
            out[json.loads(line)["name"]] = rdir
    return out


def main():
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    nusc = NuScenes("v1.0-mini", "datasets/NuScenes", verbose=False)
    scenes = {s["name"]: s for s in nusc.scene}
    per_scene = {}  # scene -> {label: avg L2}
    copy = {}
    for label, rdirs in runs:
        sd = scene_dirs(rdirs)
        n = same_last = same_first = 0
        for name, rdir in sorted(sd.items()):
            P = scene_poses(nusc, scenes[name])
            vel = np.zeros_like(P)
            vel[1:] = P[1:] - P[:-1]
            vel[0] = vel[1]
            curv = EstimateCurvatureFromTrajectory(np.c_[P, np.zeros(len(P))])
            m_err, b_err = [], []
            for i in range(len(P) - OBS_LEN - FUT_LEN):
                f = os.path.join(rdir, f"{name}_{i}_pred_speeds.npy")
                if not os.path.exists(f):
                    continue
                cur = i + OBS_LEN - 1
                heading = atan2(vel[cur][1], vel[cur][0])
                gt = P[cur + 1:cur + 1 + FUT_LEN]
                sp = np.load(f)
                cv = np.load(os.path.join(rdir, f"{name}_{i}_pred_curvatures.npy"))
                m_err.append(np.nanmean(list(errors(rollout(P[cur], heading, sp, cv), gt).values())))
                v_last = np.linalg.norm(vel[cur])
                b_err.append(np.nanmean(list(errors(rollout(P[cur], heading, [v_last] * FUT_LEN, [curv[cur]] * FUT_LEN), gt).values())))
                hist = [(round(float(np.linalg.norm(vel[t])), 1), round(float(curv[t] * 100), 1)) for t in range(i, i + OBS_LEN)]
                first_pred = (round(float(sp[0]), 1), round(float(cv[0] * 100), 1))
                n += 1
                same_last += first_pred == hist[-1]
                same_first += first_pred == hist[0]
            per_scene.setdefault(name, {})[label] = float(np.mean(m_err))
            per_scene[name]["keep-last baseline"] = float(np.mean(b_err))
        copy[label] = (n, same_last / n, same_first / n)

    labels = ["keep-last baseline"] + [l for l, _ in runs]
    print("avg L2 (m) per scene")
    print(f"{'scene':<12}" + "".join(f"{l:>20}" for l in labels))
    for name in sorted(per_scene):
        print(f"{name:<12}" + "".join(f"{per_scene[name].get(l, np.nan):>20.2f}" for l in labels))
    print("\nscenes won (lowest avg L2 among the VLMs):")
    for l, _ in runs:
        won = sum(min(((per_scene[s][k], k) for k, _ in runs))[1] == l for s in per_scene)
        beat_base = sum(per_scene[s][l] < per_scene[s]["keep-last baseline"] for s in per_scene)
        print(f"  {l:<16} best VLM on {won}/{len(per_scene)} scenes, beats the baseline on {beat_base}/{len(per_scene)}")
    print("\nfirst predicted pair == a history pair, exactly as printed to the model:")
    for l, (n, a, b) in copy.items():
        print(f"  {l:<16} == last history pair {a:>5.0%}   == first history pair {b:>5.0%}   ({n} frames)")


if __name__ == "__main__":
    main()
