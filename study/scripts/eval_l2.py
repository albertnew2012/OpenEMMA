"""Fair, time-aligned evaluation of OpenEMMA result folders.

main.py's own ADE has a timing bug (np.linspace(0, 10, 10) stretches the predicted
time grid by 10/9) and silently drops frames whose answer could not be parsed. This
script re-integrates the saved speeds/curvatures on the correct 0.5 s grid, scores
every frame main.py would have attempted, and adds a "keep last speed and curvature"
baseline that uses no images at all.

    .venv/bin/python study/scripts/eval_l2.py LABEL=DIR[,DIR...] [LABEL=DIR[,DIR...] ...]
"""
import os
import sys
import json
from math import atan2

import numpy as np
from nuscenes import NuScenes

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from utils import EstimateCurvatureFromTrajectory  # same curvature estimate main.py feeds the VLM

OBS_LEN, FUT_LEN = 10, 10
HORIZONS = {"1s": 2, "2s": 4, "3s": 6}  # 2 Hz keyframes: point index (1-based) of each horizon


def rollout(p0, heading0, speeds, curvatures):
    """Unicycle rollout, one step = 0.5 s; speed is metres per step, curvature 1/m."""
    pts, p, th = [], np.array(p0[:2], float), heading0
    for v, k in zip(speeds, curvatures):
        th_mid = th + 0.5 * v * k
        p = p + v * np.array([np.cos(th_mid), np.sin(th_mid)])
        th = th + v * k
        pts.append(p.copy())
    return np.array(pts)


def scene_poses(nusc, scene):
    poses, tok = [], scene["first_sample_token"]
    while tok:
        s = nusc.get("sample", tok)
        sd = nusc.get("sample_data", s["data"]["CAM_FRONT"])
        poses.append(nusc.get("ego_pose", sd["ego_pose_token"])["translation"][:2])
        tok = s["next"]
    return np.array(poses)


def errors(pred, gt):
    n = min(len(pred), len(gt))
    d = np.linalg.norm(pred[:n] - gt[:n], axis=1)
    return {h: (d[i - 1] if n >= i else np.nan) for h, i in HORIZONS.items()}


def main():
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    nusc = NuScenes("v1.0-mini", "datasets/NuScenes", verbose=False)
    scenes = {s["name"]: s for s in nusc.scene}
    per_model = {}
    baseline = {h: [] for h in HORIZONS}
    baseline_keys = set()
    for label, rdirs in runs:
        # LABEL=DIR1,DIR2,...: each scene is taken from a folder where it completed (listed in ade_results.jsonl),
        # so runs that were stopped and resumed can be merged; scenes that never completed are left out.
        scene_dir = {}
        for rdir in rdirs.split(","):
            path = os.path.join(rdir, "ade_results.jsonl")
            for line in open(path) if os.path.exists(path) else []:
                scene_dir[json.loads(line)["name"]] = rdir
        names = sorted(scene_dir)
        err = {h: [] for h in HORIZONS}
        paired_base, wins, d_last, d_first = [], [], [], []
        attempted = covered = flat = 0
        for name in names:
            P = scene_poses(nusc, scenes[name])
            vel = np.zeros_like(P)
            vel[1:] = P[1:] - P[:-1]
            vel[0] = vel[1]
            curv = EstimateCurvatureFromTrajectory(np.c_[P, np.zeros(len(P))])
            for i in range(len(P) - OBS_LEN - FUT_LEN):
                attempted += 1
                cur = i + OBS_LEN - 1
                heading = atan2(vel[cur][1], vel[cur][0])
                gt = P[cur + 1:cur + 1 + FUT_LEN]
                v_last = np.linalg.norm(vel[cur])
                e_base = errors(rollout(P[cur], heading, [v_last] * FUT_LEN, [curv[cur]] * FUT_LEN), gt)
                if (name, i) not in baseline_keys:
                    baseline_keys.add((name, i))
                    for h in HORIZONS:
                        baseline[h].append(e_base[h])
                rdir = scene_dir[name]
                f = os.path.join(rdir, f"{name}_{i}_pred_speeds.npy")
                if not os.path.exists(f):
                    continue
                covered += 1
                sp = np.load(f)
                cv = np.load(os.path.join(rdir, f"{name}_{i}_pred_curvatures.npy"))
                flat += int(np.ptp(sp) == 0 and np.ptp(cv) == 0)
                e = errors(rollout(P[cur], heading, sp, cv), gt)
                for h in HORIZONS:
                    err[h].append(e[h])
                m_avg, b_avg = np.nanmean(list(e.values())), np.nanmean(list(e_base.values()))
                paired_base.append(b_avg)
                wins.append(m_avg < b_avg)
                # Is the first predicted speed closer to the last observed speed (trend) or the first (copying)?
                d_last.append(abs(sp[0] - v_last))
                d_first.append(abs(sp[0] - np.linalg.norm(vel[i])))
        per_model[label] = dict(scenes=len(names), attempted=attempted, covered=covered, flat=flat,
                                base_same=float(np.mean(paired_base)), win=float(np.mean(wins)),
                                d_last=float(np.median(d_last)), d_first=float(np.median(d_first)),
                                **{h: float(np.nanmean(v)) for h, v in err.items()})
    print(f"{'model':<22}{'coverage':>12}{'flat':>6}{'L2@1s':>8}{'L2@2s':>8}{'L2@3s':>8}{'avg':>8}"
          f"{'base, same frames':>19}{'beats base':>12}{'|v1-v_last|':>13}{'|v1-v_first|':>14}")
    b = {h: float(np.nanmean(v)) for h, v in baseline.items()}
    for label, m in [("keep-last baseline", dict(attempted=len(baseline_keys), covered=len(baseline_keys), flat=len(baseline_keys), **b))] + list(per_model.items()):
        avg = np.mean([m[h] for h in HORIZONS])
        extra = (f"{m['base_same']:>19.2f}{m['win']:>11.0%} {m['d_last']:>13.2f}{m['d_first']:>14.2f}" if "win" in m else "")
        print(f"{label:<22}{m['covered']:>6}/{m['attempted']:<5}{m['flat']:>6}"
              + "".join(f"{m[h]:>8.2f}" for h in HORIZONS) + f"{avg:>8.2f}" + extra)
    print("\nL2 = point error in metres at each horizon (mean over the frames a model produced a plan for)."
          "\nbase, same frames = the baseline's avg L2 on exactly those frames; beats base = share of frames"
          "\nwhere the model's avg L2 is lower. |v1-v_last|, |v1-v_first| = median gap between the first"
          "\npredicted speed and the last / first observed speed (m per 0.5 s step). Flat = all 10 pairs identical.")
    json.dump({"baseline": b, **per_model}, open(os.path.join("tmp", "eval_l2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
