"""사전 계산된 프레임 점수(npz) → 프레임/클립 F1. 2-stage 결과 평가용.

npz: {클립이름: (T,) float32 점수}. 라벨은 데이터셋의 프레임 CSV 에서 읽는다.
클립 판정은 임계값 × 연속프레임 K 를 함께 스윕한다(프레임 최적이 클립 최적이 아니다).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import numpy as np

from .evaluate import best_threshold, prf1


def load_labels(root, item):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, item, "*.csv"))):
        rows = list(csv.reader(open(p)))[1:]
        out[os.path.splitext(os.path.basename(p))[0]] = np.asarray(
            [int(r[1]) for r in rows], bool)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--ks", default="1,3,5,9,15,25,41,61")
    ap.add_argument("--thr-steps", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    z = np.load(a.scores)
    lab = load_labels(a.root, a.item)
    names = [n for n in z.files if n in lab]
    print(f"[{a.item}] 클립 {len(names)}개")

    fs, fl, vid = [], [], []
    for i, n in enumerate(names):
        s, l = z[n], lab[n]
        m = min(len(s), len(l))
        fs.append(s[:m]); fl.append(l[:m]); vid.append(np.full(m, i))
    fs, fl, vid = np.concatenate(fs), np.concatenate(fl), np.concatenate(vid)

    fr = best_threshold(fs, fl)
    print(f"  프레임 F1 = {fr['f1']:.4f}  (P {fr['precision']:.4f} / R {fr['recall']:.4f}, "
          f"thr {fr['thr']:.4f}, 양성비율 {fl.mean():.3f})")

    gt = np.asarray([lab[n].any() for n in names])
    grid = np.unique(np.quantile(fs, np.linspace(0.02, 0.995, a.thr_steps)))
    best = None
    for thr in grid:
        for k in [int(x) for x in a.ks.split(",")]:
            pred = []
            for i in range(len(names)):
                run = mx = 0
                for x in (fs[vid == i] >= thr):
                    run = run + 1 if x else 0
                    mx = max(mx, run)
                pred.append(mx >= k)
            p, r, f, tp, fp, fn = prf1(np.asarray(pred), gt)
            if best is None or f > best[0]:
                best = (f, float(thr), k, p, r, tp, fp, fn)
    f, thr, k, p, r, tp, fp, fn = best
    print(f"  클립  F1 = {100*f:.2f}점  (P {p:.4f} / R {r:.4f}, thr {thr:.4f}, K {k}, "
          f"TP {tp} FP {fp} FN {fn})")
    if a.out:
        import json
        json.dump({"frame": fr, "clip": {"f1_score": round(100*f, 2), "thr": thr, "k": k,
                                         "precision": round(p, 4), "recall": round(r, 4),
                                         "TP": tp, "FP": fp, "FN": fn}},
                  open(a.out, "w"), ensure_ascii=False, indent=1)
        print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
