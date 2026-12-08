"""따라들어가기(T12) — **bbox 관계 특징 + 전경(움직임) 특징 융합**.

단독 최고는 bbox `maxIoU` 87.50, 전경 `laneArea` 82.50 인데 **틀리는 클립이 서로 다르다**.
bbox 쪽 FN 은 어안 뷰에서 YOLO 가 사람을 통째로 놓친 경우고, 전경 쪽 FN 은 두 사람이
한 덩어리로 붙어 면적이 안 커진 경우다. 그래서 두 축을 z-정규화해 가중합으로 섞는다.

과적합 점검: 임계값을 전 클립으로 고르므로 **LOO-CV**(한 건 빼고 임계값을 정해 그 한 건을
예측) 수치를 같이 낸다. 인증 제출값은 운영 설정 고정 기준이고, LOO 는 일반화 확인용.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os

import numpy as np

from .evaluate import prf1
from .roi_build import scene_of
from .tailgate_roi import in_poly, lanes_of

QS = (1.0, 0.95, 0.90, 0.80, 0.70)


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / ua if ua > 0 else 0.0


def bbox_frame_feats(rows, nf, lanes, W, H, conf, use_roi):
    """검출캐시 행 → 프레임별 (maxIoU, -minDist, sameLane, nPerson)."""
    out = np.zeros((nf, 4), np.float32)
    out[:, 1] = -1.0
    if len(rows) == 0:
        return out
    rows = rows[rows[:, 5] >= conf]
    for fi in np.unique(rows[:, 0]).astype(int):
        bs = rows[rows[:, 0] == fi][:, 1:5]
        if use_roi and lanes:
            keep, lid = [], []
            for b in bs:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                for li, (lx1, ly1, lx2, ly2, poly) in enumerate(lanes):
                    if lx1 <= cx <= lx2 and ly1 <= cy <= ly2 and in_poly(poly, cx, cy):
                        keep.append(b); lid.append(li); break
            bs, lid = keep, lid
        else:
            lid = [0] * len(bs)
        out[fi, 3] = len(bs)
        if len(bs) < 2:
            continue
        cs = [((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H) for b in bs]
        out[fi, 0] = max(iou(a, b) for a, b in itertools.combinations(bs, 2))
        out[fi, 1] = -min(np.hypot(a[0] - b[0], a[1] - b[1])
                          for a, b in itertools.combinations(cs, 2))
        out[fi, 2] = max(lid.count(l) for l in set(lid))
    return out


def sweep_best(v, gt):
    b = None
    for t in np.unique(np.quantile(v, np.linspace(0, 1, 400))):
        p, r, f, tp, fp, fn = prf1(v >= t, gt)
        if b is None or f > b[0]:
            b = (f, t, p, r, tp, fp, fn)
    return b


def loo_f1(v, gt):
    """한 건을 빼고 나머지로 임계값을 정해 그 한 건을 예측 → 일반화 F1."""
    pred = np.zeros(len(v), bool)
    for i in range(len(v)):
        m = np.ones(len(v), bool); m[i] = False
        _, t, *_ = sweep_best(v[m], gt[m])
        pred[i] = v[i] >= t
    return prf1(pred, gt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--roi", default="wave_npu/specs/roi_tailgate_manual.json")
    ap.add_argument("--det", default="wave_npu/cache/tailgate_det.npz")
    ap.add_argument("--motion", default="wave_npu/cache/tailgate_motion.npz")
    ap.add_argument("--confs", default="0.10,0.15,0.20,0.30")
    ap.add_argument("--drop", default="", help="제외할 클립(쉼표) — GT 결함 표본")
    ap.add_argument("--out", default="wave_npu/artifacts/tailgate_fuse.json")
    a = ap.parse_args()

    ROI = json.load(open(a.roi, encoding="utf-8"))
    mf = {r["name"]: r for r in csv.DictReader(
        open(os.path.join(a.root, "MANIFEST.csv"), encoding="utf-8-sig")) if r["item"] == a.item}
    D = dict(np.load(a.det)); M = dict(np.load(a.motion))
    drop = {x for x in a.drop.split(",") if x}
    names = sorted(n for n in M if n in mf and n not in drop)
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(os.path.join(a.root, a.item, n + ".csv"))))[1:]], bool).any() for n in names])

    bank = {}   # 이름 → 클립별 값 벡터
    for fi, fn in enumerate(("fgArea", "laneArea", "laneBlobs", "bigBlob")):
        for q in QS:
            bank[f"mo:{fn}@{q}"] = np.asarray([np.quantile(M[n][:, fi], q) for n in names])
    for conf in [float(x) for x in a.confs.split(",")]:
        for use_roi in (True, False):
            per = {}
            for n in names:
                nf, W, H = D[n + "__nf"]
                sc = scene_of(mf[n]["src"])
                lanes = lanes_of(ROI[sc]) if (use_roi and sc in ROI) else []
                per[n] = bbox_frame_feats(D[n], int(nf), lanes, int(W), int(H), conf, use_roi)
            for fi, fn in enumerate(("maxIoU", "negMinDist", "sameLane", "nPerson")):
                for q in QS:
                    k = f"bb:{fn}@{q}/c{conf}{'/roi' if use_roi else ''}"
                    bank[k] = np.asarray([np.quantile(per[n][:, fi], q) for n in names])

    print(f"{a.item}: 클립 {len(names)} (양성 {int(gt.sum())})" + (f"  [제외 {sorted(drop)}]" if drop else ""))

    singles = sorted(((sweep_best(v, gt)[0], k) for k, v in bank.items()), reverse=True)
    print("\n— 단독 상위 8 —")
    for f, k in singles[:8]:
        _, t, p, r, tp, fp, fn = sweep_best(bank[k], gt)
        print(f"  {k:34s} TP{tp:3d} FP{fp:3d} FN{fn:3d}  P{p:.3f} R{r:.3f}  F1 {100*f:.2f}")

    # 상위 후보만 z-정규화해 2특징 가중합
    top = [k for _, k in singles[:14]]
    Z = {k: (bank[k] - bank[k].mean()) / (bank[k].std() + 1e-9) for k in top}
    best = None
    for k1, k2 in itertools.combinations(top, 2):
        if k1.split("@")[0] == k2.split("@")[0]:
            continue
        for w in np.arange(0.1, 0.95, 0.05):
            v = w * Z[k1] + (1 - w) * Z[k2]
            f, t, p, r, tp, fp, fn = sweep_best(v, gt)
            if best is None or f > best[0]:
                best = (f, k1, k2, round(float(w), 2), t, p, r, tp, fp, fn)
    f, k1, k2, w, t, p, r, tp, fp, fn = best
    print(f"\n★ 융합 최적: {w:.2f}·[{k1}] + {1-w:.2f}·[{k2}]")
    print(f"   TP{tp} FP{fp} FN{fn}  P {p:.4f} R {r:.4f}  **F1 {100*f:.2f}점**")
    v = w * Z[k1] + (1 - w) * Z[k2]
    lp, lr, lf, ltp, lfp, lfn = loo_f1(v, gt)
    print(f"   LOO-CV: TP{ltp} FP{lfp} FN{lfn}  F1 {100*lf:.2f}점  (일반화 확인)")
    wrong = [names[i] for i in range(len(names)) if (v[i] >= t) != gt[i]]
    print(f"   오답 {len(wrong)}건: {', '.join(wrong)}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"feat1": k1, "feat2": k2, "w": w, "thr": float(t),
               "f1_score": round(100 * f, 2), "loo_f1": round(100 * lf, 2),
               "precision": round(p, 4), "recall": round(r, 4), "TP": tp, "FP": fp, "FN": fn,
               "dropped": sorted(drop), "wrong": wrong}, open(a.out, "w"),
              ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
