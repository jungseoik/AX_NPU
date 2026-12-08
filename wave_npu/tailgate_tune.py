"""따라들어가기(T12) 파라미터 스윕 — bbox 관계 특징 기반.

운영 분류기(사람 자세)나 분산 로직(ROI 사이클 전제)이 이 데이터에 맞지 않아,
**사람 bbox 사이의 관계**를 직접 특징으로 쓴다. 실측 분리도:

  최대 bbox IoU      양성 0.170 / 음성 0.000   ← 가장 강함
  최소 사람간 거리    양성 0.145 / 음성 1.000
  2명이상 프레임 비율 양성 0.493 / 음성 0.000

여기서는 **검출 conf** 와 집계 방식(프레임 상위 분위수 / 연속 K)을 함께 스윕한다.
conf 가 낮으면 사람을 더 잡아 재현율↑·오탐↑, 높으면 반대 — 이 균형이 성능을 좌우한다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import os

import cv2
import numpy as np
from tqdm import tqdm

from .evaluate import prf1


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / ua if ua > 0 else 0.0


def frame_features(dets, W, H):
    """프레임 → (최대IoU, 최소거리, 사람수). 사람 2명 미만이면 이벤트 불가."""
    ppl = [x for x in dets if int(x[5]) == 0]
    if len(ppl) < 2:
        return 0.0, 1.0, len(ppl)
    cs = [((x[0] + x[2]) / 2 / W, (x[1] + x[3]) / 2 / H) for x in ppl]
    mind = min(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in itertools.combinations(cs, 2))
    mx = max(iou(a, b) for a, b in itertools.combinations(ppl, 2))
    return float(mx), float(mind), len(ppl)


def extract(root, item, model, confs, device_ids, batch=32):
    """conf 별로 프레임 특징을 한 번에 뽑는다(영상 디코딩은 1회)."""
    from yolo_npu.detect import YOLONPU
    devs = [int(x) for x in device_ids.split(",")]
    clips = sorted(glob.glob(os.path.join(root, item, "*.mp4")))
    out = {c: {} for c in confs}
    # 가장 낮은 conf 로 한 번 검출하고, 높은 conf 는 점수 필터로 재현한다
    det = YOLONPU.load(model, "single", device_ids=devs, conf_thres=min(confs))
    for p in tqdm(clips, desc="  특징 추출", unit="건", ncols=78):
        cap = cv2.VideoCapture(p)
        fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f)
        cap.release()
        if not fr:
            continue
        H, W = fr[0].shape[:2]
        allde = []
        for s in range(0, len(fr), batch):
            allde += det.detect_batch(fr[s:s + batch])
        name = os.path.splitext(os.path.basename(p))[0]
        for c in confs:
            feats = [frame_features([x for x in d if x[4] >= c], W, H) for d in allde]
            out[c][name] = np.asarray(feats, np.float32)          # (T,3)
    del det
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--confs", default="0.20,0.30,0.40,0.50,0.60")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/artifacts/tailgate_tune.json")
    a = ap.parse_args()

    confs = [float(x) for x in a.confs.split(",")]
    feats = extract(a.root, a.item, a.model, confs, a.device_ids)

    names = sorted(next(iter(feats.values())).keys())
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(os.path.join(a.root, a.item, n + ".csv"))))[1:]], bool).any() for n in names])
    print(f"\n{a.item}: 클립 {len(names)} (양성 {int(gt.sum())})")

    print(f"{'conf':>5s} {'특징':10s} {'집계':>8s} {'TP':>4s} {'FP':>4s} {'FN':>4s} "
          f"{'P':>7s} {'R':>7s} {'F1(점)':>8s}")
    best = None
    for c in confs:
        F = feats[c]
        for fi, fname, flip in ((0, "maxIoU", False), (1, "minDist", True)):
            # 집계: 프레임 상위 q 분위수 / 연속 K 프레임
            for agg in ("max", "q90", "q75", "k3", "k5", "k9"):
                v = []
                for n in names:
                    x = F[n][:, fi]
                    x = -x if flip else x
                    if agg == "max":
                        v.append(x.max() if len(x) else 0)
                    elif agg.startswith("q"):
                        v.append(np.quantile(x, int(agg[1:]) / 100) if len(x) else 0)
                    else:                                       # 연속 K 프레임 중 최소값의 최대
                        k = int(agg[1:])
                        v.append(max((x[i:i + k].min() for i in range(max(len(x) - k + 1, 1))),
                                     default=0))
                v = np.asarray(v)
                b = None
                for t in np.unique(np.quantile(v, np.linspace(0, 1, 150))):
                    p, r, f, tp, fp, fn = prf1(v >= t, gt)
                    if b is None or f > b[0]:
                        b = (f, t, p, r, tp, fp, fn)
                f, t, p, r, tp, fp, fn = b
                if best is None or f > best[0]:
                    best = (f, c, fname, agg, t, p, r, tp, fp, fn)
                if agg in ("max", "k3"):
                    print(f"{c:5.2f} {fname:10s} {agg:>8s} {tp:4d} {fp:4d} {fn:4d} "
                          f"{p:7.4f} {r:7.4f} {100 * f:8.2f}")
    f, c, fname, agg, t, p, r, tp, fp, fn = best
    print(f"\n★ 최적: conf {c} · {fname} · {agg} · thr {t:.4f} "
          f"→ TP{tp} FP{fp} FN{fn}  P {p:.4f} R {r:.4f}  **F1 {100 * f:.2f}점**")
    import json
    json.dump({"conf": c, "feature": fname, "agg": agg, "thr": float(t),
               "precision": round(p, 4), "recall": round(r, 4),
               "f1_score": round(100 * f, 2), "TP": tp, "FP": fp, "FN": fn},
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
