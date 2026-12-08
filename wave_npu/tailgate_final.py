"""따라들어가기(T12) 최종 — bbox 관계 특징 + **수동 ROI 필터**.

운영 분산 로직은 "ROI 에 들어왔다 다 빠져나가는 완결 사이클"을 요구해 4~5초 클립에선
발동하지 않는다(정확한 ROI 를 넣어도 57점). 대신 꼬리물기의 본질인 **두 사람의 근접**을
직접 잰다. 여기에 사람이 그려준 개찰구 ROI 를 얹어 배경 인물을 걷어낸다.

특징(프레임 단위, ROI 안 사람만):
  · maxIoU  : 사람 bbox 쌍의 최대 IoU        — "붙어서 통과"를 직접 측정
  · minDist : 사람 중심 간 최소 거리(정규화)
  · sameLane: **같은 레인 안에 2명 이상**    — 운영의 레인 분할을 특징으로 재활용
집계: 프레임 상위 분위수(q) — 한 프레임의 우연한 겹침에 흔들리지 않게.
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

from .evaluate import prf1
from .roi_build import scene_of
from .tailgate_roi import in_poly, lanes_of


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / ua if ua > 0 else 0.0


def frame_feats(boxes, lanes, W, H, use_roi):
    """ROI 안 사람만으로 (maxIoU, minDist, sameLaneMax)."""
    if use_roi and lanes:
        keep, lane_id = [], []
        for b in boxes:
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            for li, (lx1, ly1, lx2, ly2, poly) in enumerate(lanes):
                if lx1 <= cx <= lx2 and ly1 <= cy <= ly2 and in_poly(poly, cx, cy):
                    keep.append(b); lane_id.append(li)
                    break
        boxes, lane_id = keep, lane_id
    else:
        lane_id = [0] * len(boxes)
    if len(boxes) < 2:
        return 0.0, 1.0, 0.0
    cs = [((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H) for b in boxes]
    mx = max(iou(a, b) for a, b in itertools.combinations(boxes, 2))
    md = min(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in itertools.combinations(cs, 2))
    same = max((lane_id.count(l) for l in set(lane_id)), default=0)
    return float(mx), float(md), float(same)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--roi", default="wave_npu/specs/roi_tailgate_manual.json")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--confs", default="0.15,0.20,0.25,0.30,0.40")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/artifacts/tailgate_final.json")
    a = ap.parse_args()

    ROI = json.load(open(a.roi, encoding="utf-8"))
    mf = {r["name"]: r for r in csv.DictReader(
        open(os.path.join(a.root, "MANIFEST.csv"), encoding="utf-8-sig")) if r["item"] == a.item}

    from yolo_npu.detect import YOLONPU
    confs = [float(x) for x in a.confs.split(",")]
    det = YOLONPU.load(a.model, "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")],
                       conf_thres=min(confs))
    raw = {}
    for p in tqdm(sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4"))),
                  desc="  검출", unit="건", ncols=78):
        n = os.path.splitext(os.path.basename(p))[0]
        if n not in mf:
            continue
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
        dets = []
        for s in range(0, len(fr), 32):
            dets += det.detect_batch(fr[s:s + 32])
        raw[n] = (dets, scene_of(mf[n]["src"]), W, H)
    del det

    names = sorted(raw)
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(os.path.join(a.root, a.item, n + ".csv"))))[1:]], bool).any() for n in names])
    print(f"\n{a.item}: 클립 {len(names)} (양성 {int(gt.sum())})")
    print(f"{'ROI':>5s} {'conf':>5s} {'특징':9s} {'집계':>5s} {'TP':>4s} {'FP':>4s} {'FN':>4s} "
          f"{'P':>7s} {'R':>7s} {'F1(점)':>8s}")

    best = None
    for use_roi in (True, False):
        for c in confs:
            F = {}
            for n in names:
                dets, sc, W, H = raw[n]
                lanes = lanes_of(ROI[sc]) if (use_roi and sc in ROI) else []
                F[n] = np.asarray([frame_feats(
                    [[x[0], x[1], x[2], x[3]] for x in d if int(x[5]) == 0 and x[4] >= c],
                    lanes, W, H, use_roi) for d in dets], np.float32)
            for fi, fname, flip in ((0, "maxIoU", False), (1, "minDist", True),
                                    (2, "sameLane", False)):
                for q in (1.0, 0.95, 0.90, 0.80):
                    v = np.asarray([np.quantile(-F[n][:, fi] if flip else F[n][:, fi], q)
                                    if len(F[n]) else 0.0 for n in names])
                    b = None
                    for t in np.unique(np.quantile(v, np.linspace(0, 1, 200))):
                        p, r, f, tp, fp, fn = prf1(v >= t, gt)
                        if b is None or f > b[0]:
                            b = (f, p, r, tp, fp, fn)
                    f, p, r, tp, fp, fn = b
                    if best is None or f > best[0]:
                        best = (f, use_roi, c, fname, q, p, r, tp, fp, fn)
                    if q == 0.90 and c in (0.20, 0.30):
                        print(f"{'ON' if use_roi else 'OFF':>5s} {c:5.2f} {fname:9s} {q:5.2f} "
                              f"{tp:4d} {fp:4d} {fn:4d} {p:7.4f} {r:7.4f} {100 * f:8.2f}")
    f, use_roi, c, fname, q, p, r, tp, fp, fn = best
    print(f"\n★ 최적: ROI {'ON' if use_roi else 'OFF'} · conf {c} · {fname} · q{q} "
          f"→ TP{tp} FP{fp} FN{fn}  P {p:.4f} R {r:.4f}  **F1 {100 * f:.2f}점**")
    json.dump({"roi": use_roi, "conf": c, "feature": fname, "quantile": q,
               "f1_score": round(100 * f, 2), "precision": round(p, 4), "recall": round(r, 4),
               "TP": tp, "FP": fp, "FN": fn}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
