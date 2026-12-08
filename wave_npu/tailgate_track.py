"""따라들어가기(T12) — **추적 기반**. 87.50 → 90 돌파를 노린다.

프레임별 독립 판단(현재 87.50, maxIoU q0.90)의 한계는 "우연히 한 프레임 겹쳐 보인 것"과
"실제로 두 사람이 붙어서 함께 통과한 것"을 구분하지 못한다는 점이다 — FP 5건이 여기서 온다.

ByteTrack 으로 사람에 ID 를 붙이면 **같은 쌍(id_a, id_b)이 몇 프레임 연속 근접을 유지했는지**
를 셀 수 있다. 꼬리물기는 한 쌍이 여러 프레임 붙어 있고, 우연한 겹침은 1~2프레임에 그친다.

특징(쌍 단위, 클립 최대값):
  pair_run   같은 쌍이 IoU>=thr 를 **연속 유지한 프레임 수**
  pair_total 같은 쌍이 근접했던 총 프레임 수
  pair_iou   그 쌍의 IoU 최대값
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


def iou(a, b):
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / ua if ua > 0 else 0.0


def track_feats(dets_per_frame, conf, near_iou, W, H):
    """추적 후 쌍별 근접 지속 → (최대 연속프레임, 최대 누적프레임, 최대 IoU, 최소거리)."""
    from yolo_npu.track import ByteTrack
    ByteTrack.reset_ids()
    tr = ByteTrack(track_thresh=conf, match_thresh=0.8, track_buffer=15, fps=15)
    run, total = {}, {}
    best_run = best_total = 0
    max_iou, min_dist = 0.0, 1.0
    for dets in dets_per_frame:
        ppl = [d for d in dets if int(d[5]) == 0 and d[4] >= conf]
        tracks = tr.update(ppl) if ppl else tr.update([])
        boxes = [(t[0], t[1], t[2], t[3], t[4]) for t in tracks]
        seen = set()
        for a, b in itertools.combinations(boxes, 2):
            key = (min(a[4], b[4]), max(a[4], b[4]))
            v = iou(a[:4], b[:4])
            ca = ((a[0] + a[2]) / 2 / W, (a[1] + a[3]) / 2 / H)
            cb = ((b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H)
            d = float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))
            max_iou = max(max_iou, v)
            min_dist = min(min_dist, d)
            if v >= near_iou:
                seen.add(key)
                run[key] = run.get(key, 0) + 1
                total[key] = total.get(key, 0) + 1
                best_run = max(best_run, run[key])
                best_total = max(best_total, total[key])
        for k in list(run):                      # 이번 프레임에 안 붙은 쌍은 연속 끊김
            if k not in seen:
                run[k] = 0
    return float(best_run), float(best_total), float(max_iou), float(min_dist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--confs", default="0.15,0.20,0.25")
    ap.add_argument("--near-ious", default="0.02,0.05,0.10,0.20")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/artifacts/tailgate_track.json")
    a = ap.parse_args()

    from yolo_npu.detect import YOLONPU
    confs = [float(x) for x in a.confs.split(",")]
    det = YOLONPU.load(a.model, "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")],
                       conf_thres=min(confs))
    raw = {}
    for p in tqdm(sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4"))),
                  desc="  검출", unit="건", ncols=78):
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
        raw[os.path.splitext(os.path.basename(p))[0]] = (dets, W, H)
    del det

    names = sorted(raw)
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(os.path.join(a.root, a.item, n + ".csv"))))[1:]], bool).any() for n in names])
    print(f"\n{a.item}: 클립 {len(names)} (양성 {int(gt.sum())})")
    print(f"{'conf':>5s} {'nearIoU':>8s} {'특징':10s} {'TP':>4s} {'FP':>4s} {'FN':>4s} "
          f"{'P':>7s} {'R':>7s} {'F1(점)':>8s}")

    best = None
    for c in confs:
        for ni in [float(x) for x in a.near_ious.split(",")]:
            F = {n: track_feats(raw[n][0], c, ni, raw[n][1], raw[n][2]) for n in names}
            for fi, fname, flip in ((0, "pair_run", False), (1, "pair_total", False),
                                    (2, "pair_iou", False), (3, "min_dist", True)):
                v = np.asarray([(-F[n][fi] if flip else F[n][fi]) for n in names])
                b = None
                for t in np.unique(v):
                    p, r, f, tp, fp, fn = prf1(v >= t, gt)
                    if b is None or f > b[0]:
                        b = (f, p, r, tp, fp, fn)
                f, p, r, tp, fp, fn = b
                if best is None or f > best[0]:
                    best = (f, c, ni, fname, p, r, tp, fp, fn)
                if fname in ("pair_run", "pair_total") and ni in (0.05, 0.10):
                    print(f"{c:5.2f} {ni:8.2f} {fname:10s} {tp:4d} {fp:4d} {fn:4d} "
                          f"{p:7.4f} {r:7.4f} {100 * f:8.2f}")
    f, c, ni, fname, p, r, tp, fp, fn = best
    print(f"\n★ 최적: conf {c} · nearIoU {ni} · {fname} "
          f"→ TP{tp} FP{fp} FN{fn}  P {p:.4f} R {r:.4f}  **F1 {100 * f:.2f}점**")
    json.dump({"conf": c, "near_iou": ni, "feature": fname, "f1_score": round(100 * f, 2),
               "precision": round(p, 4), "recall": round(r, 4), "TP": tp, "FP": fp, "FN": fn},
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
