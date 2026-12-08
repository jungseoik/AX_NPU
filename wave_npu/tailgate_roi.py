"""따라들어가기(T12) — **ROI 적용** 운영 로직. roi_build 가 만든 장면별 ROI 를 읽어 쓴다.

운영 yonsei_tailgate 와 동일한 구조:
  · 장면(카메라)마다 개찰구 ROI + 레인 분할선 → **레인별로 독립 판정**
  · 레인 안에 완전히 들어온 사람만 집계(마름모 4점 포함 대신 중심 포함으로 단순화)
  · 사람 세로 위치를 **레인 세로 범위**로 0..W-1 버킷에 매핑 → 누적 히스토그램
  · 사람이 다 빠지면 분산 판정: 분산 작음 = 뭉쳐서 통과 = 꼬리물기
  · 클립 점수 = 레인들 중 최대 "꼬리물기다움"

1차 구현이 실패한 이유가 여기 다 들어 있다: 프레임 전체를 ROI 1개로 보면
① 옆 레인 사람이 섞이고 ② 세로 정규화 범위가 너무 커서 버킷이 안 움직인다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

import cv2
import numpy as np
from tqdm import tqdm

from .evaluate import prf1
from .roi_build import scene_of

WIN = 9
PATIENCE = 3


def lanes_of(entry):
    """ROI + 분할선 → 레인 박스. 수동 폴리곤(`polygon`)과 자동 박스(`roi`) 둘 다 받는다."""
    if "polygon" in entry:
        p = np.asarray(entry["polygon"], float)
        x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
        poly = p
    else:
        x1, y1, x2, y2 = entry["roi"]
        poly = None
    cuts = [c for c in entry.get("lane_cuts", []) if x1 < c < x2]
    xs = [x1] + sorted(cuts) + [x2]
    return [(xs[i], y1, xs[i + 1], y2, poly) for i in range(len(xs) - 1)]


def in_poly(poly, x, y):
    """폴리곤 내부 판정(ray casting). poly 가 None 이면 항상 True(박스만 사용)."""
    if poly is None:
        return True
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def lane_score(per_frame_boxes, lane, var_thr, win=WIN):
    """한 레인의 상태기계 → 그 레인에서 관측된 최대 '꼬리물기다움'."""
    lx1, ly1, lx2, ly2, poly = lane
    span = max(ly2 - ly1, 1.0)
    q = np.zeros(win, np.float64)
    n_before = n_frame = patience = out_first = check_now = 0
    best = 0.0
    for boxes in per_frame_boxes:
        inside = []
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if lx1 <= cx <= lx2 and ly1 <= cy <= ly2 and in_poly(poly, cx, cy):
                inside.append(cy)
        n = len(inside)
        if patience == 0 and n <= 1:
            n_before = n
            continue
        if out_first:
            if check_now:
                check_now = 0
                q[:] = 0
            if n_before - n >= 1:
                out_first, check_now = 1, 1
        else:
            if n == 2:
                patience = PATIENCE
            if n_before - n >= 1:
                out_first = 1
        if n:
            patience = PATIENCE
        else:
            patience -= 1
            if patience <= 0:
                var = float(np.var(q))
                if n_frame >= 5 and out_first and check_now:
                    best = max(best, max(0.0, var_thr - var) / var_thr)
                elif n_frame < 5 and out_first:
                    best = 1.0
                q[:] = 0
                n_frame = patience = out_first = check_now = 0
                n_before = n
                continue
        n_frame += 1
        for cy in inside:
            rel = min(1.0, max(0.0, (cy - ly1) / span))     # **레인** 세로 범위로 정규화
            q[min(win - 1, int(rel * win))] += 1
        n_before = n
    if n_frame >= 5 and out_first:
        best = max(best, max(0.0, var_thr - float(np.var(q))) / var_thr)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--roi", default="wave_npu/specs/roi_tailgate_manual.json")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--confs", default="0.20,0.30,0.40")
    ap.add_argument("--var-thrs", default="0.5,1.0,1.6,2.5,4.0,6.0,9.0")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/artifacts/tailgate_roi.json")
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
        dets = []
        for s in range(0, len(fr), 32):
            dets += det.detect_batch(fr[s:s + 32])
        raw[n] = (dets, scene_of(mf[n]["src"]))
    del det

    names = sorted(raw)
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(os.path.join(a.root, a.item, n + ".csv"))))[1:]], bool).any() for n in names])
    nl = {s: len(lanes_of(v)) for s, v in ROI.items()}
    print(f"\n{a.item}: 클립 {len(names)} (양성 {int(gt.sum())}) · 장면 {len(ROI)} · "
          f"레인 {min(nl.values())}~{max(nl.values())}개")
    print(f"{'conf':>5s} {'var_thr':>8s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'P':>7s} {'R':>7s} {'F1(점)':>8s}")

    best = None
    for c in confs:
        for vt in [float(x) for x in a.var_thrs.split(",")]:
            v = []
            for n in names:
                dets, sc = raw[n]
                per = [[[x[0], x[1], x[2], x[3]] for x in d
                        if int(x[5]) == 0 and x[4] >= c] for d in dets]
                lanes = lanes_of(ROI[sc]) if sc in ROI else []
                v.append(max((lane_score(per, L, vt) for L in lanes), default=0.0))
            v = np.asarray(v)
            b = None
            for t in np.unique(v):
                p, r, f, tp, fp, fn = prf1(v >= t, gt)
                if b is None or f > b[0]:
                    b = (f, p, r, tp, fp, fn)
            f, p, r, tp, fp, fn = b
            if best is None or f > best[0]:
                best = (f, c, vt, p, r, tp, fp, fn)
            print(f"{c:5.2f} {vt:8.1f} {tp:4d} {fp:4d} {fn:4d} {p:7.4f} {r:7.4f} {100 * f:8.2f}")
    f, c, vt, p, r, tp, fp, fn = best
    print(f"\n★ 최적: conf {c} · var_thr {vt} → TP{tp} FP{fp} FN{fn}  "
          f"P {p:.4f} R {r:.4f}  **F1 {100 * f:.2f}점**")
    json.dump({"conf": c, "var_thr": vt, "f1_score": round(100 * f, 2),
               "precision": round(p, 4), "recall": round(r, 4), "TP": tp, "FP": fp, "FN": fn},
              open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
