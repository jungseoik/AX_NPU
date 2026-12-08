"""따라들어가기(T12) — **전경(움직임) 기반 특징**.

배경: 이 카메라는 천장 어안(top-down) 뷰라 사람이 방사 방향으로 눕고 휘어 보인다.
COCO 로 학습된 YOLO 는 여기서 사람을 자주 놓친다(오검출이 아니라 **미검출**).
실제로 FN 클립들은 사람이 눈에 뻔히 보이는데 conf 0.05 에서도 0~2명만 잡혔다.
회전 TTA(8각도)는 양성·음성을 똑같이 끌어올려 분리력이 늘지 않았다.

그래서 검출기를 거치지 않고 **개찰구 레인 안의 전경 덩어리**를 직접 잰다.
클립이 4~5초로 짧고 카메라가 고정이라 **중앙값 프레임 = 배경**이 잘 잡힌다.

프레임 특징(모두 ROI/레인 내부):
  · fgArea    : ROI 전체 전경 면적비
  · laneArea  : 레인별 전경 면적비의 최댓값      — 한 레인에 몸이 얼마나 차 있나
  · laneBlobs : 한 레인 안 전경 덩어리 개수 최댓값 — 두 사람이 떨어져 붙어가면 2
  · bigBlob   : 레인 내 최대 덩어리 면적비        — 붙어 통과하면 1인분보다 크다
집계는 클립별 상위 분위수.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

from .roi_build import scene_of
from .tailgate_roi import lanes_of

FEATS = ("fgArea", "laneArea", "laneBlobs", "bigBlob")


def lane_masks(entry, W, H):
    """ROI 폴리곤 ∩ 레인 세로 밴드 → 레인별 불리언 마스크."""
    poly = np.asarray(entry["polygon"], np.int32)
    sx, sy = W / entry.get("W", W), H / entry.get("H", H)
    poly = (poly * [sx, sy]).astype(np.int32)
    roi = np.zeros((H, W), np.uint8)
    cv2.fillPoly(roi, [poly], 1)
    out = []
    for lx1, _, lx2, _, _ in lanes_of(entry):
        band = np.zeros((H, W), np.uint8)
        band[:, int(lx1 * sx):max(int(lx2 * sx), int(lx1 * sx) + 1)] = 1
        m = (roi & band).astype(bool)
        if m.sum() > 200:
            out.append(m)
    return out, roi.astype(bool)


def clip_feats(path, entry, size=(480, 360), diff_thr=28, min_blob=120):
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, size))
    cap.release()
    if len(fr) < 3:
        return np.zeros((1, len(FEATS)), np.float32)
    W, H = size
    if entry is None:
        lanes, roi = [], np.ones((H, W), bool)
    else:
        lanes, roi = lane_masks(entry, W, H)
    if not lanes:
        lanes = [roi]
    stack = np.stack(fr).astype(np.float32)
    bg = np.median(stack, 0)
    roi_a = float(roi.sum())
    lane_a = [float(m.sum()) for m in lanes]
    ker = np.ones((3, 3), np.uint8)
    out = []
    for f in stack:
        fg = (np.abs(f - bg).mean(2) > diff_thr).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, ker)
        fg_roi = fg.astype(bool) & roi
        best_la = best_nb = best_bb = 0.0
        for m, A in zip(lanes, lane_a):
            lm = (fg_roi & m).astype(np.uint8)
            a = float(lm.sum()) / A
            n, _, st, _ = cv2.connectedComponentsWithStats(lm, 8)
            areas = [st[i, cv2.CC_STAT_AREA] for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_blob]
            best_la = max(best_la, a)
            best_nb = max(best_nb, float(len(areas)))
            best_bb = max(best_bb, (max(areas) / A) if areas else 0.0)
        out.append((float(fg_roi.sum()) / roi_a, best_la, best_nb, best_bb))
    return np.asarray(out, np.float32)


def build(root, item, roi_path, cache):
    ROI = json.load(open(roi_path, encoding="utf-8"))
    mf = {r["name"]: r for r in csv.DictReader(
        open(os.path.join(root, "MANIFEST.csv"), encoding="utf-8-sig")) if r["item"] == item}
    res = {}
    for p in tqdm(sorted(glob.glob(os.path.join(root, item, "*.mp4"))),
                  desc="  전경특징", unit="건", ncols=78):
        n = os.path.splitext(os.path.basename(p))[0]
        if n not in mf:
            continue
        res[n] = clip_feats(p, ROI.get(scene_of(mf[n]["src"])))
    np.savez_compressed(cache, **res)
    print(f"  [저장] {cache}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--roi", default="wave_npu/specs/roi_tailgate_manual.json")
    ap.add_argument("--cache", default="wave_npu/cache/tailgate_motion.npz")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.cache), exist_ok=True)
    if a.rebuild or not os.path.exists(a.cache):
        F = build(a.root, a.item, a.roi, a.cache)
    else:
        F = dict(np.load(a.cache))
        print(f"  [캐시] {a.cache} ({len(F)}건)")

    from .evaluate import prf1
    names = sorted(F)
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(os.path.join(a.root, a.item, n + ".csv"))))[1:]], bool).any() for n in names])
    print(f"\n{a.item}: 클립 {len(names)} (양성 {int(gt.sum())})")
    print(f"{'특징':10s} {'집계':>5s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'P':>7s} {'R':>7s} {'F1(점)':>8s}")
    best = None
    for fi, fname in enumerate(FEATS):
        for q in (1.0, 0.95, 0.90, 0.80, 0.70):
            v = np.asarray([np.quantile(F[n][:, fi], q) for n in names])
            b = None
            for t in np.unique(np.quantile(v, np.linspace(0, 1, 300))):
                p, r, f, tp, fp, fn = prf1(v >= t, gt)
                if b is None or f > b[0]:
                    b = (f, p, r, tp, fp, fn, t)
            f, p, r, tp, fp, fn, t = b
            if best is None or f > best[0]:
                best = (f, fname, q, t, p, r, tp, fp, fn)
            if q in (0.95, 0.80):
                print(f"{fname:10s} {q:5.2f} {tp:4d} {fp:4d} {fn:4d} {p:7.4f} {r:7.4f} {100*f:8.2f}")
    f, fname, q, t, p, r, tp, fp, fn = best
    print(f"\n★ 전경 단독 최적: {fname} · q{q} · thr {t:.5f} → TP{tp} FP{fp} FN{fn}  **F1 {100*f:.2f}점**")


if __name__ == "__main__":
    main()
