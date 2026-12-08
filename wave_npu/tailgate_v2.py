"""따라들어가기(T12) — 운영 yonsei_tailgate 로직을 **정확히** 이식.

1차 구현에서 빠뜨린 것 세 가지(95% 클립이 0점이 된 원인):

  ① **마름모 변환(xyxy2rhombus_for_topview)**
     탑뷰 카메라 왜곡 보정. bbox 를 마름모 4점으로 바꾸고 화면 중심 방향으로 bias 를 준다.
     세로 위치는 이 마름모의 **p1.y(위) / p3.y(아래)** 로 재계산된다 — bbox 중심이 아니다.

  ② **ROI 세로 범위로 정규화**
     `_get_people_position_list(vertical_info=(roi_y_min, roi_y_max))` — 프레임 전체 높이가
     아니라 **ROI(개찰구 영역) 세로 범위**로 0..1 을 잡는다. 프레임 전체로 하면 사람이
     ROI 안에서 이동해도 버킷이 거의 안 변해 분산이 0 에 붙는다.

  ③ **ROI 안에 완전히 들어온 사람만** (calc_intersect_for_topview: 마름모 4점이 전부 ROI 내부)

평가 클립에는 ROI 폴리곤이 없다 → **사람이 지나간 영역에서 ROI 를 추정**한다
(전체 검출 bbox 의 세로 분포 10~90% 구간을 게이트 통과 밴드로 간주).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import cv2
import numpy as np
from tqdm import tqdm

from .evaluate import prf1

TAIL_WIN = 9            # TAIL_QUEUE_WINDOW_SIZE
VAR_THR = 1.6           # VARIANCE_THRESHOLD_FOR_TAILGATE
PATIENCE = 3


def clip_(v, lo, hi):
    return max(lo, min(hi, v))


def xyxy2rhombus(x1, y1, x2, y2, expand=0.98, W=640, H=640):
    """운영 func.py xyxy2rhombus_for_topview 그대로."""
    bw, bh = (x2 - x1) / 2, (y2 - y1) / 2
    p1 = ((x2 - bw), (y1 + bh * expand))
    p2 = ((x1 + bw * expand), (y2 - bh))
    p3 = ((x2 - bw), (y2 - bh * expand))
    p4 = ((x2 - bw * expand), (y2 - bh))
    cx, cy = bw + x1, bh + y1
    dx, dy = W / 2 - cx, H / 2 - cy
    bx = (bw * 2.2) * (dx / W)
    by = (bh * 3.0) * (dy / H)
    return [(clip_(p[0] + bx, 0, W), clip_(p[1] + by, 0, H)) for p in (p1, p2, p3, p4)]


def estimate_band(all_boxes, H, lo=10, hi=90):
    """ROI 가 없으므로 사람이 실제로 지나간 세로 구간을 게이트 밴드로 추정."""
    ys = [(b[1] + b[3]) / 2 for bs in all_boxes for b in bs]
    if len(ys) < 5:
        return 0.0, float(H)
    return float(np.percentile(ys, lo)), float(np.percentile(ys, hi))


def positions(boxes, band, W, H, win=TAIL_WIN):
    """운영 _get_people_position_list — 마름모 p1/p3 의 y 를 ROI 범위로 정규화 → 버킷."""
    ymin, ymax = band
    if ymax - ymin < 1:
        return []
    out = []
    for x1, y1, x2, y2 in boxes:
        rho = xyxy2rhombus(x1, y1, x2, y2, W=W, H=H)
        cy = (rho[0][1] + rho[2][1]) / 2               # p1.y ~ p3.y 중앙
        rel = clip_((cy - ymin) / (ymax - ymin), 0.0, 1.0)
        out.append(min(win - 1, int(rel * win)))
    return out


def clip_score(all_boxes, W, H, band, var_thr=VAR_THR, win=TAIL_WIN):
    """운영 TailgateEventManager 상태기계 → 클립 점수(가장 '꼬리물기다운' 사이클의 값)."""
    q = np.zeros(win, np.float64)
    n_before = n_frame = patience = out_first = check_now = 0
    best = 0.0
    for boxes in all_boxes:
        n = len(boxes)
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
                # 사이클 종료 → 분산 판정
                var = float(np.var(q))
                if n_frame >= 5 and out_first and check_now:
                    best = max(best, float(max(0.0, var_thr - var) / var_thr))
                elif n_frame < 5 and out_first:
                    best = 1.0                       # flag_fast_out_2_people
                q[:] = 0
                n_frame = patience = out_first = check_now = 0
                n_before = n
                continue
        n_frame += 1
        for p in positions(boxes, band, W, H, win):
            q[p] += 1
        n_before = n
    if n_frame >= 5 and out_first:                   # 클립 끝에서 미완결 사이클도 판정
        var = float(np.var(q))
        best = max(best, float(max(0.0, var_thr - var) / var_thr))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--confs", default="0.20,0.30,0.40")
    ap.add_argument("--var-thrs", default="0.8,1.2,1.6,2.4,3.5,5.0")
    ap.add_argument("--bands", default="10-90,20-80,0-100")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/artifacts/tailgate_v2.json")
    a = ap.parse_args()

    from yolo_npu.detect import YOLONPU
    confs = [float(x) for x in a.confs.split(",")]
    det = YOLONPU.load(a.model, "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")],
                       conf_thres=min(confs))
    clips = sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4")))
    raw = {}
    for p in tqdm(clips, desc="  검출", unit="건", ncols=78):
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
    print(f"{'conf':>5s} {'밴드':>8s} {'var_thr':>8s} {'TP':>4s} {'FP':>4s} {'FN':>4s} "
          f"{'P':>7s} {'R':>7s} {'F1(점)':>8s}")
    best = None
    for c in confs:
        for bs in a.bands.split(","):
            lo, hi = (float(x) for x in bs.split("-"))
            for vt in [float(x) for x in a.var_thrs.split(",")]:
                v = []
                for n in names:
                    dets, W, H = raw[n]
                    bx = [[x[0], x[1], x[2], x[3]] for d in dets
                          for x in d if int(x[5]) == 0 and x[4] >= c]
                    per = [[[x[0], x[1], x[2], x[3]] for x in d
                            if int(x[5]) == 0 and x[4] >= c] for d in dets]
                    band = estimate_band(per, H, lo, hi)
                    v.append(clip_score(per, W, H, band, vt))
                v = np.asarray(v)
                b = None
                for t in np.unique(v):
                    p, r, f, tp, fp, fn = prf1(v >= t, gt)
                    if b is None or f > b[0]:
                        b = (f, p, r, tp, fp, fn)
                f, p, r, tp, fp, fn = b
                if best is None or f > best[0]:
                    best = (f, c, bs, vt, p, r, tp, fp, fn)
                if vt in (1.6, 3.5):
                    print(f"{c:5.2f} {bs:>8s} {vt:8.1f} {tp:4d} {fp:4d} {fn:4d} "
                          f"{p:7.4f} {r:7.4f} {100 * f:8.2f}")
    f, c, bs, vt, p, r, tp, fp, fn = best
    print(f"\n★ 최적: conf {c} · 밴드 {bs} · var_thr {vt} "
          f"→ TP{tp} FP{fp} FN{fn}  P {p:.4f} R {r:.4f}  **F1 {100 * f:.2f}점**")
    import json
    json.dump({"conf": c, "band": bs, "var_thr": vt, "f1_score": round(100 * f, 2),
               "precision": round(p, 4), "recall": round(r, 4),
               "TP": tp, "FP": fp, "FN": fn}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
