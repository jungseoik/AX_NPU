"""따라들어가기(T12) + 군중혼잡(T8) — 운영 로직을 NPU로 이식.

## 따라들어가기 (yonsei_tailgate)
분류기로 풀 수 있는 문제가 아니다. 운영 모듈은 **사람 bbox 의 세로 위치 히스토그램 분산**을 본다:

  · 프레임마다 ROI 안의 사람들을 세로 위치로 0..W-1 버킷에 매핑해 누적 히스토그램을 만든다
  · 사람이 다 빠져나가면(now_people_count==0) 그 히스토그램의 **분산**을 본다
      분산 큼  → 한 명씩 시간차를 두고 통과 = 정상
      분산 작음 → 여럿이 같은 위치에 뭉쳐 빠르게 통과 = 꼬리물기
  · 추가로 "2명이 5프레임 안에 빠져나감"(flag_fast_out_2_people)도 이벤트로 본다

이 구현은 ROI 폴리곤이 없는 평가 클립에 맞춰 **프레임 전체를 ROI 로 간주**하고,
알람(이벤트 상태)이 아니라 **프레임 점수**를 낸다(평가가 프레임/클립 F1 이므로).
점수 = 그 시점까지의 창에서 계산한 "꼬리물기다움" = max(0, thr − 분산)/thr 을 0..1 로.

## 군중혼잡 (DaeGu_crowd_people 대체)
CLIP-EBC 밀도회귀 대신 **YOLO11 사람 카운트**를 쓴다(지시사항). 점수 = 사람수/기준치.
기본 기준 30명 이상이면 혼잡.
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np
from tqdm import tqdm

TAIL_QUEUE_WINDOW_SIZE = 9          # 운영 config 와 동일
VARIANCE_THRESHOLD = 1.6            # 운영 기본값 (낮을수록 오탐↑미탐↓)
PATIENCE = 3


def person_boxes(dets, max_n=16):
    return [x for x in dets if int(x[5]) == 0][:max_n]


def tailgate_scores(frames, det, batch=32, var_thr=VARIANCE_THRESHOLD,
                    win=TAIL_QUEUE_WINDOW_SIZE):
    """운영 TailgateEventManager 를 프레임 점수로 옮긴 것.

    상태: 누적 히스토그램(win) + 직전 사람수 + 프레임수 + patience + out_first_person.
    사람이 다 빠진 시점에 분산을 재고, 그 값을 점수로 환산해 **그 구간 전체에 채운다**
    (이벤트가 "통과 과정 전체"에 걸쳐 있으므로).
    """
    H = frames[0].shape[0]
    hist = np.zeros(win, np.float64)
    n_before = n_frame = patience = out_first = 0
    seg_start = 0
    scores = np.zeros(len(frames), np.float32)

    allb = []
    for s in range(0, len(frames), batch):
        allb += [person_boxes(d) for d in det.detect_batch(frames[s:s + batch])]

    for i, boxes in enumerate(allb):
        n = len(boxes)
        if patience == 0 and n <= 1:
            n_before = n
            seg_start = i + 1
            continue
        if out_first:
            if n_before - n >= 1:
                out_first = 1
        else:
            if n == 2:
                patience = PATIENCE
            if n_before - n >= 1:
                out_first = 1
        if n:
            patience = PATIENCE
        else:
            patience -= 1
        n_frame += 1
        for x1, y1, x2, y2, conf, c in boxes:                 # 세로 위치 → 버킷
            rel = min(1.0, max(0.0, ((y1 + y2) / 2) / H))
            hist[min(win - 1, int(rel * win))] += 1

        if n == 0 and (patience <= 0 or i == len(allb) - 1):  # 다 빠져나감 → 판정
            var = float(np.var(hist))
            fast2 = n_frame < 5
            sc = 1.0 if fast2 else float(max(0.0, var_thr - var) / var_thr)
            if out_first:
                scores[seg_start:i + 1] = sc
            hist[:] = 0
            n_frame = patience = out_first = 0
            seg_start = i + 1
        n_before = n
    return scores


def crowd_scores(frames, det, batch=32, thr_people=30):
    """사람 수 카운트 → 점수 = 사람수 / 기준. 1.0 이상이면 혼잡."""
    out = []
    for s in range(0, len(frames), batch):
        for d in det.detect_batch(frames[s:s + batch]):
            out.append(len(person_boxes(d, max_n=999)) / float(thr_people))
    return np.asarray(out, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["tailgate", "crowd"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--model", default="yolo11m", help="군중은 무거운 모델 권장(yolo11l/x)")
    ap.add_argument("--od-conf", type=float, default=0.35)
    ap.add_argument("--var-thr", type=float, default=VARIANCE_THRESHOLD)
    ap.add_argument("--thr-people", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from yolo_npu.detect import YOLONPU
    det = YOLONPU.load(a.model, "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")],
                       conf_thres=a.od_conf)
    print(f"[NPU] {a.model} {len(det)}카드  conf={a.od_conf}")

    out = {}
    for p in tqdm(sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4"))),
                  desc=f"  {a.task}", unit="건", ncols=78):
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
        s = (tailgate_scores(fr, det, a.batch, a.var_thr) if a.task == "tailgate"
             else crowd_scores(fr, det, a.batch, a.thr_people))
        out[os.path.splitext(os.path.basename(p))[0]] = s
    del det
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"[저장] {a.out}  ({len(out)}클립)")


if __name__ == "__main__":
    main()
