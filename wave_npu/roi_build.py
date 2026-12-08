"""장면(카메라)별 ROI 자동 도출 — 따라들어가기(T12) 운영 로직에 필요한 ROI 를 데이터로 만든다.

운영 모듈은 사용자가 GUI 로 그린 개찰구 폴리곤 + 레인 분할선을 DB 로 받는다.
평가 클립에는 그 정보가 없고, 영상을 눈으로 볼 수 없으므로 **사람 통행 분포에서 도출**한다:

  ① 같은 원본 영상(=같은 카메라)에서 나온 클립들을 한 장면으로 묶는다
     (클립 파일명 `<stem>_<시작>_<끝>.mp4` 의 stem 이 원본, 즉 카메라)
  ② 그 장면의 모든 클립에서 사람 bbox 중심을 모은다
  ③ ROI = 통행이 실제로 일어난 영역 (x/y 각각 p_lo~p_hi 분위수 박스)
  ④ 레인 분할 = x 축 히스토그램의 골짜기에서 수직으로 자른다
     (개찰구는 보통 나란한 레인이고, 레인 사이는 통행이 없어 골이 생긴다)

**ROI 는 사전 산출물**이다: 한 번 만들어 json 으로 저장하고, 평가 때는 읽어 쓴다.
`--render` 로 ROI 를 그린 미리보기 이미지를 남겨 사람이 검수할 수 있게 한다.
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


def scene_of(src: str) -> str:
    """클립 원본 경로 → 장면(카메라) 키. `ktt_7th/d1_tailgate` 꼴."""
    ktt = src.split("/")[0]
    stem = re.sub(r"_\d+_\d+$", "", os.path.basename(src)[:-4])
    return f"{ktt}/{stem}"


def lane_splits(xs, W, n_max=4, min_gap=0.12):
    """x 히스토그램의 골짜기 → 레인 분할선. 개찰구 레인 사이는 통행이 비어 골이 된다."""
    if len(xs) < 50:
        return []
    h, edges = np.histogram(xs, bins=24, range=(0, W))
    h = h / max(h.max(), 1)
    cuts = []
    for i in range(2, len(h) - 2):
        if h[i] < 0.18 and h[i] <= h[i - 1] and h[i] <= h[i + 1]:
            x = (edges[i] + edges[i + 1]) / 2
            if all(abs(x - c) > min_gap * W for c in cuts):
                cuts.append(float(x))
    return sorted(cuts)[:n_max - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--od-conf", type=float, default=0.25)
    ap.add_argument("--p-lo", type=float, default=5.0, help="ROI 범위 하위 분위수")
    ap.add_argument("--p-hi", type=float, default=95.0)
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/specs/roi_tailgate.json")
    ap.add_argument("--render", default="wave_npu/artifacts/roi_preview")
    a = ap.parse_args()

    mf = {r["name"]: r for r in csv.DictReader(
        open(os.path.join(a.root, "MANIFEST.csv"), encoding="utf-8-sig")) if r["item"] == a.item}

    from yolo_npu.detect import YOLONPU
    det = YOLONPU.load(a.model, "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")],
                       conf_thres=a.od_conf)

    scenes: dict = {}
    for p in tqdm(sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4"))),
                  desc="  통행 분포 수집", unit="건", ncols=78):
        n = os.path.splitext(os.path.basename(p))[0]
        if n not in mf:
            continue
        sc = scene_of(mf[n]["src"])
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
        s = scenes.setdefault(sc, {"cx": [], "cy": [], "W": W, "H": H, "frame": fr[len(fr) // 2],
                                   "clips": 0})
        s["clips"] += 1
        for d in det.detect_batch(fr):
            for x1, y1, x2, y2, conf, c in d:
                if int(c) == 0:
                    s["cx"].append((x1 + x2) / 2)
                    s["cy"].append((y1 + y2) / 2)
    del det

    os.makedirs(a.render, exist_ok=True)
    out = {}
    print(f"\n{'장면':24s} {'클립':>4s} {'사람':>6s} {'ROI (x1,y1,x2,y2)':>28s} {'레인':>4s}")
    for sc, s in sorted(scenes.items()):
        cx, cy = np.asarray(s["cx"]), np.asarray(s["cy"])
        if len(cx) < 20:
            print(f"{sc:24s} {s['clips']:4d} {len(cx):6d}   (표본 부족 → 프레임 전체)")
            roi = [0, 0, s["W"], s["H"]]
            cuts = []
        else:
            x1, x2 = np.percentile(cx, [a.p_lo, a.p_hi])
            y1, y2 = np.percentile(cy, [a.p_lo, a.p_hi])
            roi = [float(x1), float(y1), float(x2), float(y2)]
            cuts = lane_splits(cx[(cx >= x1) & (cx <= x2)], s["W"])
            print(f"{sc:24s} {s['clips']:4d} {len(cx):6d}   "
                  f"({roi[0]:6.0f},{roi[1]:6.0f},{roi[2]:6.0f},{roi[3]:6.0f}) {len(cuts)+1:4d}")
        out[sc] = {"roi": roi, "lane_cuts": cuts, "W": s["W"], "H": s["H"],
                   "n_person": len(cx), "n_clips": s["clips"]}
        # 미리보기 렌더
        im = s["frame"].copy()
        cv2.rectangle(im, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), (0, 165, 255), 3)
        for c in cuts:
            cv2.line(im, (int(c), int(roi[1])), (int(c), int(roi[3])), (0, 255, 255), 2)
        cv2.putText(im, sc, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        cv2.imwrite(os.path.join(a.render, sc.replace("/", "__") + ".jpg"), im)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n[저장] {a.out}  장면 {len(out)}종")
    print(f"[미리보기] {a.render}/  (ROI 주황 박스 · 레인 분할선 노란 선)")


if __name__ == "__main__":
    main()
