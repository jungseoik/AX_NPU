"""흡연 후보 클립을 **피사체 근접도**로 선별 — YOLO11(NPU) 사람 bbox 크기 기준.

"명확하게 가까운 흡연 장면"을 고르기 위한 객관적 기준이 필요하다. 해상도·이벤트 길이·
파일명에는 피사체 거리 정보가 없으므로, **검출기로 사람 크기를 재서** 근접도를 정량화한다.

  근접도 = 이벤트 구간 표본 프레임에서의 사람 bbox 면적 비율(프레임 대비) 중앙값

평가 대상(PE-Core 흡연 유사도)이 **아닌** 별개 모델(YOLO11 person)을 쓴다. 평가할 모델의
점수로 평가셋을 고르면 그 모델이 이미 맞히는 것만 남아 F1 이 측정이 아니라 자기확인이 된다.
사람 크기는 모델과 무관한 촬영 조건이라 선별 기준으로 성적서에 그대로 기재할 수 있다.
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

SMOKE = "nas/192tb_poc_benchmark/PIA_Smoking_balanced/dataset/PIA_balanced_v1_smoke"


def candidates(root, min_ev, max_ev, win_s):
    """[(video, fps, n, ev_start, ev_end, win_start)] — 유효 흡연 이벤트마다 윈도 1개."""
    out = []
    for jp in sorted(glob.glob(f"{root}/*/*.json")):
        base = jp[:-5]
        mp4, cp = base + ".mp4", base + ".csv"
        if not (os.path.exists(mp4) and os.path.exists(cp)):
            continue
        d = json.load(open(jp, encoding="utf-8"))
        fps = float(d["video_info"].get("fps") or 30)
        rows = list(csv.DictReader(open(cp, encoding="utf-8-sig")))
        col = [c for c in rows[0] if c != "frame"][0]
        lab = np.asarray([int(r[col]) for r in rows], bool)
        W = int(round(win_s * fps))
        for v in (d.get("clips") or {}).values():
            t = v.get("timestamp")
            if not t or len(t) != 2:
                continue
            s, e = int(min(t)), int(max(t))
            if not (min_ev <= (e - s) / fps <= max_ev):
                continue
            st = max(0, min(len(lab) - W, (s + e) // 2 - W // 2))
            if st + W > len(lab) or not lab[st:st + W].any():
                continue
            out.append({"video": mp4, "fps": fps, "n": len(lab), "ev": (s, e),
                        "start": st, "W": W})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, default=6.0)
    ap.add_argument("--min-ev", type=float, default=2.0)
    ap.add_argument("--max-ev", type=float, default=15.0)
    ap.add_argument("--samples", type=int, default=5, help="후보당 표본 프레임 수")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/artifacts/smoking_closeup.csv")
    a = ap.parse_args()

    cand = candidates(SMOKE, a.min_ev, a.max_ev, a.win)
    print(f"[후보] 흡연 이벤트 윈도 {len(cand)}건 "
          f"({len({c['video'] for c in cand})}개 영상)")

    from yolo_npu.detect import YOLONPU
    det = YOLONPU.load("yolo11m", "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")], conf_thres=0.25)

    rows = []
    for c in tqdm(cand, desc="  근접도 측정", unit="건", ncols=78):
        cap = cv2.VideoCapture(c["video"])
        idx = np.linspace(c["start"], c["start"] + c["W"] - 1, a.samples).astype(int)
        frames = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(f)
        cap.release()
        if not frames:
            continue
        H, Wd = frames[0].shape[:2]
        areas, counts = [], []
        for d in det.detect_batch(frames):
            p = [x for x in d if int(x[5]) == 0]
            areas.append(max(((x[2] - x[0]) * (x[3] - x[1]) / (H * Wd) for x in p), default=0.0))
            counts.append(len(p))
        rows.append({"video": c["video"], "start": c["start"], "W": c["W"],
                     "fps": round(c["fps"], 3), "n": c["n"],
                     "ev_s": c["ev"][0], "ev_e": c["ev"][1],
                     "person_area": round(float(np.median(areas)), 6),
                     "person_max": round(float(np.max(areas)), 6),
                     "n_person": round(float(np.median(counts)), 2)})
    del det                       # YOLONPU 는 __del__ 에서 정리한다

    rows.sort(key=lambda r: -r["person_area"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    q = np.quantile([r["person_area"] for r in rows], [0, .25, .5, .75, .9, 1])
    print(f"\n  사람 bbox 면적비 분위수: "
          + "  ".join(f"{p}%={v:.4f}" for p, v in zip([0, 25, 50, 75, 90, 100], q)))
    print(f"  사람 미검출(0.0) 후보: {sum(1 for r in rows if r['person_area'] == 0)}건")
    print(f"  상위 40건 면적비: {rows[0]['person_area']:.4f} ~ {rows[39]['person_area']:.4f}"
          f"  (영상 {len({r['video'] for r in rows[:40]})}개)")
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
