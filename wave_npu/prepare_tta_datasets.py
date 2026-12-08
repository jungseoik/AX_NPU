"""평가 데이터셋과 정답 시트를 인증 패키지 구조로 배치한다.

각 항목 폴더에 아래 셋을 만든다(합의서 시험절차서의 '시료' 항목).
  dataset/            평가용 영상
  Ground_Truth.csv    `id,label` — 판정 단위별 정답
  eval_targets.csv    `id` 만 — **추론이 판정해야 할 대상 목록**(정답은 들어 있지 않다)

`eval_targets.csv` 를 따로 두는 이유: 추론 단계가 정답 파일을 열지 않게 하려는 것이다.
군중혼잡처럼 라벨이 일부 프레임(분당 1장)에만 있는 항목은 대상 목록이 꼭 필요하다.

판정 단위(`level`)에 따라 id 가 달라진다.
  frame → "<영상파일명>#<프레임번호>"
  clip  → "<영상파일명>"
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil

import cv2
import numpy as np

from .gt import frame_labels, load_frame_csv, load_labels

E = "eval/datasets"
CROWD = "wave_npu/cache/_crowd_src/TTA_dataset_fps1"

# 항목 → (원본 폴더, 라벨형식, 이벤트 카테고리명)
SRC = {
    # TC1~TC4 는 AX 테스트셋(이벤트 50건뿐)을 정상 50건으로 증강한 `TTA_4종_AX` 를 쓴다.
    # 라벨이 프레임 CSV 라 fps 왕복이 없다(`wave_npu.augment_ax` 가 json 에서 변환해 저장).
    "fall":           (f"{E}/TTA_4종_AX/TC1_AX", "csv", "falldown"),
    "fire":           (f"{E}/TTA_4종_AX/TC2_AX", "csv", "fire"),
    "smoke":          (f"{E}/TTA_4종_AX/TC3_AX", "csv", "smoke"),
    "intrusion":      (f"{E}/TTA_4종_AX/TC4_AX", "csv", "intrusion"),
    "loitering":      (f"{E}/TTA_1종_배회/loitering", "csv", "loitering"),
    # TC6·TC9·TC10 은 원본이 150건이라 합의서 기준 100건으로 줄인 `TTA_3종_100` 을 쓴다
    # (고정 시드 균등 무작위, 구성비 유지 — `wave_npu.subset_3cat`).
    "violence":       (f"{E}/TTA_3종_100/elv_violence", "csv", "elv_violence"),
    "smoking":        (f"{E}/TTA_1종_흡연HF/smoking", "csv", "smoking"),
    "elevator_fall":  (f"{E}/TTA_3종_100/elv_falldown", "csv", "elv_falldown"),
    "escalator_fall": (f"{E}/TTA_3종_100/esc_falldown", "csv", "esc_falldown"),
    "climbing":       (f"{E}/TTA_2종_월담_따라들어가기/walljump", "csv", "walljump"),
    "tailgating":     (f"{E}/TTA_2종_월담_따라들어가기/tailgate", "csv", "tailgate"),
    "crowding":       (CROWD, "crowd", "crowd"),
}


def video_meta(p):
    cap = cv2.VideoCapture(p)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, fps, w, h


def rows_json(src, cat, vids, level):
    """TTA_인증용: json 의 `events[].timestamp`(초) → 프레임 라벨."""
    lab = load_labels(os.path.dirname(src), categories=(cat,),
                      folders=(os.path.basename(src),))
    out = []
    for p in vids:
        name = os.path.basename(p)
        n, fps, _, _ = video_meta(p)
        key = f"{os.path.basename(src)}/{os.path.splitext(name)[0]}"
        ev = lab.get(key, {}).get("events", {})
        fl = frame_labels(ev, np.arange(n), fps, categories=(cat,))[:, 0]
        out += ([(f"{name}#{i}", int(v)) for i, v in enumerate(fl)] if level == "frame"
                else [(name, int(fl.any()))])
    return out


def rows_csv(src, vids, level):
    """프레임 0/1 CSV 를 그대로 쓴다(fps 왕복 없음)."""
    out = []
    for p in vids:
        name = os.path.basename(p)
        cp = p[:-4] + ".csv"
        if not os.path.exists(cp):
            print(f"  [!] 라벨 없음: {cp}")
            continue
        _, fl = load_frame_csv(cp)
        out += ([(f"{name}#{i}", int(v)) for i, v in enumerate(fl)] if level == "frame"
                else [(name, int(fl.any()))])
    return out


def rows_crowd(vids):
    """군중혼잡: labels.csv 의 (영상, 분) 마다 `frame_idx` 한 장이 판정 단위."""
    lab = list(csv.DictReader(open(f"{CROWD}/labels.csv", encoding="utf-8-sig")))
    clips = {c["clip_id"]: c for c in csv.DictReader(
        open(f"{CROWD}/clips.csv", encoding="utf-8-sig"))}
    have = {os.path.basename(p) for p in vids}
    out = []
    for r in lab:
        v = os.path.basename(clips[r["clip_id"]]["video"])
        if v in have:
            out.append((f"{v}#{r['frame_idx']}", int(r["label"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="wave_npu/specs/tta_cert_12.json")
    ap.add_argument("--pkg", default="wave_npu/tta_package/tta_test")
    ap.add_argument("--limit", type=int, default=0, help="항목당 영상 수 제한(0=전부)")
    ap.add_argument("--link", action="store_true", help="복사 대신 심볼릭 링크(용량 절약)")
    a = ap.parse_args()

    spec = json.load(open(a.spec, encoding="utf-8"))
    print(f"{'항목':16s} {'판정':5s} {'영상':>6s} {'판정대상':>9s} {'이상':>7s} {'정상':>7s} {'해상도':>12s}")
    summary = []
    for it in spec["items"]:
        f, level = it["folder"], it["level"]
        src, kind, cat = SRC[f]
        vdir = os.path.join(src, "videos") if kind == "crowd" else src
        vids = sorted(glob.glob(os.path.join(vdir, "*.mp4")))
        if a.limit:
            vids = vids[:a.limit]
        if not vids:
            print(f"  [!] 영상 없음: {vdir}")
            continue

        dd = os.path.join(a.pkg, f, "dataset")
        os.makedirs(dd, exist_ok=True)
        for p in vids:
            dst = os.path.join(dd, os.path.basename(p))
            if os.path.exists(dst):
                continue
            (os.symlink(os.path.abspath(p), dst) if a.link else shutil.copy2(p, dst))

        rows = (rows_crowd(vids) if kind == "crowd" else
                rows_json(src, cat, vids, level) if kind == "json" else
                rows_csv(src, vids, level))
        pre = next(x["prefix"] for x in spec["items"] if x["folder"] == f)
        gp = os.path.join(a.pkg, f, f"{pre}_Ground_Truth.csv")
        with open(gp, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh); w.writerow(["id", "label"]); w.writerows(rows)
        with open(os.path.join(a.pkg, f, f"{pre}_eval_targets.csv"), "w",
                  encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh); w.writerow(["id"]); w.writerows([[i] for i, _ in rows])

        res = sorted({f"{video_meta(p)[2]}x{video_meta(p)[3]}" for p in vids[:5]})
        pos = sum(v for _, v in rows)
        print(f"{f:16s} {level:5s} {len(vids):6d} {len(rows):9d} {pos:7d} {len(rows)-pos:7d} "
              f"{','.join(res)[:12]:>12s}")
        summary.append((f, len(vids), len(rows), pos))

    print(f"\n  영상 합계 {sum(s[1] for s in summary)}건 / 판정대상 {sum(s[2] for s in summary)}건")
    print(f"  [저장] {a.pkg}/<항목>/{{dataset, Ground_Truth.csv, eval_targets.csv}}")


if __name__ == "__main__":
    main()
