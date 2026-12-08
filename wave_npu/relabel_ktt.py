"""KTT 2종(월담·따라들어가기) 클립의 **프레임 단위 정답을 원본 구간 라벨에서 복원**.

`import_ktt` 는 처음에 "양성 클립 = 전 프레임 1"로 채웠으나 이는 부정확하다.
클립 파일명이 `<stem>_<시작프레임>_<끝프레임>.mp4` 로 **원본 프레임 좌표를 담고** 있고,
원본 폴더에 `<stem>.json` 이 `annotations_frame` / `annotations_class` 로 이벤트 구간을
갖고 있으므로, 둘을 합치면 클립 내 프레임별 정답이 그대로 나온다.

    클립 프레임 i  →  원본 프레임 s0 + round(i * (e0-s0) / n)
    그 원본 프레임이 해당 카테고리 구간 안에 있으면 1

실측: `walljump` 실제 이벤트는 3.5~5.3초인데 클립은 7.4~8.8초라
**양성 클립의 절반 정도만 실제 이벤트**다 → 전 프레임 1은 약 2배 과대 라벨이었다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

import cv2
import numpy as np
from tqdm import tqdm

NAS = "nas192tb/datasets/projects/ktt_Yeonsei/organized_videos"


def load_segments(json_path: str) -> dict:
    """{카테고리: [(시작프레임, 끝프레임), ...]}"""
    d = json.load(open(json_path, encoding="utf-8"))
    if not isinstance(d, dict):
        return {}
    af, ac = d.get("annotations_frame"), d.get("annotations_class")
    if not isinstance(af, dict):
        return {}
    out: dict = {}
    for k, v in af.items():
        if not k.startswith("E"):
            continue
        s = af.get("S" + k[1:])
        if not (isinstance(s, list) and isinstance(v, list) and s and v):
            continue
        cat = "?"
        if isinstance(ac, dict):
            t = ac.get(k)
            if isinstance(t, list) and t:
                cat = t[0]
        lo, hi = sorted((int(s[0]), int(v[0])))
        out.setdefault(cat, []).append((lo, hi))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=NAS)
    ap.add_argument("--dst", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    mf = os.path.join(a.dst, "MANIFEST.csv")
    rows = list(csv.DictReader(open(mf, encoding="utf-8-sig")))
    stats, changed = [], 0

    for r in tqdm(rows, desc="  프레임 라벨 복원", unit="건", ncols=78):
        src = r["src"]
        m = re.match(r"^(.*)_(\d+)_(\d+)$", os.path.basename(src)[:-4])
        if not m:
            print(f"  [!] 파일명 패턴 불일치: {src}")
            continue
        stem, s0, e0 = m.group(1), int(m.group(2)), int(m.group(3))
        ktt = src.split("/export/")[0] if "/export/" in src else os.path.dirname(os.path.dirname(src))
        jp = os.path.join(a.src, ktt, stem + ".json")
        if not os.path.exists(jp):
            print(f"  [!] json 없음: {jp}")
            continue

        seg = load_segments(jp).get(r["item"], [])
        clip = os.path.join(a.dst, r["item"], r["name"] + ".mp4")
        cap = cv2.VideoCapture(clip)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n <= 0:
            continue

        # 클립 프레임 → 원본 프레임 (클립은 s0..e0 구간을 n 프레임으로 담고 있다)
        src_f = s0 + np.arange(n) * max(e0 - s0, 1) / max(n - 1, 1)
        lab = np.zeros(n, bool)
        for lo, hi in seg:
            lab |= (src_f >= lo) & (src_f <= hi)

        old = int(r["event_frames"])
        new = int(lab.sum())
        stats.append({"name": r["name"], "item": r["item"], "is_pos": int(r["is_pos"]),
                      "n": n, "old": old, "new": new, "ratio": new / n})
        if new != old:
            changed += 1
        if not a.dry_run:
            with open(clip[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["clip_frame", r["item"]])
                w.writerows([[i, int(v)] for i, v in enumerate(lab)])
            r["event_frames"] = new
            r["frames_label"] = n
            r["label_src"] = "원본 구간 json"

    # 요약
    print(f"\n  라벨이 바뀐 클립: {changed}/{len(stats)}")
    print(f"  {'항목':10s} {'구분':5s} {'건수':>5s} {'이전 이벤트비율':>14s} {'복원 이벤트비율':>14s}")
    for item in sorted({s["item"] for s in stats}):
        for pos in (1, 0):
            g = [s for s in stats if s["item"] == item and s["is_pos"] == pos]
            if not g:
                continue
            o = sum(s["old"] for s in g) / sum(s["n"] for s in g)
            v = sum(s["new"] for s in g) / sum(s["n"] for s in g)
            print(f"  {item:10s} {'양성' if pos else '음성':5s} {len(g):5d} "
                  f"{o:14.3f} {v:14.3f}")
    # 복원 후에도 이벤트 프레임이 0인 '양성' 클립 = 라벨 불일치 후보
    bad = [s for s in stats if s["is_pos"] and s["new"] == 0]
    if bad:
        print(f"\n  [!] 양성인데 복원 이벤트 프레임 0 : {len(bad)}건 "
              f"→ {', '.join(s['name'] for s in bad[:8])}")
    leak = [s for s in stats if not s["is_pos"] and s["new"] > 0]
    if leak:
        print(f"  [!] 음성인데 이벤트 프레임 있음 : {len(leak)}건 "
              f"→ {', '.join(s['name'] for s in leak[:8])}")

    if not a.dry_run:
        cols = list(rows[0].keys())
        if "label_src" not in cols:
            cols.append("label_src")
        with open(mf, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows([{c: r.get(c, "") for c in cols} for r in rows])
        print(f"\n  [갱신] {mf}")


if __name__ == "__main__":
    main()
