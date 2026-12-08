"""TC1~TC4 평가셋 증강 — 정상 클립 50건을 더해 항목당 100건을 맞춘다.

배경: TC1~TC4 는 AX 과제 테스트셋을 그대로 쓰고 있어 **이벤트 영상 50건뿐**이다.
합의서는 항목당 100건(정상·이상·하드네거티브 포함)을 요구한다.

정상 클립 두 종류를 조합한다.
  ① 자기 음성(하드네거티브)  같은 영상의 **이벤트 밖 최장 구간**을 잘라낸다.
     같은 카메라·같은 장면이라 가장 어려운 음성이다. 합의서의 '하드네거티브' 에 해당.
  ② 교차 음성              그 이벤트가 **전혀 없는 다른 영상**에서 같은 길이를 잘라낸다.

①만으로 채우고 싶지만 화재·연기는 이벤트가 영상의 90% 를 덮어(최장 정상구간 중앙 1.27s /
0.85s) 3초를 못 만든다. 그래서 ① 을 최대한 쓰고 모자란 만큼 ② 로 채운다.
카테고리별 가용량: 쓰러짐 50/0, 침입 44/6, 화재 5/45, 연기 2/48 (①/②).

★ 원본 50건은 **자르지 않고 통째로** 넣는다(사용자 지시). 따라서 ① 로 잘라낸 구간의
프레임은 원본에도 들어 있어 **프레임 레벨에서 두 번 센다** — 그만큼 그 구간의 오탐이
두 배로 반영되므로 지표가 느슨해지는 방향이 아니라 엄격해지는 방향이다. 건수는 MANIFEST 에 남긴다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess

import cv2
import numpy as np
from tqdm import tqdm

SRC = "eval/datasets/TTA_인증용"
ITEMS = [("TC1_AX", "falldown"), ("TC2_AX", "fire"),
         ("TC3_AX", "smoke"), ("TC4_AX", "intrusion")]
FOLDERS = ("falldown", "fire", "smoke", "intrusion")


def meta(p):
    c = cv2.VideoCapture(p)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = c.get(cv2.CAP_PROP_FPS) or 24.0
    w = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    c.release()
    return n, fps, w, h


def events_of(jp, cat, dur):
    d = json.load(open(jp, encoding="utf-8"))
    ev = []
    for e in d.get("events", []):
        if e["category"] == cat:
            t0, t1 = sorted((float(e["timestamp"][0]), float(e["timestamp"][1])))
            ev.append((max(t0, 0.0), min(t1, dur)))
    return sorted(ev)


def gaps_of(ev, dur):
    """이벤트 밖 구간들 (초)."""
    out, prev = [], 0.0
    for t0, t1 in ev:
        if t0 - prev > 0:
            out.append((prev, t0))
        prev = max(prev, t1)
    if dur - prev > 0:
        out.append((prev, dur))
    return out


def cut(ff, src, dst, t0, sec, crf=20):
    """ffmpeg 로 [t0, t0+sec) 구간을 잘라 재인코딩(정확한 프레임 경계를 위해 -ss 를 입력 뒤에)."""
    cmd = [ff, "-y", "-loglevel", "error", "-i", src, "-ss", f"{t0:.3f}",
           "-t", f"{sec:.3f}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", dst]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="eval/datasets/TTA_4종_AX")
    ap.add_argument("--n-neg", type=int, default=50)
    ap.add_argument("--min-sec", type=float, default=3.0, help="자기 음성 최소 길이")
    ap.add_argument("--clip-sec", type=float, default=5.0, help="교차 음성 클립 길이")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    # 전체 라벨을 한 번 읽어 (폴더, 이름) → 카테고리 집합
    lab = {}
    for f in FOLDERS:
        for jp in sorted(glob.glob(f"{SRC}/{f}/*.json")):
            n = os.path.basename(jp)[:-5]
            d = json.load(open(jp, encoding="utf-8"))
            lab[(f, n)] = {e["category"] for e in d.get("events", [])}

    for item, cat in ITEMS:
        out = os.path.join(a.dst, item)
        os.makedirs(out, exist_ok=True)
        rows = []
        vids = sorted(glob.glob(f"{SRC}/{cat}/*.mp4"))
        print(f"\n=== {item} ({cat}) — 이벤트 영상 {len(vids)}건 + 정상 {a.n_neg}건")

        # ── 이벤트 클립: 원본 그대로 (자르지 않는다)
        for i, p in enumerate(tqdm(vids, desc="  이벤트(원본)", unit="건", ncols=78), 1):
            name = f"{cat}_pos_{i}"
            shutil.copy2(p, os.path.join(out, name + ".mp4"))
            n, fps, w, h = meta(p)
            ev = events_of(p[:-4] + ".json", cat, n / fps)
            t = np.arange(n) / fps
            fl = np.zeros(n, bool)
            for t0, t1 in ev:
                fl |= (t >= t0) & (t <= t1)
            write_csv(os.path.join(out, name + ".csv"), cat, fl)
            rows.append(dict(item=item, name=name, kind="event", is_pos=1,
                             frames=n, event_frames=int(fl.sum()), fps=round(fps, 3),
                             wh=f"{w}x{h}", src=f"{cat}/{os.path.basename(p)}",
                             span="전체(원본 무편집)", neg_type=""))

        # ── 자기 음성(하드네거티브): 같은 영상의 이벤트 밖 최장 구간
        cands = []
        for p in vids:
            n, fps, w, h = meta(p)
            dur = n / fps
            g = gaps_of(events_of(p[:-4] + ".json", cat, dur), dur)
            if not g:
                continue
            t0, t1 = max(g, key=lambda x: x[1] - x[0])
            if t1 - t0 >= a.min_sec:
                cands.append((p, t0, min(t1 - t0, a.clip_sec)))
        n_self = min(len(cands), a.n_neg)

        # ── 교차 음성: 그 이벤트가 전혀 없는 영상
        rng = np.random.RandomState(a.seed)
        pool = sorted(f"{SRC}/{f}/{n}.mp4" for (f, n) in lab if cat not in lab[(f, n)])
        need = a.n_neg - n_self
        cross = list(rng.choice(pool, min(need, len(pool)), replace=False)) if need > 0 else []

        k = 0
        for p, t0, sec in tqdm(cands[:n_self], desc="  정상(하드네거)", unit="건", ncols=78):
            k += 1
            name = f"{cat}_neg_{k}"
            dst = os.path.join(out, name + ".mp4")
            if not cut(ff, p, dst, t0, sec):
                k -= 1; continue
            n, fps, w, h = meta(dst)
            write_csv(os.path.join(out, name + ".csv"), cat, np.zeros(max(n, 1), bool))
            rows.append(dict(item=item, name=name, kind="normal", is_pos=0,
                             frames=n, event_frames=0, fps=round(fps, 3), wh=f"{w}x{h}",
                             src=f"{cat}/{os.path.basename(p)}",
                             span=f"{t0:.2f}~{t0+sec:.2f}s (이벤트 밖)",
                             neg_type="하드네거티브(동일 영상)"))
        for p in tqdm(cross, desc="  정상(교차)", unit="건", ncols=78):
            k += 1
            name = f"{cat}_neg_{k}"
            dst = os.path.join(out, name + ".mp4")
            n0, fps0, _, _ = meta(p)
            t0 = max((n0 / fps0 - a.clip_sec) / 2, 0.0)
            if not cut(ff, p, dst, t0, a.clip_sec):
                k -= 1; continue
            n, fps, w, h = meta(dst)
            write_csv(os.path.join(out, name + ".csv"), cat, np.zeros(max(n, 1), bool))
            rows.append(dict(item=item, name=name, kind="normal", is_pos=0,
                             frames=n, event_frames=0, fps=round(fps, 3), wh=f"{w}x{h}",
                             src="/".join(p.split("/")[-2:]),
                             span=f"{t0:.2f}~{t0+a.clip_sec:.2f}s",
                             neg_type=f"교차 음성({cat} 이벤트 없는 영상)"))

        mfp = os.path.join(a.dst, item, "MANIFEST.csv")
        with open(mfp, "w", encoding="utf-8-sig", newline="") as f:
            w_ = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_.writeheader(); w_.writerows(rows)
        npos = sum(r["is_pos"] for r in rows)
        hard = sum(1 for r in rows if "하드" in r["neg_type"])
        print(f"  → {len(rows)}건 (이벤트 {npos} / 정상 {len(rows)-npos}"
              f" = 하드네거 {hard} + 교차 {len(rows)-npos-hard})")
        print(f"  [저장] {mfp}")


def write_csv(path, col, fl):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_frame", col])
        w.writerows([[i, int(v)] for i, v in enumerate(fl)])


if __name__ == "__main__":
    main()
