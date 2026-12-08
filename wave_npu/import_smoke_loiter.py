"""흡연(T7)·배회(T5) 원천 → 짧은 평가 클립 데이터셋.

원천
  흡연: PoC_benchmark `PIA_Smoking_balanced` — 영상 50개(3분~1시간), 프레임 CSV(`frame,smoking`)
        + json(`clips[].timestamp` = [시작프레임, 끝프레임]). 흡연 이벤트 1,055건(중앙 5.4초).
  배회: 200TB `KISA/Previous/RGB_IR/Loitering` — 영상 30개(3.8~8.3분), KISA2016 xml
        (`Alarm.StartTime` + `AlarmDuration`, 영상당 1건, 중앙 64초).

하는 일
  1. 이벤트 중심으로 **짧은 클립**(기본 6초)을 컷 — 양성
  2. 이벤트에서 충분히 떨어진 구간에서 같은 길이로 컷 — 음성
  3. ffmpeg 720p 재인코딩(원본 1080p/1280x1024 → 용량 축소)
  4. 기존 데이터셋과 같은 구조: `<항목>/<이름>.mp4` + `.csv`(프레임 0/1) + `MANIFEST.csv`

라벨은 **원천 라벨에서 그대로 잘라온다**(가정 없음):
  흡연 = 프레임 CSV 를 윈도 구간만 슬라이스 / 배회 = 알람 구간과 윈도의 교집합.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import collections
import random
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

SMOKE = "nas/192tb_poc_benchmark/PIA_Smoking_balanced/dataset/PIA_balanced_v1_smoke"
LOITER = "nas/200tb_data/KISA/Previous/RGB_IR/Loitering"


def _sec(t: str) -> float:
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


# ------------------------------------------------------------------ 원천 파싱
def smoke_sources(root: str, min_ev: float, max_ev: float):
    """[{video, fps, nframes, events:[(s,e)프레임], lab: np.ndarray}] — 프레임 CSV 를 정답으로."""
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
        ev = []
        for v in (d.get("clips") or {}).values():
            t = v.get("timestamp")
            if not t or len(t) != 2:
                continue
            s, e = int(min(t)), int(max(t))
            if min_ev <= (e - s) / fps <= max_ev:
                ev.append((s, e))
        if ev:
            out.append({"video": mp4, "fps": fps, "n": len(lab), "events": sorted(ev), "lab": lab})
    return out


def loiter_sources(root: str):
    out = []
    for xp in sorted(glob.glob(f"{root}/*.xml")):
        mp4 = xp[:-4] + ".mp4"
        if not os.path.exists(mp4):
            continue
        r = ET.parse(xp).getroot()
        c = cv2.VideoCapture(mp4)
        fps, n = c.get(cv2.CAP_PROP_FPS) or 30, int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        c.release()
        lab = np.zeros(n, bool)
        ev = []
        for a in r.findall(".//Alarm"):
            st, du = a.findtext("StartTime"), a.findtext("AlarmDuration")
            if not st or not du:
                continue
            s = int(_sec(st) * fps)
            e = min(n - 1, int((_sec(st) + _sec(du)) * fps))
            if e > s:
                ev.append((s, e))
                lab[s:e + 1] = True
        if ev:
            out.append({"video": mp4, "fps": fps, "n": n, "events": ev, "lab": lab})
    return out


# ------------------------------------------------------------------ 윈도 선정
def pick_windows(srcs, n_pos, n_neg, win_s, gap_s, max_per_video, seed=42):
    """이벤트 중심 양성 + 이벤트에서 gap 이상 떨어진 음성 윈도를 고른다."""
    rng = random.Random(seed)
    pos, neg = [], []
    for s in srcs:
        fps, n, W = s["fps"], s["n"], int(round(win_s * s["fps"]))
        gap = int(round(gap_s * fps))
        got = 0
        for (a, b) in s["events"]:
            if got >= max_per_video:
                break
            # 이벤트가 윈도보다 길면 그 안에서 여러 윈도를 고르게 뽑는다
            # (배회는 알람이 영상당 1건·중앙 64초라 이 경로가 아니면 양성이 부족하다)
            starts = []
            if b - a > W * 1.5:
                k = min(max_per_video - got, int((b - a) // W))
                for j in range(k):
                    starts.append(a + int(j * (b - a - W) / max(k - 1, 1)))
            else:
                starts.append((a + b) // 2 - W // 2)      # 짧으면 이벤트 중앙에 건다
            for st in starts:
                if got >= max_per_video:
                    break
                st = max(0, min(n - W, st))
                seg = s["lab"][st:st + W]
                if not seg.any() or any(abs(st - q["start"]) < W // 2 for q in pos
                                        if q["video"] == s["video"]):
                    continue
                pos.append({**{k: s[k] for k in ("video", "fps")}, "start": st, "W": W,
                            "lab": seg.copy(), "is_pos": 1})
                got += 1
        # 음성: 이벤트 ±gap 을 피한 구간에서 균등 후보 → 무작위 추출
        blocked = np.zeros(n, bool)
        for (a, b) in s["events"]:
            blocked[max(0, a - gap):min(n, b + gap + 1)] = True
        cand = [st for st in range(0, n - W, W)
                if not blocked[st:st + W].any() and not s["lab"][st:st + W].any()]
        rng.shuffle(cand)
        for st in cand[:max_per_video]:
            neg.append({**{k: s[k] for k in ("video", "fps")}, "start": st, "W": W,
                        "lab": np.zeros(W, bool), "is_pos": 0})
    rng.shuffle(pos); rng.shuffle(neg)
    return pos[:n_pos], neg[:n_neg]


def cut(job) -> bool:
    ff, src, dst, ss, dur, height, crf = job
    cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", src, "-t", f"{dur:.3f}",
           "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", dst]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="eval/datasets/TTA_2종_흡연_배회")
    ap.add_argument("--win", type=float, default=6.0, help="클립 길이(초)")
    ap.add_argument("--gap", type=float, default=5.0, help="음성이 이벤트에서 떨어질 최소 간격(초)")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--max-per-video", type=int, default=3, help="영상당 최대 클립(다양성 확보)")
    ap.add_argument("--min-ev", type=float, default=2.0, help="흡연: 채택할 이벤트 최소 길이")
    ap.add_argument("--max-ev", type=float, default=15.0)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--closeup", default=None,
                    help="흡연 양성을 근접도 CSV(pick_closeup 산출) 상위로 선별. "
                         "영상당 --max-per-video 상한을 지켜 카메라 쏠림을 막는다")
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    print("[원천 파싱]")
    sm = smoke_sources(SMOKE, a.min_ev, a.max_ev)
    lo = loiter_sources(LOITER)
    print(f"  흡연 영상 {len(sm)}개 · 유효 이벤트 {sum(len(s['events']) for s in sm)}건")
    print(f"  배회 영상 {len(lo)}개 · 알람 {sum(len(s['events']) for s in lo)}건")

    close = None
    if a.closeup and os.path.exists(a.closeup):
        close = [dict(r) for r in csv.DictReader(open(a.closeup, encoding="utf-8-sig"))]
        for r in close:
            r["person_area"] = float(r["person_area"])
        close.sort(key=lambda r: -r["person_area"])
        print(f"  근접도 CSV {len(close)}건 로드 → 흡연 양성은 근접 상위로 선별")

    plan, rows = [], []
    for item, srcs, mpv in (("smoking", sm, a.max_per_video), ("loitering", lo, 4)):
        pos, neg = pick_windows(srcs, a.n_pos, a.n_neg, a.win, a.gap, mpv)
        if item == "smoking" and close:
            by = {s["video"]: s for s in srcs}
            seen, sel = collections.Counter(), []
            for r in close:
                v = r["video"]
                if v not in by or r["person_area"] <= 0 or seen[v] >= mpv:
                    continue
                s_, W = by[v], int(r["W"])
                st = int(r["start"])
                seg = s_["lab"][st:st + W]
                if not seg.any():
                    continue
                sel.append({"video": v, "fps": s_["fps"], "start": st, "W": W,
                            "lab": seg.copy(), "is_pos": 1, "area": r["person_area"]})
                seen[v] += 1
                if len(sel) >= a.n_pos:
                    break
            if len(sel) >= a.n_pos:
                pos = sel
                print(f"    근접 선별: 면적비 {sel[0]['area']:.4f}~{sel[-1]['area']:.4f}, "
                      f"영상 {len(seen)}개")
            else:
                print(f"    [!] 근접 후보 {len(sel)} < {a.n_pos} — 기존 선별 유지")
        print(f"  {item}: 양성 {len(pos)}/{a.n_pos}  음성 {len(neg)}/{a.n_neg}"
              + ("   [!] 부족" if len(pos) < a.n_pos or len(neg) < a.n_neg else ""))
        os.makedirs(os.path.join(a.dst, item), exist_ok=True)
        for tag, group in (("pos", pos), ("neg", neg)):
            for i, w in enumerate(group, 1):
                name = f"{item}_{tag}_{i}"
                dst = os.path.join(a.dst, item, name + ".mp4")
                plan.append((ff, w["video"], dst, w["start"] / w["fps"], w["W"] / w["fps"],
                             a.height, a.crf))
                rows.append({"item": item, "name": name, "subtype": tag, "is_pos": w["is_pos"],
                             "event_col": item, "src": w["video"],
                             "src_start_frame": w["start"], "src_fps": round(w["fps"], 3),
                             "_lab": w["lab"]})

    print(f"\n[컷 + 재인코딩] {len(plan)}건 → {a.win}초, 세로 {a.height}px")
    ok = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for r in tqdm(ex.map(cut, plan), total=len(plan), desc="  ffmpeg", unit="건", ncols=78):
            ok += bool(r)
    print(f"  성공 {ok}/{len(plan)}")

    keep = []
    for row, job in zip(rows, plan):
        dst = job[2]
        if not os.path.exists(dst) or os.path.getsize(dst) == 0:
            continue
        c = cv2.VideoCapture(dst)
        n, fps, w, h = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), c.get(5), int(c.get(3)), int(c.get(4))
        c.release()
        src_lab = row.pop("_lab")
        # 원천 라벨을 클립 프레임 수에 맞춰 리샘플 (재인코딩으로 프레임 수가 달라질 수 있다)
        idx = np.clip((np.arange(n) * len(src_lab) / max(n, 1)).astype(int), 0, len(src_lab) - 1)
        lab = src_lab[idx]
        with open(dst[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f); wr.writerow(["clip_frame", row["item"]])
            wr.writerows([[i, int(v)] for i, v in enumerate(lab)])
        row.update({"fps": round(fps, 2), "width": w, "height": h, "frames_video": n,
                    "frames_label": n, "event_frames": int(lab.sum()),
                    "out_mb": round(os.path.getsize(dst) / 1e6, 3),
                    "label_src": "원천 프레임CSV" if row["item"] == "smoking" else "KISA xml 알람구간"})
        row["src"] = os.path.relpath(row["src"], start=".")
        keep.append(row)

    cols = ["item", "name", "subtype", "is_pos", "event_col", "fps", "width", "height",
            "frames_video", "frames_label", "event_frames", "out_mb",
            "src", "src_start_frame", "src_fps", "label_src"]
    with open(os.path.join(a.dst, "MANIFEST.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=cols); w_.writeheader()
        w_.writerows([{c: r.get(c, "") for c in cols} for r in keep])

    print(f"\n[완료] {a.dst}  총 {len(keep)}건")
    print(f"  {'항목':11s} {'건수':>5s} {'양성':>5s} {'음성':>5s} {'이벤트비율(양성)':>16s} {'용량MB':>8s}")
    for item in ("smoking", "loitering"):
        g = [r for r in keep if r["item"] == item]
        if not g:
            continue
        p = [r for r in g if r["is_pos"]]
        ratio = sum(r["event_frames"] for r in p) / max(sum(r["frames_video"] for r in p), 1)
        print(f"  {item:11s} {len(g):5d} {len(p):5d} {len(g) - len(p):5d} {ratio:16.3f} "
              f"{sum(r['out_mb'] for r in g):8.1f}")


if __name__ == "__main__":
    main()
