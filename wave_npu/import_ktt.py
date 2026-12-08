"""KTT(연세) walljump·tailgate 원천 → TTA 평가용 클립 데이터셋으로 반입.

원천(NAS 192TB `datasets/projects/ktt_Yeonsei/organized_videos`)은
  · 폴더명이 곧 라벨: `export/walljump` (양성) / `export/not_walljump` (음성)
  · 클립 길이가 제각각(0.3~150초), 해상도 **2592×1944 / 15fps**, 클립당 10~90 MB
  · 잘린 클립에는 짝 라벨 파일이 없다(원본 장시간 영상 기준 구간 json 은 따로 있음)

여기서 하는 일:
  1. 후보 스캔 → **짧은 것 우선**으로 항목당 100건 선별 (양성 40 : 음성 60)
  2. ffmpeg 재인코딩 — 720p(기본)로 축소해 용량을 줄인다. 원본 5.0 MP → 0.7 MP
  3. 기존 `TTA_3종_엘쓰_에쓰_엘폭` 과 **같은 구조**로 저장
     `<항목>/<이름>.mp4` + `<항목>/<이름>.csv`(프레임 0/1) + `MANIFEST.csv`

라벨 규칙(중요): 잘린 클립에 프레임 단위 정답이 없으므로 **클립 단위 라벨을 전 프레임에
전개**한다 — 양성 클립은 전 구간 1, 음성 클립은 전 구간 0. 양성 클립이 이벤트 구간을
중심으로 잘려 있다는 전제이며, `tta_dataset` 의 helmet 추가양성과 같은 관행이다.
→ **프레임 레벨 지표는 이 항목에서 참고치로만 읽어야 한다**(클립 판정이 시험 기준).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
from tqdm import tqdm

NAS = "nas192tb/datasets/projects/ktt_Yeonsei/organized_videos"

SOURCES = {
    "walljump": {
        "pos": ["ktt_7th/export/walljump", "ktt_6th/export/walljump",
                "ktt_14th_clip_parsed/walljump", "ktt_9th/walljump", "ktt_10th/walljump",
                "ktt_11st_afternoon/export/walljump", "ktt_13th/export/walljump",
                "ktt_concat_videos/walljump", "ktt_8th_only_event/export/walljump"],
        "neg": ["ktt_5th/export/not_walljump", "ktt_6th/export/not_walljump",
                "ktt_7th/export/not_walljump"],
    },
    "tailgate": {
        "pos": ["ktt_7th/export/tailgate", "ktt_6th/export/tailgate",
                "ktt_8th/export/tailgate", "ktt_5th/export/tailgate",
                "ktt_14th_clip_parsed/tailgate", "ktt_concat_videos/tailgate"],
        "neg": ["ktt_5th/export/not_tailgate", "ktt_7th/export/not_tailgate",
                "ktt_6th/export/not_tailgate"],
    },
}


def probe(p: str):
    try:
        c = cv2.VideoCapture(p)
        fps, n, w, h = c.get(cv2.CAP_PROP_FPS), c.get(7), int(c.get(3)), int(c.get(4))
        c.release()
    except Exception:
        return None
    if not fps or fps <= 0 or n <= 0 or w <= 0:
        return None
    return {"path": p, "dur": n / fps, "fps": fps, "w": w, "h": h, "frames": int(n),
            "mb": os.path.getsize(p) / 1e6}


def scan(src_root: str, dirs, workers: int, min_s: float, max_s: float, tag: str):
    import glob
    files = []
    for d in dirs:
        files += [(d, p) for p in sorted(glob.glob(os.path.join(src_root, d, "*.mp4")))]
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for (d, p), info in zip(files, tqdm(ex.map(lambda t: probe(t[1]), files),
                                            total=len(files), desc=f"  스캔 {tag:18s}",
                                            unit="개", ncols=78)):
            if info and min_s <= info["dur"] <= max_s:
                info["src"] = d
                rows.append(info)
    rows.sort(key=lambda r: r["dur"])                 # 짧은 것 우선
    return rows


def encode(job) -> bool:
    """ffmpeg 재인코딩: 높이를 target 으로 축소(짝수 보정), h264 CRF, 오디오 제거."""
    ff, src, dst, height, crf = job
    cmd = [ff, "-y", "-loglevel", "error", "-i", src,
           "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", dst]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=NAS)
    ap.add_argument("--dst", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--height", type=int, default=720, help="재인코딩 세로 해상도(720/1080)")
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--min-sec", type=float, default=2.0)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--scan-workers", type=int, default=32)
    ap.add_argument("--enc-workers", type=int, default=12)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    plan, rows = [], []
    for cat, g in SOURCES.items():
        print(f"\n=== {cat} ===")
        picked = {}
        for pol, want in (("pos", a.n_pos), ("neg", a.n_neg)):
            cand = scan(a.src, g[pol], a.scan_workers, a.min_sec, a.max_sec, f"{cat}/{pol}")
            sel = cand[:want]
            picked[pol] = sel
            if len(sel) < want:
                print(f"  [!] {cat}/{pol}: 후보 {len(cand)} < 요구 {want} — 있는 만큼만 사용")
            if sel:
                print(f"  {pol}: {len(sel)}건 선별  길이 {sel[0]['dur']:.1f}~{sel[-1]['dur']:.1f}s  "
                      f"원본 {sum(r['mb'] for r in sel) / 1024:.2f} GB")
        for pol, pref in (("pos", f"{cat}_pos"), ("neg", f"{cat}_neg")):
            for i, r in enumerate(picked[pol], 1):
                name = f"{pref}_{i}"
                plan.append((ff, r["path"], os.path.join(a.dst, cat, name + ".mp4"),
                             a.height, a.crf))
                rows.append({"item": cat, "name": name, "subtype": pol, "is_pos": int(pol == "pos"),
                             "src": os.path.relpath(r["path"], a.src),
                             "src_fps": round(r["fps"], 3), "src_wh": f"{r['w']}x{r['h']}",
                             "src_dur": round(r["dur"], 2), "src_mb": round(r["mb"], 1)})

    if a.plan_only:
        print(f"\n[plan-only] 총 {len(plan)}건")
        return

    for cat in SOURCES:
        os.makedirs(os.path.join(a.dst, cat), exist_ok=True)
    print(f"\n[인코딩] {len(plan)}건 → 세로 {a.height}px, CRF {a.crf}, 오디오 제거")
    ok = 0
    with ThreadPoolExecutor(max_workers=a.enc_workers) as ex:
        for r in tqdm(ex.map(encode, plan), total=len(plan), desc="  ffmpeg", unit="건", ncols=78):
            ok += bool(r)
    print(f"  성공 {ok}/{len(plan)}")

    # 프레임 라벨 CSV + MANIFEST
    keep = []
    for row, job in zip(rows, plan):
        dst = job[2]
        if not os.path.exists(dst) or os.path.getsize(dst) == 0:
            print(f"  [!] 인코딩 실패 제외: {row['name']}")
            continue
        c = cv2.VideoCapture(dst)
        fps, n, w, h = c.get(cv2.CAP_PROP_FPS), int(c.get(7)), int(c.get(3)), int(c.get(4))
        c.release()
        with open(dst[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["clip_frame", row["item"]])
            for i in range(n):
                wr.writerow([i, row["is_pos"]])
        row.update({"event_col": row["item"], "fps": round(fps, 3), "width": w, "height": h,
                    "frames_video": n, "frames_label": n,
                    "event_frames": n if row["is_pos"] else 0,
                    "out_mb": round(os.path.getsize(dst) / 1e6, 2)})
        keep.append(row)

    cols = ["item", "name", "subtype", "is_pos", "event_col", "fps", "width", "height",
            "frames_video", "frames_label", "event_frames", "out_mb",
            "src", "src_fps", "src_wh", "src_dur", "src_mb"]
    with open(os.path.join(a.dst, "MANIFEST.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=cols)
        w_.writeheader(); w_.writerows(keep)

    print(f"\n[완료] {a.dst}  총 {len(keep)}건")
    print(f"  {'항목':12s} {'건수':>5s} {'양성':>5s} {'음성':>5s} {'원본GB':>8s} {'변환GB':>8s}")
    for cat in SOURCES:
        r = [x for x in keep if x["item"] == cat]
        if not r:
            continue
        print(f"  {cat:12s} {len(r):5d} {sum(x['is_pos'] for x in r):5d} "
              f"{sum(1 - x['is_pos'] for x in r):5d} "
              f"{sum(x['src_mb'] for x in r) / 1024:8.2f} {sum(x['out_mb'] for x in r) / 1024:8.2f}")


if __name__ == "__main__":
    main()
