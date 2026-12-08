"""군중혼잡(T8) 평가셋 재구축 — **라벨 프레임 정렬** + 중복 없는 100건.

## 왜 재구축하나
원본 `TTA_dataset_fps1` 의 라벨은 **분(minute) 단위**이고, 그 `count` 는 그 분의
**첫 프레임(frame_idx = 60·minute) 한 장**에서 잰 값이다. 1차 구성은 그 분 안의 *임의* 6초 창을
잘라서, 라벨 프레임에서 멀수록 화면과 GT 가 어긋났다(승강장은 열차 도착으로 분 내 인원 급변).
실측: 라벨 프레임과의 거리 0~10초 F1 100.0 / 46~60초 F1 75.0, 상관 0.956 → 0.431.

## 이번 구성 규칙
  · **창 시작 = 60·minute** (라벨을 잰 바로 그 프레임부터) — 라벨과 화면이 일치한다
  · **(영상, 분) 조합마다 창 1개** — 같은 창이 두 번 나오지 않는다
  · 양성 40 / 음성 60, 영상당 상한을 둬 카메라 쏠림 방지
  · GT 는 원본 라벨 그대로(count ≥ 30). **모델을 쓰지 않는다** — 메타데이터만으로 창 위치를 고른다
"""
from __future__ import annotations

import argparse
import csv
import collections
import io
import os
import random
import subprocess
import zipfile

import cv2
import numpy as np
from tqdm import tqdm

ZIP = "nas192tb/TTA/중앙로_혼잡라벨_fps1/TTA_dataset_fps1.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--work", default="wave_npu/cache/_crowd_src")
    ap.add_argument("--dst", default="eval/datasets/TTA_1종_군중혼잡")
    ap.add_argument("--sec", type=float, default=6.0, help="클립 길이(초). fps1 이라 프레임 수와 같다")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--max-per-video", type=int, default=3)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    if not os.path.exists(os.path.join(a.work, "TTA_dataset_fps1", "clips.csv")):
        print(f"[전개] {a.zip} → {a.work}")
        os.makedirs(a.work, exist_ok=True)
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(a.work)
    root = os.path.join(a.work, "TTA_dataset_fps1")

    clips = {c["clip_id"]: c for c in csv.DictReader(
        open(f"{root}/clips.csv", encoding="utf-8-sig"))}
    labels = list(csv.DictReader(open(f"{root}/labels.csv", encoding="utf-8-sig")))

    # (영상, 분) 후보. 창 시작 = 60·minute, 길이 sec. 영상 끝을 넘는 분은 제외.
    cand = []
    for r in labels:
        cid = r["clip_id"]
        c = clips.get(cid)
        if not c:
            continue
        mp4 = os.path.join(root, c["video"])
        if not os.path.exists(mp4):
            continue
        m = int(r["minute"])
        start = 60 * m                                  # fps=1 → 초 = 프레임
        if start + a.sec > int(c["frames"]):
            continue
        cand.append({"clip_id": cid, "video": mp4, "minute": m, "start": start,
                     "is_pos": int(r["label"]), "count": float(r["count"]),
                     "camera": c["camera"], "clip_class": c["clip_class"]})

    pos = [x for x in cand if x["is_pos"]]
    neg = [x for x in cand if not x["is_pos"]]
    print(f"[후보] (영상,분) 조합 {len(cand)}개 — 양성 {len(pos)} / 음성 {len(neg)}")

    rng = random.Random(42)

    def pick(pool, want, cap):
        """카메라·영상 쏠림을 막으며 want 개 선별. 부족하면 상한을 올려 채운다."""
        rng.shuffle(pool)
        sel, per = [], collections.Counter()
        for lim in (cap, cap + 2, cap + 5, 999):
            for x in pool:
                if x in sel:
                    continue
                if per[x["clip_id"]] < lim:
                    sel.append(x); per[x["clip_id"]] += 1
                if len(sel) >= want:
                    return sel
        return sel

    pos = pick(pos, a.n_pos, a.max_per_video)
    neg = pick(neg, a.n_neg, a.max_per_video)
    print(f"[선별] 양성 {len(pos)}/{a.n_pos}  음성 {len(neg)}/{a.n_neg}  "
          f"(영상 {len({x['clip_id'] for x in pos + neg})}개, 카메라 "
          f"{len({x['camera'] for x in pos + neg})}종)")
    dup = len(pos + neg) - len({(x["clip_id"], x["start"]) for x in pos + neg})
    print(f"  중복 (영상,시작) : {dup}건")

    d = os.path.join(a.dst, "crowd")
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))

    jobs, rows = [], []
    for tag, group in (("pos", pos), ("neg", neg)):
        for i, x in enumerate(group, 1):
            name = f"crowd_{tag}_{i}"
            dst = os.path.join(d, name + ".mp4")
            jobs.append((ff, x["video"], dst, float(x["start"]), a.sec, a.height, a.crf))
            rows.append({"item": "crowd", "name": name, "subtype": tag, "is_pos": x["is_pos"],
                         "event_col": "crowd", "src": os.path.basename(x["video"]),
                         "src_clip_id": x["clip_id"], "src_minute": x["minute"],
                         "src_start_frame": x["start"], "src_fps": 1.0,
                         "label_count": x["count"], "camera": x["camera"],
                         "clip_class": x["clip_class"]})

    from concurrent.futures import ThreadPoolExecutor

    def cut(j):
        ff_, src, dst, ss, dur, h, crf = j
        return subprocess.run(
            [ff_, "-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", src, "-t", f"{dur:.3f}",
             "-vf", f"scale=-2:{h}", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", dst],
            capture_output=True).returncode == 0

    print(f"\n[컷] {len(jobs)}건 → 시작=60·minute, {a.sec}초, 세로 {a.height}px")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        ok = sum(bool(r) for r in tqdm(ex.map(cut, jobs), total=len(jobs),
                                       desc="  ffmpeg", unit="건", ncols=78))
    print(f"  성공 {ok}/{len(jobs)}")

    keep = []
    for row, j in zip(rows, jobs):
        dst = j[2]
        if not os.path.exists(dst) or os.path.getsize(dst) == 0:
            continue
        cap = cv2.VideoCapture(dst)
        n, fps, w, h = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(5), int(cap.get(3)), int(cap.get(4))
        cap.release()
        with open(dst[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f); wr.writerow(["clip_frame", "crowd"])
            wr.writerows([[i, row["is_pos"]] for i in range(n)])
        row.update({"fps": round(fps, 2), "width": w, "height": h, "frames_video": n,
                    "frames_label": n, "event_frames": n if row["is_pos"] else 0,
                    "out_mb": round(os.path.getsize(dst) / 1e6, 3),
                    "label_src": "중앙로 혼잡라벨(분 단위) · 창 시작=60·minute 정렬"})
        keep.append(row)

    cols = ["item", "name", "subtype", "is_pos", "event_col", "fps", "width", "height",
            "frames_video", "frames_label", "event_frames", "out_mb", "src", "src_clip_id",
            "src_minute", "src_start_frame", "src_fps", "label_count", "camera",
            "clip_class", "label_src"]
    with open(os.path.join(a.dst, "MANIFEST.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=cols); w_.writeheader()
        w_.writerows([{c: r.get(c, "") for c in cols} for r in keep])

    p = [r for r in keep if r["is_pos"]]
    print(f"\n[완료] {a.dst}  {len(keep)}건 (양성 {len(p)} / 음성 {len(keep) - len(p)})  "
          f"{sum(r['out_mb'] for r in keep):.0f} MB")
    print(f"  카메라 {len({r['camera'] for r in keep})}종 · 원본 {len({r['src'] for r in keep})}개 · "
          f"고유 (영상,시작) {len({(r['src'], r['src_start_frame']) for r in keep})}개")
    lc = [float(r["label_count"]) for r in keep]
    print(f"  라벨 count — 양성 {min(float(r['label_count']) for r in p):.1f}~"
          f"{max(float(r['label_count']) for r in p):.1f} / "
          f"음성 최대 {max(float(r['label_count']) for r in keep if not r['is_pos']):.1f}")


if __name__ == "__main__":
    main()
