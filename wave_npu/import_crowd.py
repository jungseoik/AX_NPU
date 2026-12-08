"""군중 혼잡(T8) 데이터셋 반입 — 중앙로 혼잡라벨 fps1.

원천: NAS192TB `TTA/중앙로_혼잡라벨_fps1/TTA_dataset_fps1.zip` (9.2 GB)
  videos/TTA_XXX.mp4   10분 클립 100개 (**fps 1**, 600프레임)
  labels/TTA_XXX.csv   **분 단위** 10행 (minute, frame_idx, count, label)
  clips.csv            clip_class = congested 50 / normal 50
  labels.csv           전체 1,000행 (100클립 × 10분), label 1=87 / 0=913

특이점
  · fps 1 이라 1프레임 = 1초. 라벨은 **분 단위**(10행)이므로 프레임으로 펴서 쓴다
    (minute m 의 label → 프레임 60m..60m+59).
  · 클립이 10분(600프레임)으로 길다 → 다른 항목과 맞춰 짧게 컷한다.
    혼잡은 순간 사건이 아니라 상태라 분 라벨 구간 안에서 잘라도 의미가 유지된다.
  · 혼잡 분(label=1)은 전체의 8.7% 뿐이라, 양성은 그 분 구간에서만 뽑는다.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import os
import random
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm

ZIP = "nas192tb/TTA/중앙로_혼잡라벨_fps1/TTA_dataset_fps1.zip"


def cut(job) -> bool:
    ff, src, dst, ss, dur, height, crf = job
    cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{ss:.3f}", "-i", src, "-t", f"{dur:.3f}",
           "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", dst]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--work", default="wave_npu/cache/_crowd_src", help="zip 전개 위치(임시)")
    ap.add_argument("--dst", default="eval/datasets/TTA_1종_군중혼잡")
    ap.add_argument("--win", type=float, default=6.0, help="클립 길이(초) = fps1 이므로 프레임 수")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--max-per-video", type=int, default=2)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--keep-src", action="store_true", help="전개한 원천을 지우지 않음")
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    if not os.path.exists(os.path.join(a.work, "TTA_dataset_fps1", "clips.csv")):
        print(f"[전개] {a.zip} → {a.work}  (9.2 GB, 수 분)")
        os.makedirs(a.work, exist_ok=True)
        with zipfile.ZipFile(a.zip) as z:
            z.extractall(a.work)
    root = os.path.join(a.work, "TTA_dataset_fps1")

    clips = list(csv.DictReader(open(f"{root}/clips.csv", encoding="utf-8-sig")))
    print(f"[원천] 클립 {len(clips)}개  "
          f"{dict(collections.Counter(c['clip_class'] for c in clips))}")

    # 분 라벨 → 프레임 라벨
    srcs = []
    for c in clips:
        mp4 = os.path.join(root, c["video"])
        if not os.path.exists(mp4):
            continue
        rows = list(csv.DictReader(open(f"{root}/labels/{c['clip_id']}.csv", encoding="utf-8-sig")))
        n = int(c["frames"])
        lab = np.zeros(n, bool)
        for r in rows:
            m = int(r["minute"])
            lab[m * 60:min(n, (m + 1) * 60)] = int(r["label"]) == 1
        srcs.append({"id": c["clip_id"], "video": mp4, "n": n, "lab": lab,
                     "fps": float(c["fps"]), "camera": c["camera"],
                     "cls": c["clip_class"], "max_count": c["max_count"]})
    tot = sum(int(s["lab"].sum()) for s in srcs)
    print(f"  혼잡 프레임(=초) {tot}/{sum(s['n'] for s in srcs)}  "
          f"({100 * tot / sum(s['n'] for s in srcs):.1f}%)")

    # 윈도 선정: 양성 = 혼잡 구간 전부 1인 윈도, 음성 = 전부 0 인 윈도
    rng = random.Random(42)
    W = int(round(a.win))                       # fps=1 → 초 = 프레임
    pos, neg = [], []
    for s in srcs:
        for tag, want in (("pos", True), ("neg", False)):
            cand = [st for st in range(0, s["n"] - W, W)
                    if (s["lab"][st:st + W].all() if want else not s["lab"][st:st + W].any())]
            rng.shuffle(cand)
            for st in cand[:a.max_per_video]:
                (pos if want else neg).append({"src": s, "start": st, "W": W, "is_pos": int(want)})
    rng.shuffle(pos); rng.shuffle(neg)
    pos, neg = pos[:a.n_pos], neg[:a.n_neg]
    print(f"  선별: 양성 {len(pos)}/{a.n_pos}  음성 {len(neg)}/{a.n_neg}"
          + ("   [!] 부족" if len(pos) < a.n_pos or len(neg) < a.n_neg else ""))

    os.makedirs(os.path.join(a.dst, "crowd"), exist_ok=True)
    plan, rows = [], []
    for tag, group in (("pos", pos), ("neg", neg)):
        for i, w in enumerate(group, 1):
            name = f"crowd_{tag}_{i}"
            dst = os.path.join(a.dst, "crowd", name + ".mp4")
            s = w["src"]
            plan.append((ff, s["video"], dst, w["start"] / s["fps"], w["W"] / s["fps"],
                         a.height, a.crf))
            rows.append({"item": "crowd", "name": name, "subtype": tag, "is_pos": w["is_pos"],
                         "event_col": "crowd", "src": f"{s['id']}.mp4",
                         "src_start_frame": w["start"], "src_fps": s["fps"],
                         "camera": s["camera"], "clip_class": s["cls"],
                         "max_count": s["max_count"], "_lab": s["lab"][w["start"]:w["start"] + w["W"]]})

    print(f"\n[컷 + 재인코딩] {len(plan)}건 → {a.win}초(fps1), 세로 {a.height}px")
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
        sl = row.pop("_lab")
        idx = np.clip((np.arange(n) * len(sl) / max(n, 1)).astype(int), 0, len(sl) - 1)
        lab = sl[idx]
        with open(dst[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f); wr.writerow(["clip_frame", "crowd"])
            wr.writerows([[i, int(v)] for i, v in enumerate(lab)])
        row.update({"fps": round(fps, 2), "width": w, "height": h, "frames_video": n,
                    "frames_label": n, "event_frames": int(lab.sum()),
                    "out_mb": round(os.path.getsize(dst) / 1e6, 3),
                    "label_src": "중앙로 혼잡라벨(분 단위 → 프레임 전개)"})
        keep.append(row)

    cols = ["item", "name", "subtype", "is_pos", "event_col", "fps", "width", "height",
            "frames_video", "frames_label", "event_frames", "out_mb",
            "src", "src_start_frame", "src_fps", "camera", "clip_class", "max_count", "label_src"]
    with open(os.path.join(a.dst, "MANIFEST.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=cols); w_.writeheader()
        w_.writerows([{c: r.get(c, "") for c in cols} for r in keep])

    p = [r for r in keep if r["is_pos"]]
    print(f"\n[완료] {a.dst}  총 {len(keep)}건  양성 {len(p)} / 음성 {len(keep) - len(p)}")
    print(f"  카메라 {len({r['camera'] for r in keep})}종 · 원본클립 {len({r['src'] for r in keep})}개 · "
          f"용량 {sum(r['out_mb'] for r in keep):.0f} MB")
    if not a.keep_src:
        import shutil
        shutil.rmtree(a.work, ignore_errors=True)
        print(f"  임시 전개본 삭제: {a.work}")


if __name__ == "__main__":
    main()
