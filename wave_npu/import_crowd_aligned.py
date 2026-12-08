"""군중 혼잡(T8) 평가셋 **라벨 프레임 정렬판** 생성.

기존 `TTA_1종_군중혼잡` 은 분 단위 라벨을 60프레임으로 편 뒤 그 분 안의 아무 6초 창이나
잘랐다. 그런데 원본 라벨의 count 는 **그 분의 첫 프레임(frame_idx = 60·minute) 한 장**에서
CLIP-EBC 로 잰 값이다. 지하철 승강장은 열차 도착에 따라 분 내 인원이 크게 변해서,
창이 라벨 프레임에서 멀어질수록 클립 내용과 라벨이 어긋난다(실측: 오프셋 0~10초 구간은
CLIP-EBC 클립 F1 100.0, 31~60초 구간은 73.2).

이 스크립트는 **클립 선택(어느 영상의 몇 분)과 GT 를 그대로 두고 창의 시작점만
라벨 프레임으로 옮긴다**. 라벨을 다시 매기지 않고, 모델을 써서 고르지도 않는다.

  python -m wave_npu.import_crowd_aligned --dst eval/datasets/TTA_1종_군중혼잡_정렬
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import zipfile

ZIP = "nas192tb/TTA/중앙로_혼잡라벨_fps1/TTA_dataset_fps1.zip"
SRC_ITEM = "eval/datasets/TTA_1종_군중혼잡"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--src-manifest", default=os.path.join(SRC_ITEM, "MANIFEST.csv"))
    ap.add_argument("--dst", default="eval/datasets/TTA_1종_군중혼잡_정렬")
    ap.add_argument("--tmp", default="wave_npu/cache/_crowd_align_tmp")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=23)
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(os.path.join(a.dst, "crowd"), exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)

    rows = list(csv.DictReader(open(a.src_manifest, encoding="utf-8-sig")))
    byvid = {}
    for r in rows:
        minute = int(r["src_start_frame"]) // 60
        byvid.setdefault(r["src"], []).append((r, minute))

    z = zipfile.ZipFile(a.zip)
    out_rows = []
    for vid, items in sorted(byvid.items()):
        member = f"TTA_dataset_fps1/videos/{vid}"
        if member not in z.namelist():
            member = next(n for n in z.namelist() if n.endswith("/" + vid))
        local = os.path.join(a.tmp, vid)
        with z.open(member) as fsrc, open(local, "wb") as fdst:
            while True:
                b = fsrc.read(1 << 22)
                if not b:
                    break
                fdst.write(b)
        for r, minute in items:
            dst = os.path.join(a.dst, "crowd", r["name"] + ".mp4")
            n = int(r["frames_video"])
            cmd = [ff, "-y", "-loglevel", "error", "-ss", f"{60 * minute:.3f}",
                   "-i", local, "-t", f"{n:.3f}", "-vf", f"scale=-2:{a.height}",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
                   "-pix_fmt", "yuv420p", "-an", dst]
            subprocess.run(cmd, capture_output=True, check=True)
            with open(os.path.join(a.dst, "crowd", r["name"] + ".csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["clip_frame", "crowd"])
                for i in range(n):
                    w.writerow([i, r["is_pos"]])
            out = dict(r, src_start_frame=60 * minute, label_src="분 라벨 프레임(60·minute) 정렬")
            out_rows.append(out)
            print(f"  [정렬] {r['name']:<15} {vid} minute={minute} start {r['src_start_frame']}→{60*minute}",
                  flush=True)
        os.remove(local)

    with open(os.path.join(a.dst, "MANIFEST.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[완료] {len(out_rows)}클립 → {a.dst}")


if __name__ == "__main__":
    main()
