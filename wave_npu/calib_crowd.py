"""CLIP-EBC calib — **실제 평가 대상(원본 군중 영상)의 224 윈도우**로 만든다.

운영 전처리와 동일하게 RGB/255 → ImageNet 정규화 후 **HWC** 로 저장한다
(det/cls calib 과 같은 규약 — CHW 로 주면 컴파일러가 한 번 더 치환해
`expected input[1,224,3,224] to have 3 channels` 로 죽는다).
경로 목록은 컴파일 컨테이너 기준(`/workspace/...`)으로 적는다 — 호스트 절대경로를
그대로 쓰면 컨테이너 안에서 전부 열기에 실패한다(`No calibration tensors loaded`).
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="wave_npu/cache/_crowd_src/TTA_dataset_fps1/videos")
    ap.add_argument("--out", default="wave_npu/cache/models/calib_crowd_src")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--frames", type=int, default=6, help="영상당 프레임 수")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--prefix", default="/workspace", help="컴파일 컨테이너의 레포 마운트 지점")
    a = ap.parse_args()

    vids = sorted(glob.glob(os.path.join(a.videos, "*.mp4")))
    if not vids:
        raise SystemExit(f"영상 없음: {a.videos}")
    os.makedirs(a.out, exist_ok=True)
    # 밀도 분포를 고르게 덮어야 한다 — 빈 장면만 모이면 밀집 구간의 양자화 스케일이 어긋난다.
    # 영상 전부 × 시간축 균등 프레임 × 프레임 안 격자 윈도우 전부에서 고르게 뽑는다.
    per_vid = max(a.n // max(len(vids), 1), 1)
    paths = []
    for vi, vp in enumerate(vids):
        if len(paths) >= a.n:
            break
        cap = cv2.VideoCapture(vp)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for fi in np.linspace(0, max(nf - 1, 0), a.frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, fr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - MEAN) / STD
            H, W = rgb.shape[:2]
            grid = [(r, c) for r in range(0, max(H - a.size, 0) + 1, a.size)
                    for c in range(0, max(W - a.size, 0) + 1, a.size)]
            take = max(per_vid // max(a.frames, 1), 1)
            for r0, c0 in grid[:: max(len(grid) // take, 1)]:
                if len(paths) >= a.n:
                    break
                w = rgb[r0:r0 + a.size, c0:c0 + a.size]
                if w.shape[:2] != (a.size, a.size):
                    continue
                fp = os.path.join(a.out, f"c{len(paths):04d}.npy")
                np.save(fp, np.ascontiguousarray(w))
                paths.append(os.path.join(a.prefix, fp))
        cap.release()
    lst = os.path.join(a.out, "npy_files.txt")
    open(lst, "w").write("\n".join(paths) + "\n")
    print(f"[calib:crowd] 원본영상 {len(vids)}개에서 224 윈도우 {len(paths)}장 → {lst}")
    print(f"  (컨테이너 경로 예: {paths[0]})")


if __name__ == "__main__":
    main()
