"""따라들어가기 — 사람 검출 결과를 클립별로 캐시(한 번만 NPU, 이후 실험은 CPU).

낮은 conf(0.05)로 저장해 두고 임계값은 나중에 numpy 로 걸러 쓴다.
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--item", default="tailgate")
    ap.add_argument("--model", default="yolo11m")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/cache/tailgate_det.npz")
    a = ap.parse_args()

    from yolo_npu.detect import YOLONPU
    det = YOLONPU.load(a.model, "single",
                       device_ids=[int(x) for x in a.device_ids.split(",")], conf_thres=a.conf)
    res = {}
    for p in tqdm(sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4"))),
                  desc="  검출캐시", unit="건", ncols=78):
        n = os.path.splitext(os.path.basename(p))[0]
        cap = cv2.VideoCapture(p)
        fr = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            fr.append(f)
        cap.release()
        if not fr:
            continue
        dets = []
        for s in range(0, len(fr), 32):
            dets += det.detect_batch(fr[s:s + 32])
        # (frame_idx, x1,y1,x2,y2, conf, cls) 평탄화 — 프레임마다 개수가 달라서
        rows = [[i, *map(float, d[:6])] for i, dd in enumerate(dets) for d in dd if int(d[5]) == 0]
        res[n] = np.asarray(rows, np.float32).reshape(-1, 7)
        res[n + "__nf"] = np.asarray([len(fr), fr[0].shape[1], fr[0].shape[0]], np.int32)
    del det
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **res)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
