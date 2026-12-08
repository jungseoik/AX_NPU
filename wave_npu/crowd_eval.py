"""군중혼잡(T8) — **사람 라벨 데이터셋**(CrowdHuman 기반) 클립 F1.

정답이 사람이 친 bbox 개수라 자기확인이 아니다(기존 `TTA_dataset_fps1` 은 라벨 자체가
밀도회귀 모델 출력이라 CLIP-EBC 로 재면 상관 1.0000 이 나왔다 — 측정이 성립 안 함).

추정기 두 가지를 같은 데이터에 붙여 비교한다:
  yolo  YOLO11(NPU) 사람 검출 수      — 이미 NPU 네이티브, 정답이 bbox 라 정의가 맞는다
  ebc   CLIP-EBC 밀도회귀 합          — NPU/CPU 선택(`--ebc-npu`)

판정: 추정 인원 ≥ 임계값이면 혼잡. 운영 규칙(30명) 그대로와 임계값 최적을 같이 낸다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

from .evaluate import prf1

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def first_frame(path):
    cap = cv2.VideoCapture(path)
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval/datasets/TTA_1종_군중혼잡_사람라벨")
    ap.add_argument("--item", default="crowd")
    ap.add_argument("--method", default="yolo", choices=["yolo", "ebc"])
    ap.add_argument("--model", default="yolo11l")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--ebc-npu", action="store_true")
    ap.add_argument("--mxq", default="wave_npu/cache/models/CLIP_EBC_trunk_b1_single.mxq")
    ap.add_argument("--tail", default="wave_npu/cache/models/CLIP_EBC_tail.onnx")
    ap.add_argument("--onnx", default="wave_npu/cache/models/CLIP_EBC_nwpu_rmse_onnx.onnx")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--thr", type=float, default=30.0, help="운영 혼잡 판정 인원")
    ap.add_argument("--scale", default="", help="인원 보정 계수 json(crowd_scale.json) 또는 숫자")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    mf = {r["name"]: r for r in csv.DictReader(
        open(os.path.join(a.root, "MANIFEST.csv"), encoding="utf-8-sig"))}
    paths = sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4")))
    names = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    gt = np.asarray([int(mf[n]["is_pos"]) for n in names], bool)
    gt_n = np.asarray([float(mf[n]["gt_person"]) for n in names])
    print(f"[데이터] {a.root}  클립 {len(names)} (양성 {int(gt.sum())})  "
          f"정답 인원 min {gt_n.min():.0f} 중앙 {np.median(gt_n):.0f} max {gt_n.max():.0f}")

    est = np.zeros(len(names))
    if a.method == "yolo":
        from yolo_npu.detect import YOLONPU
        det = YOLONPU.load(a.model, "single",
                           device_ids=[int(x) for x in a.device_ids.split(",")], conf_thres=a.conf)
        for i, p in enumerate(tqdm(paths, desc="  YOLO", unit="건", ncols=78)):
            fr = first_frame(p)
            if fr is None:
                continue
            d = det.detect_batch([fr])[0]
            est[i] = sum(1 for x in d if int(x[5]) == 0 and x[4] >= a.conf)
        del det
    else:
        from .crowd_direct import ebc_count
        if a.ebc_npu:
            from .crowd_direct import EBCNPU
            sess = EBCNPU(a.mxq, [int(x) for x in a.device_ids.split(",")], a.tail)
            inp = None
        else:
            import onnxruntime as ort
            so = ort.SessionOptions(); so.intra_op_num_threads = 48
            sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0].name
        for i, p in enumerate(tqdm(paths, desc="  EBC", unit="건", ncols=78)):
            fr = first_frame(p)
            if fr is not None:
                est[i] = ebc_count(sess, inp, fr)
        if a.ebc_npu:
            sess.dispose()

    if a.scale:
        sc = (float(a.scale) if a.scale.replace(".", "").isdigit()
              else json.load(open(a.scale))["scale"])
        est = est * sc
        print(f"[보정] 인원 추정에 스케일 {sc:.4f} 적용 (출처 {a.scale})")

    ok = gt_n > 0
    print(f"\n추정 vs 정답 인원 상관 {np.corrcoef(gt_n[ok], est[ok])[0,1]:.4f}  "
          f"(중앙 비율 {np.median(est[ok] / gt_n[ok]):.3f})")
    p, r, f, tp, fp, fn = prf1(est >= a.thr, gt)
    print(f"운영 규칙 그대로(≥{a.thr:.0f}명): TP{tp} FP{fp} FN{fn}  "
          f"P {p:.4f} R {r:.4f}  **F1 {100*f:.2f}점**")
    b = None
    for t in np.unique(np.round(np.quantile(est, np.linspace(0, 1, 300)), 3)):
        pp, rr, ff, *c = prf1(est >= t, gt)
        if b is None or ff > b[0]:
            b = (ff, t, pp, rr, *c)
    f2, t2, p2, r2, tp2, fp2, fn2 = b
    print(f"임계값 최적({t2:.1f}명):        TP{tp2} FP{fp2} FN{fn2}  "
          f"P {p2:.4f} R {r2:.4f}  **F1 {100*f2:.2f}점**")
    if a.out:
        json.dump({"method": a.method, "model": a.model if a.method == "yolo" else
                   ("ebc_npu" if a.ebc_npu else "ebc_cpu"),
                   "thr_rule": a.thr, "f1_rule": round(100 * f, 2),
                   "thr_best": float(t2), "f1_best": round(100 * f2, 2),
                   "corr": round(float(np.corrcoef(gt_n[ok], est[ok])[0, 1]), 4),
                   "est": {n: float(v) for n, v in zip(names, est)}},
                  open(a.out, "w"), ensure_ascii=False, indent=1)
        print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
