"""군중혼잡(T8) — **원본 영상 100개 · 프레임 레벨 직접 평가**.

클립을 자를 이유가 없다. 원본 `TTA_dataset_fps1` 은 이미
  · 영상 100개 (각 10분, fps 1, 600프레임)
  · 라벨 1,000행 = (영상 × 분) 마다 `frame_idx` / `count` / `label`(0·1)
을 갖고 있다. **라벨을 잰 바로 그 프레임**에서 인원수를 추정해 label 과 비교하면 끝이다.

1차 구성이 6초 클립을 잘라 쓴 게 문제였다 — 라벨은 그 분 **첫 프레임 한 장**에서 잰 값인데
창을 분 안 임의 위치로 잡아, 열차가 떠난 뒤 구간이면 화면은 비었는데 라벨은 '혼잡'이 됐다.
여기서는 그 어긋남 자체가 없다.

추정기:
  ebc     CLIP-EBC 슬라이딩 윈도우(224/224) 밀도맵 합 — 운영 DaeGu_crowd_people 과 동일 (CPU onnxruntime)
  ebc_npu 같은 로직을 **ARIES NPU(MXQ)** 로. `wave_npu.split_ebc` 가 만든
          trunk(ViT+디코더, NPU) + 꼬리(projection~밀도맵, CPU onnx) 조합이다.
          꼬리를 NPU 에 두면 logit_scale(≈100) 증폭 때문에 인원이 +60~74% 부풀어 못 쓴다
          (근거는 split_ebc 주석). 꼬리는 전체 연산의 0.8% 라 CPU 로 빼도 부담이 없다.
  yolo    YOLO11 사람 수 (밀집 시 겹침으로 과소 계수)
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import zipfile

import cv2
import numpy as np
from tqdm import tqdm

from .evaluate import prf1

ZIP = "nas192tb/TTA/중앙로_혼잡라벨_fps1/TTA_dataset_fps1.zip"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_labels(work: str, zip_path: str):
    root = os.path.join(work, "TTA_dataset_fps1")
    if not os.path.exists(os.path.join(root, "clips.csv")):
        print(f"[전개] {zip_path} → {work}")
        os.makedirs(work, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(work)
    clips = {c["clip_id"]: c for c in csv.DictReader(
        open(f"{root}/clips.csv", encoding="utf-8-sig"))}
    labels = list(csv.DictReader(open(f"{root}/labels.csv", encoding="utf-8-sig")))
    return root, clips, labels


class EBCNPU:
    """CLIP-EBC trunk(MXQ, NPU) + 꼬리(onnx, CPU). 카드당 1모델 + 멀티스레드 동기 infer."""

    def __init__(self, mxq_path, device_ids, tail_path, threads=16):
        import onnxruntime as ort
        from .twostage import MXQModel
        self.m = MXQModel(mxq_path, device_ids)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.tail = ort.InferenceSession(tail_path, so, providers=["CPUExecutionProvider"])
        self.tin = self.tail.get_inputs()[0].name
        self.tc = self.tail.get_inputs()[0].shape[1]

    def infer_density(self, batch):
        """(N,3,224,224) → (N,1,h,w) 밀도맵."""
        f = self.m.infer(batch)
        if f.ndim == 4 and f.shape[-1] == self.tc:     # NPU 출력이 NHWC 면 되돌린다
            f = f.transpose(0, 3, 1, 2)
        return np.concatenate([self.tail.run(None, {self.tin: f[i:i + 1]})[0]
                               for i in range(len(f))])

    def dispose(self):
        self.m.dispose()


def ebc_count(sess, inp, frame_bgr, size=224, stride=224):
    """운영 clip_ebc.predict 와 동일: 224 격자 윈도우 → 밀도맵 누적/평균 → 합."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = ((rgb - MEAN) / STD).transpose(2, 0, 1)
    H, W = x.shape[1:]
    nr = max(1, int(np.ceil((H - size) / stride) + 1))
    nc = max(1, int(np.ceil((W - size) / stride) + 1))
    wins, pos = [], []
    for r in range(nr):
        for c in range(nc):
            y0 = min(r * stride, H - size) if H > size else 0
            x0 = min(c * stride, W - size) if W > size else 0
            wins.append(x[:, y0:y0 + size, x0:x0 + size])
            pos.append((y0, x0))
    batch = np.stack(wins).astype(np.float32)
    out = (sess.infer_density(batch) if inp is None
           else sess.run(None, {inp: batch})[0])                        # (N,1,h,w)
    red = size // out.shape[-1]                                         # reduction
    ph, pw = H // red, W // red
    pm = np.zeros((ph, pw), np.float32)
    cm = np.zeros_like(pm)
    for o, (y0, x0) in zip(out, pos):
        oy, ox = y0 // red, x0 // red
        h, w = o.shape[1:]
        ey, ex = min(oy + h, ph), min(ox + w, pw)
        pm[oy:ey, ox:ex] += o[0, :ey - oy, :ex - ox]
        cm[oy:ey, ox:ex] += 1.0
    cm[cm == 0] = 1.0
    return float((pm / cm).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=ZIP)
    ap.add_argument("--work", default="wave_npu/cache/_crowd_src")
    ap.add_argument("--ebc", default="wave_npu/cache/models/CLIP_EBC_nwpu_rmse_onnx.onnx")
    ap.add_argument("--method", default="ebc", choices=["ebc", "ebc_npu", "yolo"])
    ap.add_argument("--mxq", default="wave_npu/cache/models/CLIP_EBC_trunk_b1_single.mxq")
    ap.add_argument("--tail", default="wave_npu/cache/models/CLIP_EBC_tail.onnx")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="wave_npu/artifacts/crowd_direct.json")
    ap.add_argument("--cache", default="wave_npu/cache/crowd_direct_counts.json")
    a = ap.parse_args()

    root, clips, labels = load_labels(a.work, a.zip)
    if a.limit:
        labels = labels[:a.limit]
    print(f"[표본] {len(labels)}개 = 영상 {len({r['clip_id'] for r in labels})} × 분 10  "
          f"(양성 {sum(int(r['label']) for r in labels)})")

    counts = {}
    if os.path.exists(a.cache):
        counts = json.load(open(a.cache))
        print(f"[캐시] {len(counts)}개 재사용")

    todo = [r for r in labels if f"{r['clip_id']}|{r['minute']}" not in counts]
    if todo:
        if a.method == "ebc_npu":
            sess = EBCNPU(a.mxq, [int(x) for x in a.device_ids.split(",")], a.tail)
            inp = None
        elif a.method == "ebc":
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = a.threads
            sess = ort.InferenceSession(a.ebc, so, providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0].name
        else:
            from yolo_npu.detect import YOLONPU
            det = YOLONPU.load("yolo11l", "single",
                               device_ids=[int(x) for x in a.device_ids.split(",")],
                               conf_thres=0.25)
        # 영상별로 열어 필요한 프레임만 읽는다
        by = {}
        for r in todo:
            by.setdefault(r["clip_id"], []).append(r)
        for cid, rows in tqdm(by.items(), desc=f"  {a.method}", unit="영상", ncols=78):
            cap = cv2.VideoCapture(os.path.join(root, clips[cid]["video"]))
            frames, keys = [], []
            for r in sorted(rows, key=lambda x: int(x["frame_idx"])):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame_idx"]))
                ok, fr = cap.read()
                if not ok:
                    continue
                frames.append(fr); keys.append(f"{cid}|{r['minute']}")
            cap.release()
            if not frames:
                continue
            if a.method in ("ebc", "ebc_npu"):
                for k, fr in zip(keys, frames):
                    counts[k] = ebc_count(sess, inp, fr)
            else:
                for k, d in zip(keys, det.detect_batch(frames)):
                    counts[k] = float(sum(1 for x in d if int(x[5]) == 0))
            json.dump(counts, open(a.cache, "w"))
        if a.method == "yolo":
            del det

    v = np.asarray([counts.get(f"{r['clip_id']}|{r['minute']}", 0.0) for r in labels])
    gt = np.asarray([int(r["label"]) == 1 for r in labels])
    ref = np.asarray([float(r["count"]) for r in labels])
    ok = v > 0
    print(f"\n추정 vs 라벨 count 상관: {np.corrcoef(v[ok], ref[ok])[0,1]:.4f}  "
          f"(비율 중앙 {np.median(v[ok] / np.maximum(ref[ok], 1e-6)):.3f})")

    p, r, f, tp, fp, fn = prf1(v >= 30, gt)
    print(f"\n운영 규칙 그대로(≥30명, 튜닝 없음): TP{tp} FP{fp} FN{fn}  "
          f"P {p:.4f} R {r:.4f}  **F1 {100*f:.2f}점**")

    best = None
    for t in np.unique(np.quantile(v, np.linspace(0.5, 0.999, 300))):
        p2, r2, f2, tp2, fp2, fn2 = prf1(v >= t, gt)
        if best is None or f2 > best[0]:
            best = (f2, t, p2, r2, tp2, fp2, fn2)
    f2, t, p2, r2, tp2, fp2, fn2 = best
    print(f"임계값 최적({t:.1f}명):              TP{tp2} FP{fp2} FN{fn2}  "
          f"P {p2:.4f} R {r2:.4f}  **F1 {100*f2:.2f}점**")

    json.dump({"method": a.method, "n": len(labels), "pos": int(gt.sum()),
               "rule30": {"f1_score": round(100*f, 2), "precision": round(p, 4),
                          "recall": round(r, 4), "TP": tp, "FP": fp, "FN": fn},
               "tuned": {"thr": float(t), "f1_score": round(100*f2, 2),
                         "precision": round(p2, 4), "recall": round(r2, 4),
                         "TP": tp2, "FP": fp2, "FN": fn2}},
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
