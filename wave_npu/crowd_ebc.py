"""CLIP-EBC 밀도추정으로 군중 혼잡(T8) 프레임 점수 산출 (CPU onnxruntime).

원본 운영 로직(pia/ai/tasks/CP/models/clip_ebc/clip_ebc.py: predict) 재현:
  슬라이딩 윈도우 224/224 + ImageNet 정규화 → 윈도우 밀도맵을 원위치 누적 → count_map 로 나눔 → sum = 인원수

윈도우 밀도맵 raw 를 함께 저장해 두고(재추론 없이) 스티칭 방식을 바꿔가며 실험할 수 있게 한다.

사용:
  python -m wave_npu.crowd_ebc infer  --out wave_npu/cache/ebc_raw   [--workers 4]
  python -m wave_npu.crowd_ebc stitch --raw wave_npu/cache/ebc_raw --out wave_npu/cache/ebc_count.npz
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np

ROOT = "eval/datasets/TTA_1종_군중혼잡"
ITEM = "crowd"
MODEL = "wave_npu/cache/models/CLIP_EBC_nwpu_rmse_onnx.onnx"
MEAN = np.asarray([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.asarray([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
WIN = 224
STRIDE = 224
REDUCTION = 8


def read_frames(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def preprocess(img):
    """(H,W,3) uint8 RGB -> (1,3,H,W) float32 정규화."""
    x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None]


def window_positions(h, w, win=WIN, stride=STRIDE):
    """원본 코드와 동일: 명목 위치(x_start) 와 실제 크롭 위치(final) 를 둘 다 반환."""
    rows = max(1, int(np.ceil((h - win) / stride) + 1))
    cols = max(1, int(np.ceil((w - win) / stride) + 1))
    nominal, actual = [], []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = r * stride, c * stride
            fx = min(x0, h - win) if h > win else 0
            fy = min(y0, w - win) if w > win else 0
            nominal.append((x0, y0))
            actual.append((fx, fy))
    return nominal, actual


def stitch(preds, positions, h, w, reduction=REDUCTION):
    """윈도우 밀도맵(nwin,1,ph,pw)을 원위치 누적 후 겹침수로 나눠 총합 반환."""
    ph, pw = h // reduction, w // reduction
    acc = np.zeros((ph, pw), np.float32)
    cnt = np.zeros((ph, pw), np.float32)
    for p, (x0, y0) in zip(preds, positions):
        pm = p[0] if p.ndim == 3 else p
        xo, yo = x0 // reduction, y0 // reduction
        if xo >= ph or yo >= pw:
            continue
        xe, ye = min(xo + pm.shape[0], ph), min(yo + pm.shape[1], pw)
        acc[xo:xe, yo:ye] += pm[: xe - xo, : ye - yo]
        cnt[xo:xe, yo:ye] += 1.0
    cnt[cnt == 0] = 1.0
    return float((acc / cnt).sum())


# ---------------------------------------------------------------- 추론
def _worker(args):
    clips, out_dir, threads, scale = args
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name

    for path in clips:
        name = os.path.splitext(os.path.basename(path))[0]
        dst = os.path.join(out_dir, name + ".npz")
        if os.path.exists(dst):
            continue
        frames = read_frames(path)
        if scale and abs(scale - 1.0) > 1e-6:
            frames = [cv2.resize(f, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_CUBIC) for f in frames]
        h, w = frames[0].shape[:2]
        nominal, actual = window_positions(h, w)
        wins = []
        for fr in frames:
            x = preprocess(fr)
            for (fx, fy) in actual:
                wins.append(x[:, :, fx:fx + WIN, fy:fy + WIN])
        batch = np.concatenate(wins, 0)
        outs = []
        for i in range(0, len(batch), 8):
            outs.append(sess.run(None, {iname: batch[i:i + 8]})[0])
        preds = np.concatenate(outs, 0)  # (T*nwin, 1, ph, pw)
        preds = preds.reshape(len(frames), len(actual), *preds.shape[1:])
        np.savez_compressed(dst, preds=preds.astype(np.float16),
                            nominal=np.asarray(nominal), actual=np.asarray(actual),
                            shape=np.asarray([h, w]))
        print(f"  [ebc] {name} T={len(frames)} win={len(actual)} {h}x{w}", flush=True)


def cmd_infer(a):
    os.makedirs(a.out, exist_ok=True)
    clips = sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4")))
    print(f"클립 {len(clips)}개 → {a.out}")
    if a.workers <= 1:
        _worker((clips, a.out, a.threads, a.scale))
        return
    from multiprocessing import Pool
    shards = [clips[i::a.workers] for i in range(a.workers)]
    with Pool(a.workers) as p:
        p.map(_worker, [(s, a.out, a.threads, a.scale) for s in shards])


# ---------------------------------------------------------------- 스티칭
def cmd_stitch(a):
    out = {}
    for p in sorted(glob.glob(os.path.join(a.raw, "*.npz"))):
        name = os.path.splitext(os.path.basename(p))[0]
        z = np.load(p)
        preds = z["preds"].astype(np.float32)
        pos = z["nominal"] if a.pos == "nominal" else z["actual"]
        h, w = z["shape"]
        out[name] = np.asarray([stitch(preds[t], pos, h, w) for t in range(len(preds))],
                               np.float32)
    np.savez(a.out, **out)
    v = np.concatenate([out[k] for k in out])
    print(f"[저장] {a.out}  클립 {len(out)}  count min {v.min():.1f} / med "
          f"{np.median(v):.1f} / max {v.max():.1f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--root", default=ROOT)
    i.add_argument("--item", default=ITEM)
    i.add_argument("--out", default="wave_npu/cache/ebc_raw")
    i.add_argument("--workers", type=int, default=4)
    i.add_argument("--threads", type=int, default=22)
    i.add_argument("--scale", type=float, default=1.0,
                   help="추론 전 프레임 배율(원천 해상도 복원용, 예 1.5 → 720p를 1080p로)")
    i.set_defaults(fn=cmd_infer)
    s = sub.add_parser("stitch")
    s.add_argument("--raw", default="wave_npu/cache/ebc_raw")
    s.add_argument("--out", default="wave_npu/cache/ebc_count.npz")
    s.add_argument("--pos", default="nominal", choices=["nominal", "actual"])
    s.set_defaults(fn=cmd_stitch)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
