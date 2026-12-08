#!/usr/bin/env python3
"""400건 프레임별 1차 점수(평활 전 raw)를 npz 로 덤프.

한 번 떠두면 평가창 길이·K·임계값 변형을 전부 오프라인에서 돌려볼 수 있다.
설정(config/*.json)은 건드리지 않는다 — 점수만 뽑는다.
"""
import csv, json, os, sys, time
import numpy as np

ROOT = "/home/pia/ax_tta"
OUT = "/home/pia/ax_tta/frame_scores.npz"
sys.path.insert(0, os.path.join(ROOT, "lib"))
CFG_NAME = {"falldown": "fall"}
PE_CATS = ["falldown", "fire", "smoke"]
dev = [0]

gt = list(csv.DictReader(open(f"{ROOT}/TC08_detection_f1/TC08_detection_f1_Ground_Truth.csv",
                              encoding="utf-8-sig")))
store, fpss = {}, {}
t0 = time.time()

from pe_npu.inference import MXQInferenceFull
from wave_npu.embed import decode_video, to_model_input
from wave_npu.score import category_scores, sims_matrix

model = MXQInferenceFull(full_mxq_path=f"{ROOT}/MODELS/pe_full.mxq", device_ids=dev)
for cat in PE_CATS:
    n = CFG_NAME.get(cat, cat)
    cf = json.load(open(f"{ROOT}/config/{n}.json", encoding="utf-8"))
    d = np.load(f"{ROOT}/config/text_{n}.npz")
    txt, cls = d["emb"].astype(np.float32), d["cls"].astype(np.int32)
    rows = [r for r in gt if r["category"] == cat]
    for i, r in enumerate(rows, 1):
        p = f"{ROOT}/dataset/{cat}/{r['clip']}"
        u8, _i, fps, _n = decode_video(p)
        emb = np.concatenate([model.infer(to_model_input(u8[s:s + 32]))
                              for s in range(0, len(u8), 32)]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
        raw = category_scores(sims_matrix(emb, txt), cls, tuple(cf["cats"]), rule=cf["rule"],
                              cat2cls={k: int(v) for k, v in cf["cat2cls"].items()},
                              normal=int(cf["normal_class"]))
        store[f"{cat}/{r['clip']}"] = raw[:, int(cf["cat_index"])].astype(np.float32)
        fpss[f"{cat}/{r['clip']}"] = float(fps or 24.0)
        if i % 20 == 0:
            print(f"  {cat} {i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
model.dispose()

from yolo_npu.detect import YOLONPU
import cv2
cfi = json.load(open(f"{ROOT}/config/intrusion.json", encoding="utf-8"))
y = YOLONPU(f"{ROOT}/MODELS/yolo11m.mxq", device_ids=dev, conf_thres=float(cfi["conf"]))
rows = [r for r in gt if r["category"] == "intrusion"]
for i, r in enumerate(rows, 1):
    cap = cv2.VideoCapture(f"{ROOT}/dataset/intrusion/{r['clip']}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release()
    conf = []
    for s in range(0, len(fr), 32):
        for det in y.detect_batch(fr[s:s + 32]):
            pp = [x[4] for x in det if int(x[5]) == 0]
            conf.append(max(pp) if pp else 0.0)
    store[f"intrusion/{r['clip']}"] = np.asarray(conf, np.float32)
    fpss[f"intrusion/{r['clip']}"] = float(fps)
    if i % 20 == 0:
        print(f"  intrusion {i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)

np.savez_compressed(OUT, **store, __fps__=json.dumps(fpss))
print(f"[저장] {OUT}  {len(store)}건  {time.time()-t0:.0f}s")
