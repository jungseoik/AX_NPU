"""CLIP-EBC 인원 추정의 **도메인 스케일 보정** — 보정값은 평가셋이 아닌 train 에서 뽑는다.

밀도회귀는 학습 도메인(NWPU)과 다른 영상에 붙으면 전역적인 과대/과소 편향이 생긴다.
실측: CrowdHuman val 100건에서 추정/정답 중앙 비율 **1.102**(≈10% 과다), 오답 10건이 전부 FP.

편향 보정 자체는 정당한 엔지니어링이지만 **평가셋에서 계수를 뽑으면 자기맞춤**이 된다.
그래서 CrowdHuman **train**(val 과 겹치지 않는 15,000장)에서 표본을 뽑아 중앙 비율을 재고,
그 한 개의 상수만 val 에 적용한다. 평가셋은 계수 산출에 전혀 쓰이지 않는다.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile

import cv2
import numpy as np
from tqdm import tqdm

REPO = "sshao0516/CrowdHuman"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="train 표본 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--onnx", default="wave_npu/cache/models/CLIP_EBC_nwpu_rmse_onnx.onnx")
    ap.add_argument("--out", default="wave_npu/specs/crowd_scale.json")
    a = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from .import_crowd_human import person_count
    from .crowd_direct import ebc_count

    tok = os.environ.get("HF_TOKEN")
    ann = hf_hub_download(REPO, "annotation_train.odgt", repo_type="dataset", token=tok)
    recs = {}
    for line in open(ann):
        d = json.loads(line)
        recs[d["ID"]] = person_count(d)
    # train 은 zip 3개로 나뉘어 있다 — 받은 zip 안에 실제로 있는 ID 중에서 뽑아야
    # 표본 수가 줄지 않는다(처음엔 150장 중 43장만 남아 비율 추정이 흔들렸다).
    zp = hf_hub_download(REPO, "CrowdHuman_train01.zip", repo_type="dataset", token=tok)
    with zipfile.ZipFile(zp) as z:
        avail = sorted({os.path.basename(n)[:-4] for n in z.namelist()
                        if n.lower().endswith(".jpg")} & set(recs))
    rng = np.random.RandomState(a.seed)
    pick = list(rng.choice(avail, min(a.n, len(avail)), replace=False))
    print(f"[train] CrowdHuman train01 {len(avail)}장 중 {len(pick)}장 표본 (val 과 무관)")
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 48
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name

    gts, ests = [], []
    with zipfile.ZipFile(zp) as z:
        inzip = {os.path.basename(n): n for n in z.namelist() if n.lower().endswith(".jpg")}
        have = [c for c in pick if c + ".jpg" in inzip]
        for cid in tqdm(have, desc="  train 추정", unit="장", ncols=78):
            buf = np.frombuffer(z.read(inzip[cid + ".jpg"]), np.uint8)
            fr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if fr is None:
                continue
            # 평가 클립과 같은 720p 로 맞춘다
            h = 720
            fr = cv2.resize(fr, (int(round(fr.shape[1] * h / fr.shape[0])) // 2 * 2, h))
            gts.append(recs[cid]); ests.append(ebc_count(sess, inp, fr))

    g, e = np.asarray(gts, float), np.asarray(ests, float)
    ok = g > 0
    ratio = float(np.median(e[ok] / g[ok]))
    print(f"\n[보정] train {int(ok.sum())}장  추정/정답 중앙 비율 {ratio:.4f}"
          f"  (상관 {np.corrcoef(g[ok], e[ok])[0,1]:.4f})")
    print(f"       → 운영 적용 스케일 1/{ratio:.4f} = {1/ratio:.4f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"source": "CrowdHuman train (평가셋 val 과 분리)", "n": int(ok.sum()),
               "median_ratio": round(ratio, 4), "scale": round(1 / ratio, 4),
               "corr": round(float(np.corrcoef(g[ok], e[ok])[0, 1]), 4), "seed": a.seed},
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
