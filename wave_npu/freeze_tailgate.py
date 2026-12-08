"""따라들어가기(TC12) 판정 상수를 동결한다.

`tailgate_fuse` 는 두 특징을 **평가셋 전체 통계로 z-정규화**한 뒤 가중합한다.
그대로 두면 시험셋 구성이 바뀔 때 같은 클립의 점수가 달라진다(transductive).
인증에서는 판정이 클립 하나만 보고 결정돼야 하므로, 튜닝 때 쓴 **평균·표준편차를 상수로 박는다**.

    점수 = w·(f1 - m1)/s1 + (1-w)·(f2 - m2)/s2       ≥ thr 이면 이벤트

최적 조합에는 ROI 가 들어가지 않는다(특징 이름에 `/roi` 가 없다) — 수동 ROI 없이도 되는 설정이다.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from .tailgate_fuse import QS, bbox_frame_feats

FEATS = ("maxIoU", "negMinDist", "sameLane", "nPerson")


def parse(key):
    """'bb:maxIoU@0.9/c0.2' → (특징명, 분위수, conf, roi여부)"""
    m = re.match(r"bb:(\w+)@([\d.]+)/c([\d.]+)(/roi)?$", key)
    if not m:
        raise SystemExit(f"[오류] 특징 키 해석 실패: {key}")
    return m.group(1), float(m.group(2)), float(m.group(3)), bool(m.group(4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuse", default="wave_npu/artifacts/tailgate_fuse.json")
    ap.add_argument("--det", default="wave_npu/cache/tailgate_det.npz")
    ap.add_argument("--pkg", default="wave_npu/tta_package/tta_test")
    a = ap.parse_args()

    d = json.load(open(a.fuse, encoding="utf-8"))
    D = dict(np.load(a.det))
    names = sorted(n for n in D if not n.endswith("__nf"))

    out = {}
    for slot in ("feat1", "feat2"):
        fname, q, conf, roi = parse(d[slot])
        fi = FEATS.index(fname)
        v = []
        for n in names:
            nf, W, H = D[n + "__nf"]
            per = bbox_frame_feats(D[n], int(nf), [], int(W), int(H), conf, roi)
            v.append(np.quantile(per[:, fi], q))
        v = np.asarray(v, np.float64)
        out[slot] = {"feature": fname, "index": fi, "quantile": q, "conf": conf,
                     "roi": roi, "mean": float(v.mean()), "std": float(v.std())}
        print(f"  {slot}: {d[slot]:28s} 평균 {v.mean():9.5f}  표준편차 {v.std():9.5f}")

    cp = os.path.join(a.pkg, "config", "tailgating.json")
    cfg = json.load(open(cp, encoding="utf-8"))
    cfg.pop("roi", None)
    cfg.update(model="yolo11m.mxq", det_conf_cache=0.05,
               feat1=out["feat1"], feat2=out["feat2"],
               w=d["w"], thr=d["thr"],
               _주="z-정규화 평균·표준편차를 상수로 동결 — 클립 하나만 보고 판정된다")
    json.dump(cfg, open(cp, "w"), ensure_ascii=False, indent=1)
    print(f"  w {d['w']}  임계값 {d['thr']:.6f}")
    print(f"  [저장] {cp}")

    # 동결 상수로 원본 F1 이 재현되는지 즉시 검증
    import csv
    from .evaluate import prf1
    s = np.zeros(len(names))
    for slot, wt in (("feat1", d["w"]), ("feat2", 1 - d["w"])):
        o = out[slot]
        v = []
        for n in names:
            nf, W, H = D[n + "__nf"]
            per = bbox_frame_feats(D[n], int(nf), [], int(W), int(H), o["conf"], o["roi"])
            v.append(np.quantile(per[:, o["index"]], o["quantile"]))
        s += wt * (np.asarray(v) - o["mean"]) / (o["std"] + 1e-9)
    root = "eval/datasets/TTA_2종_월담_따라들어가기/tailgate"
    gt = np.asarray([np.asarray([int(r[1]) for r in list(csv.reader(
        open(f"{root}/{n}.csv")))[1:]], bool).any() for n in names])
    p, r, f, tp, fp, fn = prf1(s >= d["thr"], gt)
    print(f"  [검증] 동결 상수로 재계산 → TP{tp} FP{fp} FN{fn}  F1 {100*f:.2f}점 "
          f"(원본 {d['f1_score']})")


if __name__ == "__main__":
    main()
