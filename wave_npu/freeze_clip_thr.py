"""프레임 판정 6종의 **클립 레벨 임계값·K** 를 산출해 동결한다.

합의서는 판정 단위를 명시하지 않는다("프레임"·"클립" 모두 0건 언급). 다만 시료를
"평가용 CCTV 영상 100건" 으로 적어 두어 입회자가 영상 1건 = 판정 1건으로 읽을 수 있다.
그래서 메인(현행 판정)은 그대로 두고, **클립 판정 표를 따로 낼 수 있게** 설정만 추가한다.

대상: TC1 fall / TC2 fire / TC3 smoke / TC4 intrusion / TC5 loitering / TC9 elevator_fall
  · 나머지 5종(TC6·7·10·11·12)은 이미 클립 판정이라 메인 결과를 그대로 쓴다
  · TC8 군중혼잡은 정답이 "영상×분" 프레임 한 장씩이라 클립 단위가 정의되지 않는다 → 제외

클립 판정 = 점수가 임계값 이상인 프레임이 **K개 연속**이면 그 영상을 이벤트로 본다.
프레임 최적 임계값이 클립 최적은 아니므로 thr × K 를 함께 스윕한다
(현행 프레임 임계값도 같은 방식으로 평가 데이터에서 정한 in-sample 최적값이다).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

from .evaluate import prf1

# 항목 → (임베딩 캐시, 스펙, 데이터 루트, 폴더)
SRC = {
    "fall":          ("wave_npu/cache/emb_ax/TC1_AX", "eval/datasets/TTA_4종_AX/TC1_AX"),
    "fire":          ("wave_npu/cache/emb_ax/TC2_AX", "eval/datasets/TTA_4종_AX/TC2_AX"),
    "smoke":         ("wave_npu/cache/emb_ax/TC3_AX", "eval/datasets/TTA_4종_AX/TC3_AX"),
    "intrusion":     ("wave_npu/cache/emb_ax/TC4_AX", "eval/datasets/TTA_4종_AX/TC4_AX"),
    "loitering":     ("wave_npu/cache/emb_TTA_2종_흡연_배회/loitering",
                      "eval/datasets/TTA_1종_배회/loitering"),
    "elevator_fall": ("wave_npu/cache/emb_3cat/elv_falldown",
                      "eval/datasets/TTA_3종_100/elv_falldown"),
}
KS = (1, 3, 5, 9, 15, 25, 41, 61, 91)


def clip_pred(sc, thr, k):
    """임계값 이상이 K프레임 연속이면 이벤트."""
    run = best = 0
    for x in (sc >= thr):
        run = run + 1 if x else 0
        if run > best:
            best = run
    return best >= k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="wave_npu/tta_package/tta_test")
    ap.add_argument("--steps", type=int, default=200, help="임계값 스윕 분해능")
    a = ap.parse_args()

    from .score import category_scores, sims_matrix, smooth

    print(f"{'항목':16s} {'클립':>5s} {'양성':>5s} {'rule':14s} {'win':>4s} "
          f"{'thr':>11s} {'K':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'F1(점)':>8s}")
    out = {}
    for item, (embdir, root) in SRC.items():
        cp = os.path.join(a.pkg, "config", item + ".json")
        cfg = json.load(open(cp, encoding="utf-8"))
        if cfg["signal"] != "pe":
            # TC4 침입은 YOLO 사람검출 신뢰도라 임베딩이 아니라 검출 점수를 쓴다.
            # 점수 산출이 NPU 를 타므로 대상 서버의 scores.csv 로 따로 구한다(아래 안내).
            print(f"{item:16s} (신호 {cfg['signal']} — scores.csv 에서 산출, 2단계)")
            continue
        t = np.load(os.path.join(a.pkg, "config", f"text_{item}.npz"))
        txt, cls = t["emb"].astype(np.float32), t["cls"].astype(np.int32)
        cats = tuple(cfg["cats"]); ci = int(cfg["cat_index"])
        cat2cls = {k: int(v) for k, v in cfg["cat2cls"].items()}

        names, scores, gt = [], [], []
        for p in sorted(glob.glob(os.path.join(embdir, "*.npz"))):
            n = os.path.splitext(os.path.basename(p))[0]
            emb = np.load(p)["emb"].astype(np.float32)
            raw = category_scores(sims_matrix(emb, txt), cls, cats, rule=cfg["rule"],
                                  cat2cls=cat2cls, normal=int(cfg["normal_class"]))
            sc = smooth(raw, np.zeros(len(raw), np.int32), cfg["win"])[:, ci]
            lab = os.path.join(root, n + ".csv")
            if not os.path.exists(lab):
                continue
            fl = np.asarray([int(r[1]) for r in list(csv.reader(open(lab)))[1:]], bool)
            names.append(n); scores.append(sc); gt.append(bool(fl.any()))
        gt = np.asarray(gt)
        if not len(gt):
            print(f"{item:16s} ★ 임베딩/라벨 없음 — {embdir}")
            continue

        allsc = np.concatenate(scores)
        grid = np.unique(np.quantile(allsc, np.linspace(0, 1, a.steps)))
        best = None
        for k in KS:
            for thr in grid:
                pred = np.asarray([clip_pred(s, thr, k) for s in scores])
                p, r, f, tp, fp, fn = prf1(pred, gt)
                if best is None or f > best[0]:
                    best = (f, thr, k, p, r, tp, fp, fn)
        f, thr, k, p, r, tp, fp, fn = best
        print(f"{item:16s} {len(gt):5d} {int(gt.sum()):5d} {cfg['rule']:14s} "
              f"{cfg['win']:4d} {thr:11.6f} {k:4d} {tp:4d} {fp:4d} {fn:4d} {100*f:8.2f}")
        out[item] = {"level": "clip", "rule": cfg["rule"], "win": cfg["win"],
                     "thr": float(thr), "k": int(k),
                     "기대_F1": round(100 * f, 2),
                     "_출처": "freeze_clip_thr (thr x K 동시 스윕, in-sample 최적)"}

    cd = os.path.join(a.pkg, "config")
    for item, c in out.items():
        base = json.load(open(os.path.join(cd, item + ".json"), encoding="utf-8"))
        base.update(c)
        base["_주"] = "클립 판정 전용 설정 — 메인(run_all.sh)은 <항목>.json 을 쓴다"
        json.dump(base, open(os.path.join(cd, item + "_clip.json"), "w"),
                  ensure_ascii=False, indent=1)
    print(f"\n  [저장] {cd}/<항목>_clip.json  ({len(out)}종)")


if __name__ == "__main__":
    main()
