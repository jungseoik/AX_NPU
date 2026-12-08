"""클립(영상) 단위 F1 — TTA 시험의 실제 판정 기준.

프레임 점수가 임계값 이상인 구간이 **연속 K 프레임 이상**이면 그 영상을 '이벤트 발생'으로
본다. 임계값과 K 를 함께 스윕해 최적 조합을 찾는다(프레임 최적 임계값이 클립 최적은 아니다).

    python -m wave_npu.clip_eval --spec <스펙> --emb <임베딩> --text <텍스트> --mask <마스크>
                                 --config <pipeline 산출 json>
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import data
from .config import Spec
from .evaluate import prf1
from .score import category_scores, sims_matrix, smooth


def clip_pred(sc, vid, vmask, thr, k):
    out = []
    for v in np.where(vmask)[0]:
        run = best = 0
        for x in (sc[vid == v] >= thr):
            run = run + 1 if x else 0
            if run > best:
                best = run
        out.append(best >= k)
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--config", required=True, help="pipeline 산출 json (rule/win 사용)")
    ap.add_argument("--ks", default="1,3,5,9,15,25,41,61,91")
    ap.add_argument("--wins", default="", help="비우면 config 의 win 사용")
    ap.add_argument("--thr-steps", type=int, default=120)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    spec = Spec.load(a.spec)
    cfg = json.load(open(a.config, encoding="utf-8"))
    cats = spec.names
    ds = data.load(a.emb, spec.root, fps_sample=0.0, categories=cats,
                   folders=spec.folders, label_format=spec.label_format)
    temb, cls, _ = data.load_text(a.text)
    m = np.load(a.mask, allow_pickle=True)["mask"]
    S = sims_matrix(ds.emb, temb[m])
    cl = cls[m]
    ks = [int(x) for x in a.ks.split(",")]

    res = {}
    print(f"{'항목':16s} {'rule':16s} {'win':>4s} {'K':>4s} {'TP':>4s} {'FP':>4s} {'FN':>4s} "
          f"{'P':>7s} {'R':>7s} {'F1(점)':>8s}")
    for i, c in enumerate(cats):
        vm = (np.isin(ds.folders, list(spec.eval_folders(c))) if spec.eval_folders(c)
              else np.ones(ds.n_videos, bool))
        gt = np.asarray([ds.lab[ds.vid == v, i].any() for v in np.where(vm)[0]])
        wins = ([int(x) for x in a.wins.split(",")] if a.wins else [cfg[c]["win"]])
        best = None
        raw = category_scores(S, cl, cats, rule=cfg[c]["rule"],
                              cat2cls=spec.cat2cls, normal=spec.normal_class)
        for win in wins:
            sc = smooth(raw, ds.vid, win)[:, i]
            grid = np.unique(np.quantile(sc, np.linspace(0.02, 0.995, a.thr_steps)))
            for thr in grid:
                for k in ks:
                    p, r, f, tp, fp, fn = prf1(clip_pred(sc, ds.vid, vm, thr, k), gt)
                    if best is None or f > best[0]:
                        best = (f, win, k, float(thr), p, r, tp, fp, fn)
        f, win, k, thr, p, r, tp, fp, fn = best
        res[c] = {"rule": cfg[c]["rule"], "win": win, "k": k, "thr": thr,
                  "precision": round(p, 4), "recall": round(r, 4),
                  "f1_score": round(100 * f, 2), "TP": tp, "FP": fp, "FN": fn,
                  "n": int(vm.sum()), "protocol": spec.protocol(c)}
        print(f"{c:16s} {cfg[c]['rule']:16s} {win:4d} {k:4d} {tp:4d} {fp:4d} {fn:4d} "
              f"{p:7.4f} {r:7.4f} {100 * f:8.2f}")
    macro = float(np.mean([res[c]["f1_score"] for c in cats]))
    res["macro_f1"] = round(macro, 2)
    print(f"{'macro':16s} {'':16s} {'':4s} {'':4s} {'':4s} {'':4s} {'':4s} {'':7s} {'':7s} {macro:8.2f}")
    npass = sum(res[c]["f1_score"] >= 90 for c in cats)
    print(f"  90점 이상 {npass}/{len(cats)}")
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
