#!/usr/bin/env python3
"""프레임 점수(`scores.csv`) → **클립(영상) 단위 판정** → `f1score_clip.csv`.

추론을 다시 돌리지 않는다. 무거운 건 NPU 추론이고 그 결과(프레임 점수)는 이미
`run_all.sh` 가 남겼으므로, 여기서는 판정 규칙만 바꿔 건다.

  클립 판정 = 점수가 임계값 이상인 프레임이 **K개 연속**이면 그 영상을 이벤트로 본다.
  임계값·K 는 `config/<항목>_clip.json` 에 동결돼 있다(시험 중 변경 금지).

이미 클립 판정인 항목(TC6·TC7·TC10·TC11·TC12)은 메인 결과를 그대로 복사한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load_scores(path):
    """id,score → {영상: (프레임번호 정렬된 점수 배열)}"""
    per = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            vid, i = r["id"].rsplit("#", 1)
            per.setdefault(vid, []).append((int(i), float(r["score"])))
    return {v: np.asarray([s for _, s in sorted(x)], np.float32) for v, x in per.items()}


def clip_pred(sc, thr, k):
    run = best = 0
    for x in (sc >= thr):
        run = run + 1 if x else 0
        if run > best:
            best = run
    return int(best >= k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True)
    ap.add_argument("--root", default=HERE)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    d = os.path.join(root, a.item)
    spec = json.load(open(os.path.join(root, "tta_cert_12.json"), encoding="utf-8"))
    it = next(x for x in spec["items"] if x["folder"] == a.item)

    # 이미 클립 판정인 항목 — 메인 결과를 그대로 쓴다
    P = it["prefix"]
    if it["level"] == "clip":
        src = os.path.join(d, f"{P}_f1score.csv")
        if not os.path.exists(src):
            raise SystemExit(f"[{it['tc']}] 메인 결과가 없다 — ./run_all.sh {a.item} 먼저")
        shutil.copy2(src, os.path.join(d, f"{P}_f1score_clip.csv"))
        shutil.copy2(os.path.join(d, f"{P}_infer.csv"), os.path.join(d, f"{P}_infer_clip.csv"))
        r = next(csv.DictReader(open(src, encoding="utf-8-sig")))
        print(f"[{it['tc']}] {it['name']}  — 메인이 이미 클립 판정 → 그대로 사용 "
              f"(F1 {r['F1(점)']}점)")
        return

    cp = os.path.join(root, "config", a.item + "_clip.json")
    if not os.path.exists(cp):
        raise SystemExit(f"[{it['tc']}] 클립 설정이 없다: {cp}")
    cfg = json.load(open(cp, encoding="utf-8"))
    sp = os.path.join(d, f"{P}_scores.csv")
    if not os.path.exists(sp):
        raise SystemExit(f"[{it['tc']}] 프레임 점수가 없다: {sp}\n"
                         f"  → ./run_all.sh {a.item} 로 먼저 추론할 것")

    per = load_scores(sp)
    thr, k = float(cfg["thr"]), int(cfg["k"])
    print(f"[{it['tc']}] {it['name']}  |  영상 {len(per)}건  |  "
          f"임계값 {thr:.6f}  K {k}  (프레임 점수 재판정, NPU 미사용)")

    rows = [(v, clip_pred(sc, thr, k)) for v, sc in sorted(per.items())]
    ip = os.path.join(d, f"{P}_infer_clip.csv")
    with open(ip, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "label"]); w.writerows(rows)
    n1 = sum(v for _, v in rows)
    print(f"  판정 {len(rows)}건 (이벤트 {n1} / 정상 {len(rows)-n1})  [저장] {P}_infer_clip.csv")

    # 정답도 클립 단위로 — 프레임 정답에 이벤트가 하나라도 있으면 그 영상은 양성
    gt = {}
    with open(os.path.join(d, f"{P}_Ground_Truth.csv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            v = r["id"].rsplit("#", 1)[0]
            gt[v] = gt.get(v, 0) | int(r["label"])
    gp = os.path.join(d, f"{P}_Ground_Truth_clip.csv")
    with open(gp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "label"]); w.writerows(sorted(gt.items()))

    subprocess.run([sys.executable, os.path.join(root, "calc_f1score.py"),
                    "--infer", ip, "--gt", gp,
                    "--out", os.path.join(d, f"{P}_f1score_clip.csv"),
                    "--item", a.item, "--prefix", P, "--config", cp,
                    "--runinfo", os.path.join(d, f"{P}_run_info.json"),
                    "--suffix", "_clip"], check=True, cwd=d)


if __name__ == "__main__":
    main()
