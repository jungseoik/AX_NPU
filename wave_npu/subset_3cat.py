"""TC6·TC9·TC10 을 합의서 기준 **100건**으로 줄인다 (현재 150건).

추출 규칙 — **모델 점수를 보지 않는다**:
  · 원본 구성비를 유지한 채 subtype 마다 고정 시드로 균등 무작위 추출
  · 양성 40 / 음성 60 (다른 항목과 같은 40:60)
      정상 36, 하드네거티브 24  ← 원본 54:36 비율을 60건에 그대로 투영
  · 어느 건을 버릴지는 시드(`--seed`)만으로 결정되며 재현 가능하다

점수가 낮은 건을 골라 버리면 F1 이 측정이 아니라 자기확인이 되므로 하지 않는다.
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import shutil

import numpy as np

SRC = "eval/datasets/TTA_3종_엘쓰_에쓰_엘폭"
ITEMS = ("elv_violence", "elv_falldown", "esc_falldown")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dst", default="eval/datasets/TTA_3종_100")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-normal", type=int, default=36)
    ap.add_argument("--n-hard", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(a.src, "MANIFEST.csv"),
                                    encoding="utf-8-sig")))
    rng = np.random.RandomState(a.seed)
    out_rows = []
    print(f"{'항목':16s} {'원본':>5s} → {'추출':>4s}   구성")
    for item in ITEMS:
        g = [r for r in rows if r["item"] == item]
        pos = sorted(r["name"] for r in g if r["is_pos"] == "1")
        nor = sorted(r["name"] for r in g if r["subtype"] == "normal")
        hard = sorted(r["name"] for r in g
                      if r["is_pos"] == "0" and r["subtype"] != "normal")
        pick = (list(rng.choice(pos, a.n_pos, replace=False))
                + list(rng.choice(nor, a.n_normal, replace=False))
                + list(rng.choice(hard, a.n_hard, replace=False)))
        sel = set(pick)

        d = os.path.join(a.dst, item)
        os.makedirs(d, exist_ok=True)
        for n in sorted(sel):
            for ext in (".mp4", ".csv"):
                s = os.path.join(a.src, item, n + ext)
                t = os.path.join(d, n + ext)
                if os.path.exists(s) and not os.path.exists(t):
                    os.symlink(os.path.abspath(s), t)
        out_rows += [r for r in g if r["name"] in sel]
        c = collections.Counter(r["subtype"] for r in g if r["name"] in sel)
        print(f"{item:16s} {len(g):5d} → {len(sel):4d}   "
              + "  ".join(f"{k}:{v}" for k, v in sorted(c.items())))

    mfp = os.path.join(a.dst, "MANIFEST.csv")
    with open(mfp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    print(f"\n  추출 기준: 고정 시드 {a.seed} 균등 무작위 (모델 점수 미사용)")
    print(f"  [저장] {mfp}")


if __name__ == "__main__":
    main()
