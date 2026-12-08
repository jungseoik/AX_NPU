#!/usr/bin/env python3
"""12종 결과를 한 표로 집계 → SUMMARY.csv (+ 화면 출력)."""
from __future__ import annotations

import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--level", default="", choices=["", "clip"],
                    help="clip 이면 f1score_clip.csv 를 모아 SUMMARY_clip.csv 생성")
    a = ap.parse_args()
    sfx = "_clip" if a.level == "clip" else ""
    skip = {"crowding"} if a.level == "clip" else set()
    spec = json.load(open(os.path.join(a.root, "tta_cert_12.json"), encoding="utf-8"))
    if a.level == "clip":
        print("  [클립 단위 판정] 영상 1건 = 판정 1건 "
              "— TC8 군중혼잡은 정의 불가로 제외\n")

    rows, npass, ntot = [], 0, 0
    # 판정 단위(frame/clip) 칼럼은 뺀다 — 시험 현장에서 볼 필요가 없고 PASS/FAIL 과 이름이 겹친다.
    # TN 을 넣어 TP+FP+FN+TN = 판정대상 이 눈으로 맞게 한다.
    print(f"{'ID':5s} {'항목':16s} {'대상':>8s} {'TP':>6s} {'FP':>5s} {'FN':>5s} {'TN':>6s} "
          f"{'P':>7s} {'R':>7s} {'F1(점)':>8s} {'판정':>5s}")
    print("─" * 88)
    for it in spec["items"]:
        if it["folder"] in skip:
            print(f"{it['tc']:5s} {it['folder']:16s} {'(클립 판정 정의 없음 — 제외)':>8s}")
            continue
        p = os.path.join(a.root, it["folder"], f"{it['prefix']}_f1score{sfx}.csv")
        if not os.path.exists(p):
            print(f"{it['tc']:5s} {it['folder']:16s} {'(미실행)':>8s}")
            rows.append([it["tc"], it["folder"], "", "", "", "", "", "", "", "", "미실행"])
            continue
        r = next(csv.DictReader(open(p, encoding="utf-8-sig")))
        n = int(r["TP"]) + int(r["FP"]) + int(r["FN"]) + int(r["TN"])
        ntot += 1
        npass += r["판정"] == "PASS"
        print(f"{it['tc']:5s} {it['folder']:16s} {n:8d} "
              f"{r['TP']:>6s} {r['FP']:>5s} {r['FN']:>5s} {r['TN']:>6s} "
              f"{float(r['Precision']):7.4f} {float(r['Recall']):7.4f} "
              f"{float(r['F1(점)']):8.2f} {r['판정']:>5s}")
        rows.append([it["tc"], it["folder"], n, r["TP"], r["FP"], r["FN"],
                     r["TN"], r["Precision"], r["Recall"], r["F1(점)"], r["판정"]])
    print("─" * 88)
    print(f"  기준 90점 이상: {npass}/{ntot} 항목" + ("  → 전 항목 PASS" if npass == ntot and ntot else ""))

    out = os.path.join(a.root, f"SUMMARY{sfx}.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["시험항목ID", "항목", "판정대상", "TP", "FP", "FN", "TN",
                    "Precision", "Recall", "F1(점)", "판정"])
        w.writerows(rows)
    print(f"  [저장] {out}")


if __name__ == "__main__":
    main()
