#!/usr/bin/env python3
"""TC9 집계 — 전체 정답 이벤트 기준 Recall. **프레임 단위**.

합의서 TC9 시험절차 ③④⑤ + "반복시험 횟수" 란의 명시:
    "TC8 평가 결과에서 산출된 TP, FN 값을 재사용할 수 있다."
→ 재추론하지 않고 TC8 의 카테고리별 TP·FN 을 합산한다.

TC8 이 프레임 단위로 집계하므로 여기 TP·FN 도 프레임 수다. 정답 이벤트가
`이벤트구간_sec`(클립 안의 시작~끝)로 주어져 있어 "정답 이벤트 전체"는
그 구간들의 프레임 합이 된다 — 4종 × 이벤트 50건의 구간 전체.

    Recall = TP / (TP + FN)       분모가 0 이면 0 으로 처리(합의서 예외사항)

카테고리별 Recall 도 함께 찍는다(합의서는 단일 통합값이 기준).
"""
from __future__ import annotations

import argparse
import csv
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--percat", required=True, help="TC8 이 낸 카테고리별 TP/FP/FN CSV")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runinfo", default=None)
    a = ap.parse_args()

    with open(a.percat, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    tp = sum(int(r["TP"]) for r in rows)
    fn = sum(int(r["FN"]) for r in rows)
    recall = tp / (tp + fn) if tp + fn else 0.0
    verdict = "PASS" if recall >= 0.90 else "FAIL"

    print("  판정 단위: 프레임 (정답 = 이벤트 구간 시작~끝)")
    print(f"  {'카테고리':12s}{'정답이벤트프레임':>16s}{'TP':>9s}{'FN':>8s}{'Recall':>10s}")
    print("  " + "-" * 58)
    for r in rows:
        t, n = int(r["TP"]), int(r["FN"])
        print(f"  {r['category']:12s}{t + n:>16,d}{t:>9,d}{n:>8,d}"
              f"{(t / (t + n) if t + n else 0):>10.4f}")
    print("  " + "-" * 58)
    print(f"  {'합계':12s}{tp + fn:>16,d}{tp:>9,d}{fn:>8,d}{recall:>10.4f}")
    print(f"\n  Recall = {tp} / ({tp} + {fn}) = **{recall:.4f}**  (기준 0.90)  → {verdict}")

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["지표", "TP", "FN", "전체정답이벤트프레임", "값", "기준", "판정"])
        w.writerow(["Recall", tp, fn, tp + fn, f"{recall:.4f}", "≥0.90", verdict])
        for r in rows:
            t, n = int(r["TP"]), int(r["FN"])
            w.writerow([f"Recall_{r['category']}", t, n, t + n,
                        f"{(t / (t + n) if t + n else 0):.4f}", "-", "-"])
    if a.runinfo:
        json.dump({"recall": round(recall, 4), "TP": tp, "FN": fn, "판정단위": "프레임",
                   "전체정답이벤트프레임": tp + fn, "판정": verdict,
                   "카테고리별": {r["category"]: round(int(r["TP"]) /
                                 (int(r["TP"]) + int(r["FN"])), 4)
                                 if int(r["TP"]) + int(r["FN"]) else 0.0 for r in rows},
                   "출처": "TC8 산출물 재사용(합의서 TC9 반복시험 횟수란)"},
                  open(a.runinfo, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
