#!/usr/bin/env python3
"""TC8·TC9·TC10 결과를 한 표로 모아 SUMMARY.csv 로 저장한다."""
from __future__ import annotations

import argparse
import csv
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    spec = json.load(open(os.path.join(root, "tta_ax_3.json"), encoding="utf-8"))

    rows = []
    for it in spec["items"]:
        d = os.path.join(root, it["folder"])
        ri = os.path.join(d, f"{it['prefix']}_run_info.json")
        val = verdict = "-"
        if os.path.exists(ri):
            j = json.load(open(ri, encoding="utf-8"))
            verdict = j.get("판정", "-")
            if "macro_f1" in j:
                val = f"{j['macro_f1']:.4f}"
            elif "recall" in j:
                val = f"{j['recall']:.4f}"
            elif "평균_ms" in j:
                val = f"{j['평균_ms']:.1f} ms"
        else:
            verdict = "(미실행)"
        base = f"{it['기준']}" + (" 이하" if it.get("비교") == "이하" else " 이상")
        rows.append(dict(ID=it["tc"], 항목=it["항목"], 지표=it["지표"],
                         값=val, 기준=base, 판정=verdict))

    w = f"  {'ID':<6s}{'항목':<34s}{'지표':<22s}{'값':>12s}{'기준':>12s}{'판정':>8s}"
    print(w)
    print("  " + "-" * 94)
    for r in rows:
        print(f"  {r['ID']:<6s}{r['항목']:<34s}{r['지표']:<22s}{r['값']:>12s}"
              f"{r['기준']:>12s}{r['판정']:>8s}")
    print("  " + "-" * 94)
    ok = sum(1 for r in rows if r["판정"] == "PASS")
    print(f"  합격: {ok}/{len(rows)} 항목" + ("  → 전 항목 PASS" if ok == len(rows) else ""))

    out = os.path.join(root, "SUMMARY.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"  [저장] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
