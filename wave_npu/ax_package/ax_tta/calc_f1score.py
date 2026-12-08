#!/usr/bin/env python3
"""TC8 집계 — 카테고리별 TP/FP/FN → P·R·F1 → Macro F1. **프레임 단위**.

합의서 TC8 시험절차 ④⑤⑥⑦.
각 카테고리는 **자기 100건(이벤트 50 + 정상 50)** 안에서 집계한다.

판정 단위
  정답(`이벤트구간_sec`)이 애초에 클립 안의 **구간(시작~끝)** 으로 주어지므로,
  집계도 같은 해상도인 프레임에서 한다. 영상 1건을 한 비트로 뭉개면 15초 중
  한 프레임만 맞혀도 정답 처리가 되어 재현율이 포화된다.

    정답 양성 프레임  이벤트 구간 안의 프레임            (정상 영상은 전 프레임 음성)
    예측 양성 프레임  평활 점수가 임계값 이상인 프레임   (`탐지구간_프레임`)

    TP_c  정답 구간 안에서 탐지한 프레임 수
    FP_c  정답 구간 밖에서 탐지한 프레임 수       ← 오검출(정상 영상 전체 + 양성 영상의 구간 밖)
    FN_c  정답 구간 안인데 탐지 못한 프레임 수
    Macro F1 = Σ F1_c / 4
    분모가 0 인 지표는 0 으로 처리한다(합의서 예외사항).

구간→프레임 변환은 `이벤트구간_sec` 의 초를 예측 CSV 의 `fps` 로 환산한다
(a = round(시작×fps), b = round(끝×fps), 양끝 포함, [0, 프레임수-1] 로 자른다).

클립 단위(영상 1건 = 판정 1건) 수치는 **참고로 병기**한다 — 03361(12종)은 클립이
본 판정이고 프레임이 참고다. 둘을 혼동하지 말 것.

TC9 가 이 결과의 TP·FN 을 그대로 재사용한다 → `*_percat.csv` 로 따로 남긴다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

CATS = ["falldown", "fire", "smoke", "intrusion"]
KO = {"falldown": "쓰러짐", "fire": "화재", "smoke": "연기", "intrusion": "침입"}


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def spans_frame(s):
    """'12-37;60-88' → [(12, 37), (60, 88)]"""
    return [tuple(int(v) for v in seg.split("-")) for seg in (s or "").split(";") if seg]


def spans_sec(s, fps, n):
    """'8.292-15.042' → 프레임 구간. 양끝 포함, 영상 길이로 자른다."""
    out = []
    for seg in (s or "").split(";"):
        if not seg:
            continue
        a, _, b = seg.partition("-")
        i, j = int(round(float(a) * fps)), int(round(float(b) * fps))
        i, j = max(0, i), min(n - 1, j)
        if j >= i:
            out.append((i, j))
    return out


def mask(spans, n):
    m = bytearray(n)
    for a, b in spans:
        for i in range(a, b + 1):
            m[i] = 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--percat", required=True)
    ap.add_argument("--errors", default=None)
    ap.add_argument("--runinfo", default=None)
    ap.add_argument("--perclip", default=None, help="영상별 프레임 TP/FP/FN 내역")
    a = ap.parse_args()

    gt = {(r["category"], r["clip"]): r for r in read_csv(a.gt)}
    pr = {(r["category"], r["clip"]): r for r in read_csv(a.infer)}

    miss = [k for k in gt if k not in pr]
    extra = [k for k in pr if k not in gt]
    if miss or extra:
        raise SystemExit(f"[오류] 정답/예측 집합 불일치 — 정답에만 {len(miss)}건, "
                         f"예측에만 {len(extra)}건\n  예: {(miss or extra)[:3]}")
    if "이벤트구간_sec" not in next(iter(gt.values())):
        raise SystemExit("[오류] 정답 시트에 '이벤트구간_sec' 열이 없다 — 프레임 집계를 할 수 없다.\n"
                         "       `python wave_npu/build_ax400.py` 로 정답 시트를 다시 만들 것")
    if "탐지구간_프레임" not in next(iter(pr.values())):
        raise SystemExit("[오류] 예측 CSV 에 '탐지구간_프레임' 열이 없다 — 옛 형식이다.\n"
                         "       `infer_step1.py` 를 다시 돌릴 것")

    rows, f1s, errs, clips = [], [], [], []
    tot_tp = tot_fn = 0
    cmacro = []
    for c in CATS:
        tp = fp = fn = tn = 0
        ctp = cfp = cfn = ctn = 0
        for (cc, clip), g in sorted(gt.items()):
            if cc != c:
                continue
            p = pr[(cc, clip)]
            n = int(p["프레임수"])
            fps = float(p["fps"])
            gm = mask(spans_sec(g["이벤트구간_sec"], fps, n), n) if g["label"] == "1" else bytearray(n)
            pm = mask(spans_frame(p["탐지구간_프레임"]), n)
            t = sum(1 for i in range(n) if gm[i] and pm[i])
            f = sum(1 for i in range(n) if not gm[i] and pm[i])
            m = sum(1 for i in range(n) if gm[i] and not pm[i])
            tp += t
            fp += f
            fn += m
            tn += n - t - f - m
            clips.append(dict(category=c, clip=clip, label=g["label"], 프레임수=n,
                              정답양성프레임=sum(gm), 탐지프레임=sum(pm),
                              TP=t, FP=f, FN=m, TN=n - t - f - m))
            if f or m:
                errs.append((c, clip, "FP(오검출)" if f and not m else
                             "FN(미검출)" if m and not f else "FP+FN", f, m, n))
            # 클립 단위 참고
            y, ph = int(g["label"]), int(p["탐지여부"])
            ctp += y and ph
            cfp += (not y) and ph
            cfn += y and (not ph)
            ctn += (not y) and (not ph)
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        cP = ctp / (ctp + cfp) if ctp + cfp else 0.0
        cR = ctp / (ctp + cfn) if ctp + cfn else 0.0
        cF = 2 * cP * cR / (cP + cR) if cP + cR else 0.0
        f1s.append(F)
        cmacro.append(cF)
        tot_tp += tp
        tot_fn += fn
        rows.append(dict(category=c, 한글=KO[c], 판정대상프레임=tp + fp + fn + tn,
                         정답이벤트프레임=tp + fn, TP=tp, FP=fp, FN=fn, TN=tn,
                         Precision=round(P, 4), Recall=round(R, 4), F1=round(F, 4),
                         참고_클립F1=round(cF, 4), 참고_클립TP=ctp, 참고_클립FP=cfp,
                         참고_클립FN=cfn, 참고_클립TN=ctn))

    macro = sum(f1s) / len(CATS)
    verdict = "PASS" if macro >= 0.90 else "FAIL"

    print("  판정 단위: 프레임 (정답 = 이벤트 구간 시작~끝)")
    print("  " + "카테고리".ljust(12) + "한글".rjust(6) + "판정대상".rjust(10)
          + "이벤트".rjust(9) + "TP".rjust(8) + "FP".rjust(7) + "FN".rjust(7)
          + "P".rjust(9) + "R".rjust(9) + "F1".rjust(9))
    print("  " + "-" * 96)
    for r in rows:
        print(f"  {r['category']:12s}{r['한글']:>6s}{r['판정대상프레임']:>10,d}"
              f"{r['정답이벤트프레임']:>9,d}{r['TP']:>8,d}{r['FP']:>7,d}{r['FN']:>7,d}"
              f"{r['Precision']:>9.4f}{r['Recall']:>9.4f}{r['F1']:>9.4f}")
    print("  " + "-" * 96)
    print(f"  Macro F1 = ({' + '.join(f'{x:.4f}' for x in f1s)}) / 4 = **{macro:.4f}**"
          f"  (기준 0.90)  → {verdict}")
    print(f"  [참고] 클립 단위 Macro F1 {sum(cmacro) / len(CATS):.4f} "
          f"({', '.join(f'{c}={x:.4f}' for c, x in zip(CATS, cmacro))})")

    with open(a.percat, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["지표", "값", "기준", "판정"])
        w.writerow(["Macro F1", f"{macro:.4f}", "≥0.90", verdict])
        for r in rows:
            w.writerow([f"F1_{r['category']}", f"{r['F1']:.4f}", "-", "-"])
        w.writerow(["참고: 클립 단위 Macro F1", f"{sum(cmacro) / len(CATS):.4f}", "-", "-"])
    if a.perclip:
        with open(a.perclip, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(clips[0]))
            w.writeheader()
            w.writerows(clips)
    if a.errors:
        with open(a.errors, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["category", "clip", "구분", "FP프레임", "FN프레임", "전체프레임"])
            w.writerows(errs)
    if a.runinfo:
        json.dump({"macro_f1": round(macro, 4), "판정": verdict, "판정단위": "프레임",
                   "카테고리별": rows,
                   "정답이벤트프레임_총": tot_tp + tot_fn, "탐지_총": tot_tp, "미탐_총": tot_fn,
                   "참고_클립_macro_f1": round(sum(cmacro) / len(CATS), 4)},
                  open(a.runinfo, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out} / {a.percat}"
          + (f" / {a.perclip}" if a.perclip else "")
          + (f" / {a.errors}" if a.errors else ""))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
