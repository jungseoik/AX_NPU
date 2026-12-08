#!/usr/bin/env python3
"""infer.csv 와 Ground_Truth.csv 대조 → TP/FP/FN 집계 → F1-score (시험절차 4·5번).

산출물
  f1score.csv    항목·TP·FP·FN·TN·P·R·F1·기준·판정
  result_log.md  TTA 담당자와 합의한 결과 로그 항목 전부
  errors.csv     오탐(FP)·미탐(FN) 목록

F1 = 2PR/(P+R),  P = TP/(TP+FP),  R = TP/(TP+FN)  — 합의서 산정식 그대로.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import socket
import subprocess


def load(path, want_label=True):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["id"]: int(r["label"]) for r in rows} if want_label else [r["id"] for r in rows]


def ver(m):
    try:
        return subprocess.run(
            ["python3", "-c", f"import {m};print({m}.__version__)"],
            capture_output=True, text=True, timeout=20).stdout.strip() or "(미확인)"
    except Exception:
        return "(미확인)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--item", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--runinfo", default="", help="추론 단계가 남긴 run_info.json")
    ap.add_argument("--suffix", default="", help="부가 산출물 파일명 꼬리표(예: _clip)")
    ap.add_argument("--prefix", default="", help="TC 구분 접두어(예: TC01_fall) — 증적 혼동 방지")
    a = ap.parse_args()

    pred, gt = load(a.infer), load(a.gt)
    miss, extra = set(gt) - set(pred), set(pred) - set(gt)
    if miss or extra:
        raise SystemExit(f"[오류] 정답과 추론의 판정 대상이 다르다 "
                         f"(정답에만 {len(miss)}건, 추론에만 {len(extra)}건)")

    tp = [k for k in gt if gt[k] == 1 and pred[k] == 1]
    fp = [k for k in gt if gt[k] == 0 and pred[k] == 1]
    fn = [k for k in gt if gt[k] == 1 and pred[k] == 0]
    tn = [k for k in gt if gt[k] == 0 and pred[k] == 0]
    P = len(tp) / (len(tp) + len(fp)) if tp or fp else 0.0
    R = len(tp) / (len(tp) + len(fn)) if tp or fn else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    score = round(100 * F, 2)
    verdict = "PASS" if score >= 90 else "FAIL"
    d = os.path.dirname(os.path.abspath(a.out))

    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1(점)", "기준", "판정"])
        w.writerow([a.item, len(tp), len(fp), len(fn), len(tn),
                    round(P, 4), round(R, 4), score, "≥90", verdict])

    pre = (a.prefix + "_") if a.prefix else ""
    ep = os.path.join(d, f"{pre}errors{a.suffix}.csv")
    with open(ep, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["구분", "id", "정답", "추론"])
        w.writerows([["오탐(FP)", k, 0, 1] for k in sorted(fp)])
        w.writerows([["미탐(FN)", k, 1, 0] for k in sorted(fn)])

    cfg = json.load(open(a.config, encoding="utf-8")) if a.config and os.path.exists(a.config) else {}
    ri = json.load(open(a.runinfo, encoding="utf-8")) if a.runinfo and os.path.exists(a.runinfo) else {}
    L = [
        f"# {cfg.get('tc', '')} {a.item} — 시험 결과 로그", "",
        "## 항목 정보",
        f"- 항목명: {ri.get('name', a.item)}",
        f"- 모델 식별자: {cfg.get('model', '-')}  (md5 는 env_info.log 참조)",
        f"- 데이터셋명: {a.item}/dataset/  (영상 {ri.get('n_videos', '-')}건)",
        f"- 평가 방식: {cfg.get('level', '-')} 레벨 · 규칙 {cfg.get('rule', '-')}"
        f" · 임계값 {cfg.get('thr', '-')}" + (f" · K {cfg['k']}" if "k" in cfg else ""),
        "", "## 추론 정보",
        f"- 시작: {ri.get('start', '-')}",
        f"- 종료: {ri.get('end', '-')}",
        f"- 총 소요: {ri.get('elapsed_s', '-')} 초",
        f"- NPU: {ri.get('npu', '-')}   (GPU 미사용 — 추론 전량 NPU)",
        f"- 호스트: {ri.get('host', socket.gethostname())}",
        f"- 처리 속도: {ri.get('speed', '-')}",
        "", "## 데이터 구성",
        f"- 판정 대상: {len(gt)}건",
        f"- 이상(양성): {len(tp) + len(fn)}건",
        f"- 정상(음성): {len(fp) + len(tn)}건",
        f"- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조",
        "", "## 평가 결과",
        f"- **F1-score: {score:.2f}점**  (기준 ≥90 → **{verdict}**)",
        f"- Precision: {P:.4f}   Recall: {R:.4f}",
        f"- TP {len(tp)} / FP {len(fp)} / FN {len(fn)} / TN {len(tn)}",
        "", "## 실행 환경",
        f"- OS: {ri.get('os', '-')}",
        f"- 커널: {platform.release()} ({platform.machine()})",
        f"- python: {platform.python_version()}",
        f"- qbruntime: {ver('qbruntime')}   numpy: {ver('numpy')}   torch: {ver('torch')}",
        f"- opencv: {ver('cv2')}   onnxruntime: {ver('onnxruntime')}",
        f"- 입력 해상도: {ri.get('resolutions', '-')} (원본), 모델 입력 {ri.get('model_input', '-')}",
        f"- 샘플링: {ri.get('sampling', '전 프레임')}",
        "", "## 오탐 / 미탐",
        f"- 오탐(FP): {len(fp)}건",
        f"- 미탐(FN): {len(fn)}건",
        f"- 목록 파일: errors.csv",
    ]
    if fp[:10] or fn[:10]:
        L += ["", "| 구분 | id |", "|---|---|"]
        L += [f"| 오탐 | {k} |" for k in sorted(fp)[:10]]
        L += [f"| 미탐 | {k} |" for k in sorted(fn)[:10]]
        if len(fp) + len(fn) > 20:
            L.append(f"| … | 전체는 errors.csv ({len(fp)+len(fn)}건) |")
    open(os.path.join(d, f"{pre}result_log{a.suffix}.md"), "w",
         encoding="utf-8").write("\n".join(L) + "\n")

    print(f"  판정대상 {len(gt)}건  TP{len(tp)} FP{len(fp)} FN{len(fn)} TN{len(tn)}")
    print(f"  P {P:.4f}  R {R:.4f}  **F1 {score:.2f}점**  → {verdict} (기준 90)")
    print(f"  [저장] {a.out} / {pre}result_log{a.suffix}.md / {pre}errors{a.suffix}.csv")


if __name__ == "__main__":
    main()
