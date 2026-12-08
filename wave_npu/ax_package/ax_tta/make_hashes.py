#!/usr/bin/env python3
"""시험 데이터 SHA-256 목록 생성 — 합의서 사전조건 "파일명·해시값을 시험 전 확정하여 기록".

  · 합의서 TC5 절차: "데이터셋 제출 항목의 해시값은 **SHA-256** 으로 한다"
  · 합의서 시험환경 기타사항: "학습 데이터셋과 분리, 파일명·해시값 사전 제출"

대상: dataset/ 평가영상 400건(이벤트·정상), 정답 시트, 동결 설정.
`preflight.py` 가 이 목록을 대조해 변조 여부를 확인한다.
"""
from __future__ import annotations

import argparse
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET_DIRS = ["dataset", "config"]
TARGET_FILES = ["TC08_detection_f1/TC08_detection_f1_Ground_Truth.csv",
                "TC10_e2e_latency/TC10_e2e_latency_targets.csv",
                "tta_ax_3.json"]


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect(root):
    out = []
    for d in TARGET_DIRS:
        base = os.path.join(root, d)
        for cur, _dirs, files in os.walk(base):
            for f in sorted(files):
                p = os.path.join(cur, f)
                out.append(os.path.relpath(p, root))
    for f in TARGET_FILES:
        if os.path.exists(os.path.join(root, f)):
            out.append(f)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="목록과 현재 파일을 대조만 한다")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    out = a.out or os.path.join(root, "DATASET_SHA256.txt")

    if a.check:
        bad = miss = n = 0
        for ln in open(out, encoding="utf-8"):
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            h, rel = ln.split("  ", 1)
            p = os.path.join(root, rel)
            n += 1
            if not os.path.exists(p):
                miss += 1
                print(f"  ★없음 {rel}")
            elif sha256(p) != h:
                bad += 1
                print(f"  ★불일치 {rel}")
        print(f"  SHA-256 대조 {n}건 — 불일치 {bad} / 없음 {miss}")
        return 1 if (bad or miss) else 0

    rels = collect(root)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# TTA-26-03036 TC8·TC9·TC10 시험 데이터 SHA-256\n")
        f.write("# 합의서 사전조건: 파일명·해시값 및 정답 라벨을 시험 전 확정하여 기록\n")
        f.write(f"# 항목 {len(rels)}건\n")
        for rel in rels:
            f.write(f"{sha256(os.path.join(root, rel))}  {rel}\n")
    vid = sum(1 for r in rels if r.endswith(".mp4"))
    print(f"  SHA-256 {len(rels)}건 기록 (영상 {vid}건)")
    print(f"  [저장] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
