#!/usr/bin/env bash
# TTA-26-03036 TC9 탐지 재현율(Recall) — 시험절차 ①~⑤
#   합의서 TC9 "반복시험 횟수" 란: TC8 평가 결과에서 산출된 TP, FN 값을 재사용할 수 있다.
#   → 재추론하지 않고 TC8 의 카테고리별 TP·FN 을 합산한다.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
P=TC09_detection_recall
SRC="$ROOT/TC08_detection_f1/TC08_detection_f1_percat.csv"

echo "[TC09] 탐지 재현율 (Recall)"
if [ ! -f "$SRC" ]; then
  echo "  [!] TC8 산출물이 없다: $SRC"
  echo "      먼저 TC08_detection_f1/run_TC08_detection_f1.sh 를 실행할 것"
  exit 1
fi
python3 "$ROOT/calc_recall.py" --percat "$SRC" --out ${P}_recall.csv --runinfo ${P}_run_info.json
