#!/usr/bin/env bash
# TTA-26-03036 TC8 재난 탐지 정확도(Macro F1) — 시험절차 ②~⑦
#   ② dataset/ 의 4종 × 100건을 시험대상 시스템에 일괄 입력
#   ③ 예측 결과(이벤트명·탐지 여부·탐지 시각·탐지 구간)를 TC08_detection_f1_infer.csv 로 저장
#   ④⑤⑥ 정답 이벤트 구간과 대조 → 카테고리별 프레임 TP/FP/FN → P·R·F1 → Macro F1
#   ⑦ Macro F1 ≥ 0.90 판정
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
P=TC08_detection_f1

echo "[TC08] 재난 탐지 정확도 (Macro F1)"
python3 "$ROOT/infer_step1.py" --root "$ROOT" --out ${P}_infer.csv --scores ${P}_scores.csv
python3 "$ROOT/calc_f1score.py" --infer ${P}_infer.csv --gt ${P}_Ground_Truth.csv \
        --out ${P}_f1score.csv --percat ${P}_percat.csv --errors ${P}_errors.csv \
        --runinfo ${P}_run_info.json --perclip ${P}_perclip.csv
