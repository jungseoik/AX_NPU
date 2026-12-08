#!/usr/bin/env bash
# TTA-26-03361 TC08 군중 혼잡 탐지 — 시험절차 2~5번
#   2. dataset/ 의 평가용 영상 100건을 시험대상 모델에 일괄 입력
#   3. 추론 결과를 TC08_crowding_infer.csv 로 저장
#   4. 공용 calc_f1score.py 가 정답과 대조해 TP/FP/FN/TN 집계
#   5. F1-score 를 TC08_crowding_f1score.csv 로 저장
#
# ★ 산출물·정답 파일명은 모두 `TC08_crowding_` 접두어가 붙어 12개 항목이 파일명만으로 구분된다
#   (성적서 증적 첨부 시 혼동 방지). 집계 스크립트는 12종이 **내용 동일**이라 루트에 1개만 둔다.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
P=TC08_crowding

echo "[TC08] 군중 혼잡 탐지"
python3 "$ROOT/infer_tta.py" --item crowding --root "$ROOT" --out ${P}_infer.csv
python3 "$ROOT/calc_f1score.py" --infer ${P}_infer.csv --gt ${P}_Ground_Truth.csv \
        --out ${P}_f1score.csv --item crowding --prefix ${P} \
        --config "$ROOT/config/crowding.json" --runinfo ${P}_run_info.json
