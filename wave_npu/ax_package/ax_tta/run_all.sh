#!/usr/bin/env bash
# TTA-26-03036 — TC8·TC9·TC10 전체 시험 실행 (메인 스크립트)
#
#   1) 사전점검 출력 → env_info.log        (각 TC 시험절차 ①)
#   2) TC8  Step1 일괄 추론(카테고리별 100건) → Macro F1
#   3) TC9  TC8 의 TP·FN 재사용 → Recall
#   4) TC10 실시간 재생 → Step1+Step2 → 경보 지연시간 10회 평균
#   5) 전체 집계 → SUMMARY.csv
#
# 사용법
#   ./run_all.sh                  전체 3종
#   ./run_all.sh TC08 TC10        지정한 항목만
#   TTA_DEVICE_IDS=0 ./run_all.sh NPU 카드 지정 (기본 0 = 1장, 합의서 기준)
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
export TTA_DEVICE_IDS="${TTA_DEVICE_IDS:-0}"
# 시험 입회자가 화면으로 같이 보는 자리다 — 버퍼링 때문에 진행률이 뭉쳐 나오지 않게 한다.
export PYTHONUNBUFFERED=1

ITEMS=("$@")
if [ ${#ITEMS[@]} -eq 0 ]; then
  mapfile -t ITEMS < <(python3 -c "
import json
print('\n'.join(i['tcid'] for i in json.load(open('tta_ax_3.json'))['items']))")
fi

echo
echo "################################################################"
echo "#  TTA-26-03036  재난대응 이상상황 탐지 — TC8·TC9·TC10 시험 실행"
echo "#  NPU 카드: TTA_DEVICE_IDS=$TTA_DEVICE_IDS"
echo "#  항목: ${ITEMS[*]}"
echo "################################################################"

python3 preflight.py --root "$ROOT" --out "$ROOT/env_info.log"

FAILED=()
for it in "${ITEMS[@]}"; do
  echo
  echo "================================================================"
  D=$(python3 -c "import json;print({i['tcid']:i['folder'] for i in json.load(open('tta_ax_3.json'))['items']}['$it'])")
  ( cd "$D" && ./run_${D}.sh ) || FAILED+=("$it")
done

echo
echo "================================================================"
python3 summarize.py --root "$ROOT"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "  [!] 실행 실패 항목: ${FAILED[*]}"
  exit 1
fi
