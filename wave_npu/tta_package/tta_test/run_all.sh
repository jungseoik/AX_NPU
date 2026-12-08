#!/usr/bin/env bash
# TTA-26-03361 — 12종 전체 시험 실행 (메인 스크립트)
#
#   1) 사전점검 출력 → env_info.log     (시험절차 1번)
#   2) 항목별 일괄 추론 → infer.csv     (시험절차 2·3번)
#   3) 정답 대조·집계 → f1score.csv     (시험절차 4·5번)
#   4) 전체 집계 → SUMMARY.csv
#
# 사용법
#   ./run_all.sh                 전체 12종
#   ./run_all.sh fall fire       지정한 항목만
#   TTA_DEVICE_IDS=0 ./run_all.sh    NPU 카드 지정 (기본 0 = 1장, 합의서 기준)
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
print('\n'.join(i['folder'] for i in json.load(open('tta_cert_12.json'))['items']))")
fi

echo
echo "################################################################"
echo "#  TTA-26-03361  이상상황 12종 탐지 — 시험 실행"
echo "#  NPU 카드: TTA_DEVICE_IDS=$TTA_DEVICE_IDS"
echo "#  항목: ${ITEMS[*]}"
echo "################################################################"

python3 preflight.py --root "$ROOT" --out "$ROOT/env_info.log"

FAILED=()
for it in "${ITEMS[@]}"; do
  echo
  echo "================================================================"
  P=$(python3 -c "import json;print({i['folder']:i['prefix'] for i in json.load(open('tta_cert_12.json'))['items']}['$it'])")
  ( cd "$it" && ./run_${P}.sh ) || FAILED+=("$it")
done

echo
echo "================================================================"
python3 summarize.py --root "$ROOT"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "  [!] 실행 실패 항목: ${FAILED[*]}"
  exit 1
fi
