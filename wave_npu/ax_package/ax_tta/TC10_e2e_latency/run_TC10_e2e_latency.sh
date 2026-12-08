#!/usr/bin/env bash
# TTA-26-03036 TC10 E2E 탐지·알림 지연시간 — 시험절차 ①~⑦
#   영상을 원본 프레임레이트로 재생 → Step1(PE/NPU) → Step2(Qwen3-VL 2B/NPU) → 경보 시각 기록
#   10회 반복 후 산술평균이 8,000 ms 이하인지 판정
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
P=TC10_e2e_latency

echo "[TC10] E2E 탐지·알림 지연시간"
python3 "$ROOT/e2e_latency.py" --root "$ROOT" \
        --targets ${P}_targets.csv --out ${P}_result.csv \
        --log ${P}_log.csv --runinfo ${P}_run_info.json
