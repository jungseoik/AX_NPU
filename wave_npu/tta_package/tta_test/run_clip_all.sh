#!/usr/bin/env bash
# TTA-26-03361 — **클립(영상) 단위 판정 표** 생성 (보조)
#
# 메인(`run_all.sh`)과 별개다. 메인이 남긴 프레임 점수(`scores.csv`)에 클립 판정 규칙만
# 다시 걸어 영상 1건 = 판정 1건 짜리 표를 만든다. **NPU 를 쓰지 않아 수 초면 끝난다.**
#
#   합의서는 판정 단위를 명시하지 않는다("프레임"·"클립" 모두 0건 언급).
#   다만 시료를 "평가용 CCTV 영상 100건" 으로 적어 두어, 입회자가 영상 1건 = 판정 1건으로
#   읽을 수 있다. 그 요구가 나오면 이 스크립트 결과를 제출한다.
#
# 전제: `./run_all.sh` 를 먼저 돌려 각 항목에 scores.csv 가 있어야 한다.
#
# 사용법
#   ./run_clip_all.sh            대상 11종
#   ./run_clip_all.sh fall fire  지정한 항목만
#
# 제외: TC8 군중혼잡 — 정답이 "영상 x 분" 프레임 한 장씩이라 클립 단위가 정의되지 않는다.
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
export PYTHONUNBUFFERED=1

ITEMS=("$@")
if [ ${#ITEMS[@]} -eq 0 ]; then
  mapfile -t ITEMS < <(python3 -c "
import json
skip={'crowding'}
print('\n'.join(i['folder'] for i in json.load(open('tta_cert_12.json'))['items']
                if i['folder'] not in skip))")
fi

echo
echo "################################################################"
echo "#  TTA-26-03361  클립(영상) 단위 판정 — 보조 표"
echo "#  항목: ${ITEMS[*]}"
echo "#  (NPU 미사용 — run_all.sh 가 남긴 scores.csv 로 재판정)"
echo "################################################################"

FAILED=()
for it in "${ITEMS[@]}"; do
  echo
  python3 clip_judge.py --item "$it" --root "$ROOT" || FAILED+=("$it")
done

echo
echo "================================================================"
python3 summarize.py --root "$ROOT" --level clip
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "  [!] 실패 항목: ${FAILED[*]}"
  exit 1
fi
