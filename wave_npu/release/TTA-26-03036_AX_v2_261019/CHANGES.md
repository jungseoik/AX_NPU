# TTA-26-03036 AX 패키지 v2 (2026-10-19)

원본 `../TTA-26-03036_AX/` (2026-10-13) 대비 **code zip 안의 파일 2개만** 바뀌었다.
dataset zip 은 원본과 동일(하드링크, md5 동일). 상세 diff 는 `ax_tta_tc10_preflight.diff`.

| 파일 | 변경 |
|---|---|
| `ax_tta/e2e_latency.py` | TC10 경보 조건을 `tta_ax_3.json` 기재대로 맞춤 — 2차 판정(VQA)이 **yes 일 때만** 경보(T_alarm). no 이면 재생을 이어가고 다음 분석 프레임에서 1차 통과 시 다시 묻는다. `TC10_e2e_latency_log.csv` 에 `최초1차통과시각_s`·`2차판정횟수`·`2차판정응답` 열 추가 |
| `ax_tta/preflight.py` | `env_info.log` 5절의 임계값 산정 관련 문단(5줄) 삭제 |

- `CHECKSUMS.md5`(모델·설정)·`DATASET_SHA256.txt`(데이터·정답·설정) 대상 파일은 바뀌지 않았다 → 재생성 불필요.
- 이 서버에는 NPU 가 없어 실행 검증은 하지 않았다(문법 검사만 통과). NPU 서버에서 `preflight.py` → `run_all.sh` 로 확인할 것.
- 10/13 실행 결과(`ax_runs/20261013_프레임단위_구임계값/`)는 이전 임계값 기준이라 이 패키지 수치가 아니다 — NPU 서버에서 재실행해 확정한다.
