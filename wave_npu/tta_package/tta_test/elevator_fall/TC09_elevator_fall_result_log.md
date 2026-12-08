# TC9 elevator_fall — 시험 결과 로그

## 항목 정보
- 항목명: 엘리베이터 내 쓰러짐 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: elevator_fall/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 mean_margin · 임계값 0.07324580422469547

## 추론 정보
- 시작: 2026-10-06T12:22:07
- 종료: 2026-10-06T12:56:50
- 총 소요: 2083.0 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.05 영상/s  (20.83 s/영상)

## 데이터 구성
- 판정 대상: 29551건
- 이상(양성): 8431건
- 정상(음성): 21120건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 92.26점**  (기준 ≥90 → **PASS**)
- Precision: 0.9032   Recall: 0.9429
- TP 7950 / FP 852 / FN 481 / TN 20268

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1920x1080,352x240 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 852건
- 미탐(FN): 481건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | elv_falldown_10.mp4#293 |
| 오탐 | elv_falldown_10.mp4#294 |
| 오탐 | elv_falldown_10.mp4#295 |
| 오탐 | elv_falldown_10.mp4#296 |
| 오탐 | elv_falldown_10.mp4#297 |
| 오탐 | elv_falldown_10.mp4#298 |
| 오탐 | elv_falldown_10.mp4#7 |
| 오탐 | elv_falldown_13.mp4#268 |
| 오탐 | elv_falldown_13.mp4#269 |
| 오탐 | elv_falldown_13.mp4#270 |
| 미탐 | elv_falldown_1.mp4#246 |
| 미탐 | elv_falldown_1.mp4#247 |
| 미탐 | elv_falldown_1.mp4#248 |
| 미탐 | elv_falldown_1.mp4#249 |
| 미탐 | elv_falldown_1.mp4#51 |
| 미탐 | elv_falldown_1.mp4#52 |
| 미탐 | elv_falldown_1.mp4#53 |
| 미탐 | elv_falldown_13.mp4#34 |
| 미탐 | elv_falldown_13.mp4#35 |
| 미탐 | elv_falldown_13.mp4#36 |
| … | 전체는 errors.csv (1333건) |
