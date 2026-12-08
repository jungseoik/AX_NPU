# TC10 escalator_fall — 시험 결과 로그

## 항목 정보
- 항목명: 에스컬레이터 내 쓰러짐 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: escalator_fall/dataset/  (영상 100건)
- 평가 방식: clip 레벨 · 규칙 iou_std · 임계값 -0.0823942052529139 · K 15

## 추론 정보
- 시작: 2026-10-06T12:56:53
- 종료: 2026-10-06T13:29:25
- 총 소요: 1951.9 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.05 영상/s  (19.52 s/영상)

## 데이터 구성
- 판정 대상: 100건
- 이상(양성): 40건
- 정상(음성): 60건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 91.36점**  (기준 ≥90 → **PASS**)
- Precision: 0.9024   Recall: 0.9250
- TP 37 / FP 4 / FN 3 / TN 56

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1280x720,1920x1080,960x480 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 4건
- 미탐(FN): 3건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | es_hardneg_1.mp4 |
| 오탐 | es_hardneg_2.mp4 |
| 오탐 | es_hardneg_5.mp4 |
| 오탐 | es_hardneg_7.mp4 |
| 미탐 | es_falldown_42.mp4 |
| 미탐 | es_falldown_43.mp4 |
| 미탐 | es_falldown_58.mp4 |
