# TC8 crowding — 시험 결과 로그

## 항목 정보
- 항목명: 군중 혼잡 탐지
- 모델 식별자: CLIP_EBC_trunk_b1_single.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: crowding/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 density_sum · 임계값 55.48711944016168

## 추론 정보
- 시작: 2026-10-06T12:07:16
- 종료: 2026-10-06T12:22:05
- 총 소요: 888.9 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.11 영상/s  (8.89 s/영상)

## 데이터 구성
- 판정 대상: 1000건
- 이상(양성): 87건
- 정상(음성): 913건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 96.00점**  (기준 ≥90 → **PASS**)
- Precision: 0.9545   Recall: 0.9655
- TP 84 / FP 4 / FN 3 / TN 909

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1920x1080,1920x1440 (원본), 모델 입력 224x224 슬라이딩 윈도우 (CLIP-EBC)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 4건
- 미탐(FN): 3건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | TTA_016.mp4#60 |
| 오탐 | TTA_020.mp4#540 |
| 오탐 | TTA_035.mp4#120 |
| 오탐 | TTA_049.mp4#480 |
| 미탐 | TTA_003.mp4#540 |
| 미탐 | TTA_009.mp4#60 |
| 미탐 | TTA_047.mp4#540 |
