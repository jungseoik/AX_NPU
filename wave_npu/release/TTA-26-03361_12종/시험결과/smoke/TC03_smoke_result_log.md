# TC3 smoke — 시험 결과 로그

## 항목 정보
- 항목명: 연기 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: smoke/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 topmean_margin · 임계값 -0.008781060728158136

## 추론 정보
- 시작: 2026-10-06T10:38:26
- 종료: 2026-10-06T11:06:30
- 총 소요: 1684.1 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.06 영상/s  (16.84 s/영상)

## 데이터 구성
- 판정 대상: 23971건
- 이상(양성): 16661건
- 정상(음성): 7310건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 90.56점**  (기준 ≥90 → **PASS**)
- Precision: 0.9980   Recall: 0.8288
- TP 13809 / FP 27 / FN 2852 / TN 7283

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1108x828,1280x720 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 27건
- 미탐(FN): 2852건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | smoke_neg_28.mp4#65 |
| 오탐 | smoke_neg_28.mp4#66 |
| 오탐 | smoke_neg_28.mp4#67 |
| 오탐 | smoke_neg_28.mp4#68 |
| 오탐 | smoke_neg_28.mp4#69 |
| 오탐 | smoke_neg_28.mp4#70 |
| 오탐 | smoke_neg_28.mp4#71 |
| 오탐 | smoke_neg_28.mp4#72 |
| 오탐 | smoke_neg_28.mp4#73 |
| 오탐 | smoke_pos_13.mp4#0 |
| 미탐 | smoke_pos_1.mp4#10 |
| 미탐 | smoke_pos_1.mp4#11 |
| 미탐 | smoke_pos_1.mp4#12 |
| 미탐 | smoke_pos_1.mp4#13 |
| 미탐 | smoke_pos_1.mp4#14 |
| 미탐 | smoke_pos_1.mp4#15 |
| 미탐 | smoke_pos_1.mp4#16 |
| 미탐 | smoke_pos_1.mp4#17 |
| 미탐 | smoke_pos_1.mp4#18 |
| 미탐 | smoke_pos_1.mp4#19 |
| … | 전체는 errors.csv (2879건) |
