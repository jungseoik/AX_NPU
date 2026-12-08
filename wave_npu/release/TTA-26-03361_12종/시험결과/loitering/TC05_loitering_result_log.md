# TC5 loitering — 시험 결과 로그

## 항목 정보
- 항목명: 배회 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: loitering/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 mean_margin · 임계값 0.006759523081460161

## 추론 정보
- 시작: 2026-10-06T11:09:29
- 종료: 2026-10-06T11:30:25
- 총 소요: 1256.7 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.08 영상/s  (12.57 s/영상)

## 데이터 구성
- 판정 대상: 17957건
- 이상(양성): 7179건
- 정상(음성): 10778건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 94.52점**  (기준 ≥90 → **PASS**)
- Precision: 0.9135   Recall: 0.9792
- TP 7030 / FP 666 / FN 149 / TN 10112

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1280x720 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 666건
- 미탐(FN): 149건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | loitering_neg_12.mp4#0 |
| 오탐 | loitering_neg_12.mp4#1 |
| 오탐 | loitering_neg_12.mp4#10 |
| 오탐 | loitering_neg_12.mp4#100 |
| 오탐 | loitering_neg_12.mp4#101 |
| 오탐 | loitering_neg_12.mp4#102 |
| 오탐 | loitering_neg_12.mp4#103 |
| 오탐 | loitering_neg_12.mp4#104 |
| 오탐 | loitering_neg_12.mp4#105 |
| 오탐 | loitering_neg_12.mp4#106 |
| 미탐 | loitering_pos_10.mp4#103 |
| 미탐 | loitering_pos_10.mp4#104 |
| 미탐 | loitering_pos_10.mp4#105 |
| 미탐 | loitering_pos_10.mp4#106 |
| 미탐 | loitering_pos_10.mp4#107 |
| 미탐 | loitering_pos_10.mp4#108 |
| 미탐 | loitering_pos_10.mp4#109 |
| 미탐 | loitering_pos_10.mp4#110 |
| 미탐 | loitering_pos_10.mp4#111 |
| 미탐 | loitering_pos_10.mp4#112 |
| … | 전체는 errors.csv (815건) |
