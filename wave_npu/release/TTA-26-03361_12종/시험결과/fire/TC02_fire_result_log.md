# TC2 fire — 시험 결과 로그

## 항목 정보
- 항목명: 화재 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: fire/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 zmean_margin · 임계값 1.4208992456732548

## 추론 정보
- 시작: 2026-10-06T10:10:33
- 종료: 2026-10-06T10:38:23
- 총 소요: 1670.7 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.06 영상/s  (16.71 s/영상)

## 데이터 구성
- 판정 대상: 23929건
- 이상(양성): 16174건
- 정상(음성): 7755건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 98.74점**  (기준 ≥90 → **PASS**)
- Precision: 0.9985   Recall: 0.9765
- TP 15794 / FP 23 / FN 380 / TN 7732

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1108x828,1280x720 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 23건
- 미탐(FN): 380건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | fire_neg_2.mp4#96 |
| 오탐 | fire_neg_2.mp4#97 |
| 오탐 | fire_pos_11.mp4#22 |
| 오탐 | fire_pos_12.mp4#30 |
| 오탐 | fire_pos_12.mp4#31 |
| 오탐 | fire_pos_15.mp4#13 |
| 오탐 | fire_pos_19.mp4#36 |
| 오탐 | fire_pos_19.mp4#37 |
| 오탐 | fire_pos_2.mp4#31 |
| 오탐 | fire_pos_20.mp4#28 |
| 미탐 | fire_pos_10.mp4#36 |
| 미탐 | fire_pos_10.mp4#37 |
| 미탐 | fire_pos_12.mp4#52 |
| 미탐 | fire_pos_12.mp4#53 |
| 미탐 | fire_pos_12.mp4#54 |
| 미탐 | fire_pos_12.mp4#55 |
| 미탐 | fire_pos_12.mp4#56 |
| 미탐 | fire_pos_12.mp4#57 |
| 미탐 | fire_pos_12.mp4#58 |
| 미탐 | fire_pos_12.mp4#59 |
| … | 전체는 errors.csv (403건) |
