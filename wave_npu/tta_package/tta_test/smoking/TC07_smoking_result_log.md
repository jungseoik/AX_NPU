# TC7 smoking — 시험 결과 로그

## 항목 정보
- 항목명: 흡연 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: smoking/dataset/  (영상 100건)
- 평가 방식: clip 레벨 · 규칙 zmean_margin · 임계값 1.9999551115516856 · K 1

## 추론 정보
- 시작: 2026-10-07T15:13:55
- 종료: 2026-10-07T15:15:28
- 총 소요: 93.2 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 1.07 영상/s  (0.93 s/영상)

## 데이터 구성
- 판정 대상: 100건
- 이상(양성): 40건
- 정상(음성): 60건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 98.73점**  (기준 ≥90 → **PASS**)
- Precision: 1.0000   Recall: 0.9750
- TP 39 / FP 0 / FN 1 / TN 60

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1080x720,1280x720,1294x720,476x720,480x720,546x720,580x720,590x720,596x720,720x720,960x720 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 0건
- 미탐(FN): 1건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 미탐 | smoking_pos_13.mp4 |
