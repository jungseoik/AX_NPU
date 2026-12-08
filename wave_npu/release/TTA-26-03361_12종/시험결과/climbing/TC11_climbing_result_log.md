# TC11 climbing — 시험 결과 로그

## 항목 정보
- 항목명: 월담 탐지
- 모델 식별자: yolo11m.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: climbing/dataset/  (영상 100건)
- 평가 방식: clip 레벨 · 규칙 detcls_maxprob · 임계값 0.2646058294401694 · K 3

## 추론 정보
- 시작: 2026-10-06T13:29:27
- 종료: 2026-10-06T13:31:31
- 총 소요: 123.9 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.81 영상/s  (1.24 s/영상)

## 데이터 구성
- 판정 대상: 100건
- 이상(양성): 40건
- 정상(음성): 60건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 90.91점**  (기준 ≥90 → **PASS**)
- Precision: 0.9459   Recall: 0.8750
- TP 35 / FP 2 / FN 5 / TN 58

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 960x720 (원본), 모델 입력 640x640 (YOLO11)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 2건
- 미탐(FN): 5건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | walljump_neg_50.mp4 |
| 오탐 | walljump_neg_51.mp4 |
| 미탐 | walljump_pos_1.mp4 |
| 미탐 | walljump_pos_17.mp4 |
| 미탐 | walljump_pos_2.mp4 |
| 미탐 | walljump_pos_3.mp4 |
| 미탐 | walljump_pos_4.mp4 |
