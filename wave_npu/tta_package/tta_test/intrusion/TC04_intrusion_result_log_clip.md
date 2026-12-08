# TC4 intrusion — 시험 결과 로그

## 항목 정보
- 항목명: 침입 탐지
- 모델 식별자: yolo11m.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: intrusion/dataset/  (영상 100건)
- 평가 방식: clip 레벨 · 규칙 max_conf · 임계값 0.005660076625645161 · K 61

## 추론 정보
- 시작: 2026-10-06T11:06:33
- 종료: 2026-10-06T11:09:26
- 총 소요: 173.7 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.58 영상/s  (1.74 s/영상)

## 데이터 구성
- 판정 대상: 100건
- 이상(양성): 50건
- 정상(음성): 50건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 95.15점**  (기준 ≥90 → **PASS**)
- Precision: 0.9245   Recall: 0.9800
- TP 49 / FP 4 / FN 1 / TN 46

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1108x828,1280x720 (원본), 모델 입력 640x640 (YOLO11)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 4건
- 미탐(FN): 1건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | intrusion_neg_14.mp4 |
| 오탐 | intrusion_neg_17.mp4 |
| 오탐 | intrusion_neg_47.mp4 |
| 오탐 | intrusion_neg_49.mp4 |
| 미탐 | intrusion_pos_1.mp4 |
