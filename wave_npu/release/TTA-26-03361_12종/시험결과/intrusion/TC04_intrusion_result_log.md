# TC4 intrusion — 시험 결과 로그

## 항목 정보
- 항목명: 침입 탐지
- 모델 식별자: yolo11m.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: intrusion/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 max_conf · 임계값 0.32424589521006525

## 추론 정보
- 시작: 2026-10-06T11:06:33
- 종료: 2026-10-06T11:09:26
- 총 소요: 173.7 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.58 영상/s  (1.74 s/영상)

## 데이터 구성
- 판정 대상: 23603건
- 이상(양성): 10548건
- 정상(음성): 13055건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 90.45점**  (기준 ≥90 → **PASS**)
- Precision: 0.8778   Recall: 0.9330
- TP 9841 / FP 1370 / FN 707 / TN 11685

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1108x828,1280x720 (원본), 모델 입력 640x640 (YOLO11)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 1370건
- 미탐(FN): 707건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | intrusion_neg_13.mp4#72 |
| 오탐 | intrusion_neg_13.mp4#73 |
| 오탐 | intrusion_neg_14.mp4#10 |
| 오탐 | intrusion_neg_14.mp4#100 |
| 오탐 | intrusion_neg_14.mp4#101 |
| 오탐 | intrusion_neg_14.mp4#102 |
| 오탐 | intrusion_neg_14.mp4#103 |
| 오탐 | intrusion_neg_14.mp4#104 |
| 오탐 | intrusion_neg_14.mp4#105 |
| 오탐 | intrusion_neg_14.mp4#106 |
| 미탐 | intrusion_pos_11.mp4#220 |
| 미탐 | intrusion_pos_11.mp4#221 |
| 미탐 | intrusion_pos_11.mp4#222 |
| 미탐 | intrusion_pos_11.mp4#223 |
| 미탐 | intrusion_pos_11.mp4#224 |
| 미탐 | intrusion_pos_11.mp4#225 |
| 미탐 | intrusion_pos_16.mp4#81 |
| 미탐 | intrusion_pos_16.mp4#82 |
| 미탐 | intrusion_pos_16.mp4#83 |
| 미탐 | intrusion_pos_16.mp4#84 |
| … | 전체는 errors.csv (2077건) |
