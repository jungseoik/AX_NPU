# TC1 fall — 시험 결과 로그

## 항목 정보
- 항목명: 쓰러짐 탐지
- 모델 식별자: pe_full.mxq  (md5 는 env_info.log 참조)
- 데이터셋명: fall/dataset/  (영상 100건)
- 평가 방식: frame 레벨 · 규칙 mean_margin · 임계값 0.06965282098168389

## 추론 정보
- 시작: 2026-10-06T09:42:30
- 종료: 2026-10-06T10:10:30
- 총 소요: 1679.7 초
- NPU: ARIES x1 (device_ids=[0])   (GPU 미사용 — 추론 전량 NPU)
- 호스트: mobilint
- 처리 속도: 0.06 영상/s  (16.80 s/영상)

## 데이터 구성
- 판정 대상: 24050건
- 이상(양성): 7047건
- 정상(음성): 17003건
- 하드네거티브: 정상 안에 포함(데이터셋 구성 시 반입) — MANIFEST 참조

## 평가 결과
- **F1-score: 98.05점**  (기준 ≥90 → **PASS**)
- Precision: 0.9926   Recall: 0.9686
- TP 6826 / FP 51 / FN 221 / TN 16952

## 실행 환경
- OS: Ubuntu 22.04.5 LTS
- 커널: 6.8.0-138-generic (x86_64)
- python: 3.11.16
- qbruntime: v1.2.0   numpy: 2.4.6   torch: 2.14.0+cpu
- opencv: 5.0.0   onnxruntime: 1.30.0
- 입력 해상도: 1108x828,1280x720 (원본), 모델 입력 336x336 (PE-Core)
- 샘플링: 전 프레임

## 오탐 / 미탐
- 오탐(FP): 51건
- 미탐(FN): 221건
- 목록 파일: errors.csv

| 구분 | id |
|---|---|
| 오탐 | falldown_pos_1.mp4#196 |
| 오탐 | falldown_pos_1.mp4#197 |
| 오탐 | falldown_pos_1.mp4#198 |
| 오탐 | falldown_pos_1.mp4#199 |
| 오탐 | falldown_pos_13.mp4#275 |
| 오탐 | falldown_pos_19.mp4#193 |
| 오탐 | falldown_pos_2.mp4#270 |
| 오탐 | falldown_pos_2.mp4#271 |
| 오탐 | falldown_pos_2.mp4#272 |
| 오탐 | falldown_pos_2.mp4#273 |
| 미탐 | falldown_pos_10.mp4#188 |
| 미탐 | falldown_pos_10.mp4#189 |
| 미탐 | falldown_pos_10.mp4#190 |
| 미탐 | falldown_pos_10.mp4#191 |
| 미탐 | falldown_pos_10.mp4#192 |
| 미탐 | falldown_pos_11.mp4#288 |
| 미탐 | falldown_pos_11.mp4#289 |
| 미탐 | falldown_pos_11.mp4#290 |
| 미탐 | falldown_pos_12.mp4#179 |
| 미탐 | falldown_pos_14.mp4#252 |
| … | 전체는 errors.csv (272건) |
