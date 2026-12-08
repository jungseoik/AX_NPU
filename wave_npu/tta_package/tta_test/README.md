# TTA-26-03361 — NPU 기반 이상상황 12종 탐지 시험 패키지

모빌린트 **ARIES NPU**가 장착된 서버라면 이 폴더만 옮겨서 동일한 결과를 재현할 수 있게 만든 것이다.
합의서 `TTA-26-03361_시험합의서_261007_수정반영`(2026-10-07판) 의 시험절차서(붙임)가 요구하는 구조를 그대로 따른다.

- 판정 기준: **항목별 F1-score ≥ 90점**
- 추론은 전량 NPU(MXQ). GPU는 쓰지 않는다.
- 시험 중 모델·임계값·후처리 설정을 바꾸지 않는다(합의서 2.2) → 전부 `config/` 에 동결돼 있다.

> **처음 설치하는 서버면 → [`INSTALL.md`](INSTALL.md) 를 먼저 본다.**
> zip 풀기부터 miniconda·qbruntime·의존성 설치, 실행, 문제 해결까지 한 문서에 있다. 설치 약 15분.
> 이 README 는 **환경이 이미 갖춰진 서버**에서의 실행 절차와 산출물 규약을 다룬다.

---

## 1. 실행 절차 — 이 순서대로만 하면 된다

경로는 합의서 시험절차서 기준 `/home/pia/tta_test/` 다.

### ① 환경 활성화

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tta_npu
cd /home/pia/tta_test
```

`conda env list` 에 `tta_npu` 가 보여야 한다. 없으면 §6.

### ② 사전점검  (합의서 시험절차 1번)

```bash
python3 preflight.py
```

- 장비·모델·데이터·경로를 확인해 화면에 찍고 **`env_info.log`** 로 저장한다.
- **12개 시험항목 공통 정보이므로 시험 시작 전 1회만 기록한다**(TC별로 쪼개지 않는다).
- **`★` 표시가 하나도 없어야 다음으로 넘어간다.** 있으면 §6 표를 보고 조치.
- 마지막 줄이 `NPU 1개 / 데이터 배치 완료` 면 정상이다.

### ③ 12종 실행  (합의서 시험절차 2~5번)

```bash
./run_all.sh
```

- NPU 1장 기준 **약 3시간 25분**. 항목별 진행률(tqdm)이 실시간으로 뜬다.
- 항목마다 `추론 진행률 → 소요·속도 → 판정 건수 → TP/FP/FN/TN → F1·판정` 순으로 찍힌다.
- 끝나면 12종 집계표가 화면에 나오고 `SUMMARY.csv` 로 저장된다.

쓸 NPU 카드를 바꾸려면 `TTA_DEVICE_IDS` 를 준다(**기본 0** — 평소엔 안 써도 된다).

```bash
TTA_DEVICE_IDS=0,1,2,3 ./run_all.sh      # 여러 장 — 결과는 같고 속도만 빨라진다
./run_all.sh fall fire                   # 지정한 항목만
cd fall && ./run_TC01_fall.sh            # 항목 하나만
```

### ④ (선택) 클립 단위 판정 표

```bash
./run_clip_all.sh
```

- 합의서는 판정 단위를 명시하지 않는다("프레임"·"클립" 모두 0건 언급). 다만 시료를
  "평가용 CCTV 영상 100건" 으로 적어 두어, 입회자가 **영상 1건 = 판정 1건**으로 읽을 수 있다.
  그 요구가 나오면 이 표를 제출한다.
- **③ 이 남긴 프레임 점수를 재판정할 뿐이라 NPU 를 쓰지 않는다 — 수 초면 끝난다.**
- 결과는 `SUMMARY_clip.csv` + 항목별 `<TC>_<항목>_f1score_clip.csv`.
- TC8 군중혼잡은 정답이 "영상 × 분" 프레임 한 장씩이라 클립 단위가 정의되지 않아 제외(11종).

### ⑤ 결과 확인

```bash
cat SUMMARY.csv                            # 12종 한 표 (메인)
cat SUMMARY_clip.csv                       # 11종 한 표 (클립, ④ 를 돌린 경우)
cat fall/TC01_fall_f1score.csv             # 항목별 점수
cat fall/TC01_fall_result_log.md           # 항목별 상세 로그
cat fall/TC01_fall_errors.csv              # 오탐·미탐 목록
```

---

## 1-1. 파일명 규약 — TC별로 구분된다

성적서에 증적으로 첨부할 때 혼동되지 않도록 **모든 정답·산출물에 `<TC번호>_<항목>_` 접두어**가 붙는다.

| 접두어 | 항목 | | 접두어 | 항목 |
|---|---|---|---|---|
| `TC01_fall` | 쓰러짐 | | `TC07_smoking` | 흡연 |
| `TC02_fire` | 화재 | | `TC08_crowding` | 군중 혼잡 |
| `TC03_smoke` | 연기 | | `TC09_elevator_fall` | 엘리베이터 쓰러짐 |
| `TC04_intrusion` | 침입 | | `TC10_escalator_fall` | 에스컬레이터 쓰러짐 |
| `TC05_loitering` | 배회 | | `TC11_climbing` | 월담 |
| `TC06_violence` | 폭력 | | `TC12_tailgating` | 따라 들어가기 |

**스크립트는 둘로 나뉜다.**

| 스크립트 | 위치 | TC별 차이 |
|---|---|---|
| `run_<TC>_<항목>.sh` | 항목 폴더 | **다름** — 항목명·폴더·설정 경로가 각각 다르다 |
| `calc_f1score.py` | **루트 공용 1개** | **없음** — 12종 내용이 완전히 동일(md5 일치)하여 하나만 둔다 |

---

## 1-2. 결과물이 저장되는 곳

**모두 `/home/pia/tta_test/` 아래에 생긴다.** 별도 DB 나 외부 저장소는 쓰지 않는다.

| 파일 | 경로 | 언제 | 내용 |
|---|---|---|---|
| `env_info.log` | 루트 | ② | 장비·OS·NPU·모델 md5·데이터·라이브러리 버전 (절차 1번, **1회만**) |
| `<TC>_<항목>_infer.csv` | 항목 폴더 | ③ | `id,label` — 판정 결과 (절차 3번) |
| `<TC>_<항목>_f1score.csv` | 항목 폴더 | ③ | TP·FP·FN·TN·Precision·Recall·F1·기준·판정 (절차 5번) |
| `<TC>_<항목>_result_log.md` | 항목 폴더 | ③ | 항목정보 / 추론정보(시작·종료·소요·NPU·호스트·속도) / 데이터구성 / 평가결과 / 실행환경 / 오탐·미탐 |
| `<TC>_<항목>_errors.csv` | 항목 폴더 | ③ | 오탐(FP)·미탐(FN) 전체 목록 |
| `<TC>_<항목>_scores.csv` | 항목 폴더 | ③ | 프레임 점수 — ④ 클립 재판정이 읽는다 |
| `<TC>_<항목>_run_info.json` | 항목 폴더 | ③ | 추론 원자료(해상도·샘플링 등) |
| `SUMMARY.csv` | 루트 | ③ | 12종 집계표 |
| `<TC>_<항목>_f1score_clip.csv` 등 | 항목 폴더 | ④ | 클립 판정 결과 |
| `SUMMARY_clip.csv` | 루트 | ④ | 11종 클립 집계표 |

**다시 돌리면 같은 파일을 덮어쓴다.** 이전 결과를 남기려면 실행 전에 복사해 둔다.

제출용으로 모아 가져갈 때:

```bash
cd /home/pia && tar czf ~/tta_결과.tar.gz \
  tta_test/SUMMARY.csv tta_test/SUMMARY_clip.csv tta_test/env_info.log \
  tta_test/*/TC*_f1score*.csv tta_test/*/TC*_result_log*.md \
  tta_test/*/TC*_errors*.csv tta_test/*/TC*_infer*.csv
```

## 2. 폴더 구조

```
tta_test/
├── README.md              이 문서
├── run_all.sh             ★ 메인 스크립트 (사전점검 → 12종 추론·집계 → SUMMARY)
├── preflight.py           사전점검 (합의서 절차 1번) → env_info.log
├── infer_tta.py           항목별 일괄 추론 (절차 2·3번) → infer.csv, run_info.json
├── summarize.py           12종 결과 집계 → SUMMARY.csv
├── backend.py             신호별 추론 구현 (pe / yolo / clip_ebc / detcls / det)
├── lib/                   지표를 산출한 코드 그대로 vendor (wave_npu, pe_npu, yolo_npu)
├── MODELS/                MXQ 일체 + CLIP-EBC CPU 꼬리 onnx
├── CHECKSUMS.md5          모델 md5 (합의서: 체크섬 제출)
├── tta_cert_12.json       항목별 판정단위·모델·기대 F1
├── config/                ★ 동결된 설정 — 규칙·평활창·임계값·K·프롬프트 임베딩
└── <항목>/                fall fire smoke intrusion loitering violence
    ├── dataset/           smoking crowding elevator_fall escalator_fall
    ├── Ground_Truth.csv   climbing tailgating   ← 합의서 지정 폴더명
    ├── eval_targets.csv
    ├── run.sh
    ├── calc_f1score.py
    ├── infer.csv          (실행 산출)
    ├── f1score.csv        (실행 산출)
    ├── result_log.md      (실행 산출)
    └── errors.csv         (실행 산출)
```

## 3. 시험 항목과 판정 단위

**판정 단위가 항목마다 다르다.** 프레임 레벨은 프레임 한 장이 1건, 클립 레벨은 영상 1건이 1건이다.

| ID | 폴더 | 항목 | 판정 | 신호 | 모델 |
|---|---|---|---|---|---|
| TC1 | `fall` | 쓰러짐 | 프레임 | PE-Core | `pe_full.mxq` |
| TC2 | `fire` | 화재 | 프레임 | PE-Core | `pe_full.mxq` |
| TC3 | `smoke` | 연기 | 프레임 | PE-Core | `pe_full.mxq` |
| TC4 | `intrusion` | 침입 | 프레임 | YOLO11m 사람검출 | `yolo11m.mxq` |
| TC5 | `loitering` | 배회 | 프레임 | PE-Core | `pe_full.mxq` |
| TC6 | `violence` | 폭력 | 클립 | PE-Core | `pe_full.mxq` |
| TC7 | `smoking` | 흡연 | 클립 | PE-Core | `pe_full.mxq` |
| TC8 | `crowding` | 군중 혼잡 | 프레임 | CLIP-EBC 밀도회귀 | `CLIP_EBC_trunk_b1_single.mxq` |
| TC9 | `elevator_fall` | 엘리베이터 쓰러짐 | 프레임 | PE-Core | `pe_full.mxq` |
| TC10 | `escalator_fall` | 에스컬레이터 쓰러짐 | 클립 | PE-Core | `pe_full.mxq` |
| TC11 | `climbing` | 월담 | 클립 | YOLO11m 검출 + WalljumpCls | `yolo11m.mxq`, `PersonWalljumpCls_v2.7.0_single.mxq` |
| TC12 | `tailgating` | 따라 들어가기 | 클립 | YOLO11m bbox 관계 | `yolo11m.mxq` |

> **TC8 이 프레임 레벨인 이유**: 정답이 "영상 × 분" 마다 프레임 한 장에 매겨져 있어(영상 100 × 10분 = 1,000건)
> 판정 단위가 곧 프레임이다. 클립 단위는 원리적으로 정의되지 않는다.

## 4. 판정 방식

### 프레임 레벨
프레임별 점수가 임계값 이상이면 그 프레임을 이벤트로 본다. id 는 `<영상파일명>#<프레임번호>`.

### 클립 레벨
점수가 임계값 이상인 프레임이 **연속 K개 이상**이면 그 영상을 이벤트로 본다. id 는 `<영상파일명>`.
프레임 최적 임계값과 클립 최적 임계값은 다르므로 둘을 따로 동결해 뒀다.

### 정답과 추론의 대응
`eval_targets.csv` 가 **판정해야 할 대상 목록**(id 만, 정답 없음)이고 `Ground_Truth.csv` 가 정답이다.
추론 단계가 정답 파일을 열지 않도록 분리한 것이다. `calc_f1score.py` 는 두 파일의 id 집합이
다르면 오류로 중단한다 — 누락된 판정이 조용히 통과하지 않게 하려는 장치다.

## 5. 산출물

| 파일 | 내용 |
|---|---|
| `env_info.log` | 사전점검 전체 출력 — 코드 위치·실행 명령어·모델 md5·데이터 경로·결과 경로·서버·NPU/GPU·라이브러리 버전·결과 생성 여부 |
| `<항목>/infer.csv` | `id,label` — 추론 판정 |
| `<항목>/f1score.csv` | TP·FP·FN·TN·Precision·Recall·F1·기준·판정 |
| `<항목>/result_log.md` | 항목 정보 / 추론 정보(시작·종료·소요·NPU·호스트·속도) / 데이터 구성 / 평가 결과 / 실행 환경 / 오탐·미탐 |
| `<항목>/errors.csv` | 오탐(FP)·미탐(FN) 전체 목록 |
| `<항목>/run_info.json` | 추론 단계가 기록한 원자료 |
| `SUMMARY.csv` | 12종 한 표 집계 |

## 5-1. 사용 모델 (MXQ 5종)

| 파일 | 쓰는 항목 |
|---|---|
| `pe_full.mxq` | TC1·TC2·TC3·TC5·TC6·TC7·TC9·TC10 (PE-Core-L14-336) |
| `yolo11m.mxq` | TC4·TC11·TC12 |
| `PersonWalljumpCls_v2.7.0_single.mxq` | TC11 (2클래스 분류) |
| `CLIP_EBC_trunk_b1_single.mxq` + `CLIP_EBC_tail.onnx` | TC8 (밀도회귀, NPU+CPU 분할) |

md5 는 `CHECKSUMS.md5` 와 `env_info.log` 에 있다.

## 6. 요구 환경

- Ubuntu 22.04, x86_64
- 모빌린트 ARIES NPU 1기 이상 + 드라이버·런타임(`qbruntime`) 설치, `/dev/aries0` 보임
- python 3.10~3.12 + `numpy` `opencv-python-headless` `torch`(CPU) `torchvision` `onnxruntime` `tqdm`
- GPU 불필요

환경이 없으면 **[`INSTALL.md`](INSTALL.md) §2~§6** 를 따라 miniconda 로 격리 env 를 만든다(시스템 python 을 건드리지 않는다).
버전은 `requirements.txt` 에 지표를 낸 것과 동일하게 고정돼 있다.
보내는 서버에서 `python -m wave_npu.setup_remote` 로 원격 세팅할 수도 있다 — 전송·설치·검증까지 한 번에 한다.

`preflight.py` 가 위 항목을 전부 확인해 출력하므로, 시험 전에 한 번 돌려서 `★` 표시가 없는지 보면 된다.

## 7. 모델 구성 메모

대부분은 MXQ 하나로 끝나지만 **CLIP-EBC(TC8) 만 NPU + CPU 분할**이다.

원본 ONNX의 마지막 노드가 `Softmax(axis=1)` 인데 컴파일러가 NHWC 에서 이 축을 지원하지 않아
그 앞에서 잘랐다. NPU 가 ViT trunk + 디코더를, CPU 가 꼬리(projection → L2정규화 → MatMul →
softmax → bin 가중합)를 맡는다. 꼬리는 **전체 연산의 0.8%**(0.3 / 38 GMAC) 라 NPU 이식의 의미는 유지된다.
PE-Core 에서 attn_pool 을 CPU 로 뺐던 hybrid 와 같은 구조다.

`MODELS/CLIP_EBC_tail.onnx` 가 그 꼬리이며, 원본 그래프에서 그대로 떼어낸 것이라
분할 전후 최대오차가 **1.7e-10** 이다(수식을 다시 짜지 않았다).

## 8. 주의

- `config/` 의 값은 **시험 중 바꾸지 않는다**. 바꾸면 그 결과는 무효다(합의서 2.2).
- `dataset/` 의 영상이 모델 학습에 쓰이지 않았음을 사전 확인한다(시험절차서 '사전 조건').
- NPU 카드 수를 바꿔도 결과는 같다. 속도만 달라진다.
- 실행 중 다른 프로세스가 같은 NPU 카드를 쓰면 속도가 떨어진다 — `mobilint-cli status` 로 유휴 카드를 확인하고 `TTA_DEVICE_IDS` 를 지정할 것.
