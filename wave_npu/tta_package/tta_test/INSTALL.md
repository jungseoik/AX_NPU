# 설치 → 실행 (TTA-26-03361)

모빌린트 **ARIES NPU**가 달린 Ubuntu 서버면 이 문서만 따라 하면 끝난다.
합의서 `TTA-26-03361_시험합의서_261007_수정반영`(2026-10-07판) 2.2 운영환경·시험절차서 기준이다.

소요: 설치 **약 15분**, 12종 시험 **약 3시간 25분**(NPU 1장).

---

## 0. 전제 — 서버에 이미 있어야 하는 것

NPU 드라이버·런타임은 모빌린트 비공개 배포라 zip에 넣을 수 없다. **합의서 2.2가 전제하는 운영환경**이므로 시험 서버에 미리 깔려 있어야 한다.

```bash
ls /dev/aries*                                    # /dev/aries0 이 보여야 한다
dpkg-query -W mobilint-aries-driver mobilint-npu-runtime
mobilint-cli status                               # 카드·펌웨어·점유율
```

지표를 산출한 서버의 값 — 다르면 성적서에 실측값을 적는다(합의서 2.2는 "시험 당일 기록").

| | 값 |
|---|---|
| `mobilint-aries-driver` | 1.13 |
| `mobilint-npu-runtime` | 0.30.0 |
| `mobilint-qb-runtime` | 1.3.2 |
| 펌웨어 | 1.2.4 |

> **NPU가 비어 있어야 한다.** `mobilint-cli status` 의 Processes 칸이 비고 NPU-Util 이 0% 인지 본다.
> 다른 서비스가 점유 중이면 결과는 같지만 소요가 2배 이상으로 늘어난다.

---

## 1. zip 풀기

두 zip을 **같은 위치**에 풀면 하나의 `tta_test/` 로 합쳐진다.

```bash
cd /home/pia                     # ← 합의서 시험절차서가 지정한 경로
unzip -q tta_test_code.zip       # 0.39 GB — 코드·모델(MXQ)·설정·정답·스크립트
unzip -q tta_test_dataset.zip    # 12 GB  — 평가용 영상 12종 × 100건
cd tta_test && ls                # run_all.sh preflight.py MODELS/ config/ lib/ fall/ …
```

경로가 `/home/pia/tta_test` 가 아니어도 동작한다(스크립트가 자기 위치를 기준으로 잡는다). 다만 **합의서가 그 경로로 적혀 있으므로 맞추는 쪽이 성적서 대조에 유리**하다.

무결성 확인:

```bash
md5sum -c CHECKSUMS.md5          # MXQ 5종 — 전부 OK 여야 한다
```

---

## 2. miniconda (시스템 python 을 건드리지 않는다)

```bash
curl -fsSL -o /tmp/mc.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash /tmp/mc.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
```

## 3. 전용 env `tta_npu` 생성 (python 3.11)

```bash
conda create -y -n tta_npu python=3.11 -c conda-forge --override-channels
conda activate tta_npu
```

> `-c conda-forge --override-channels` 는 Anaconda 기본 채널의 ToS 동의 절차를 피하려는 것이다.
> **python 3.11 고정**: qbruntime wheel 이 `cp311` 로 빌드돼 있어 버전이 어긋나면 설치가 안 된다.
>
> **AX 패키지(TTA-26-03036)는 `ax_npu` 라는 별도 env 를 쓴다.** 폴더도 `tta_test/` 와 `ax_tta/`
> 로 갈려 있어 한 서버에 둘 다 깔아도 서로 건드리지 않는다. 어느 쪽을 먼저 깔든 상관없다.

## 4. qbruntime wheel 설치

모빌린트 SDK 번들 안에 들어 있다. 지표를 낸 환경은 **1.2.0 / cp311** 이다.

```bash
# SDK 번들 경로 예시 — 서버마다 다르다
pip install ~/qbruntime_aries2-v4_v1.2.0_amd64/qbruntime/qbruntime/python/\
mobilint_qb_runtime-1.2.0-cp311-cp311-manylinux_2_31_x86_64.whl
```

찾기 어려우면:

```bash
find / -name "mobilint_qb_runtime-*cp311*.whl" 2>/dev/null
```

## 5. 나머지 의존성

```bash
cd /home/pia/tta_test
pip install -r requirements.txt
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
```

> **torch 는 CPU 판이다.** GPU는 쓰지 않는다(추론은 전량 NPU).
> torchvision 이 필요한 이유는 하나뿐 — `embed.py` 의 336 리사이즈가 torchvision 의 antialias 양선형이라,
> cv2 로 바꾸면 임베딩이 미세하게 달라져 **동결된 임계값이 안 맞는다**. 지표 재현을 위해 그대로 둔다.

## 6. 설치 확인

```bash
python -c "import qbruntime,numpy,cv2,torch,torchvision,onnxruntime,tqdm; print('OK', qbruntime.__version__)"
python -c "import qbruntime; qbruntime.Accelerator(0); print('NPU 열기 성공')"
```

---

## 7. 시험 실행

```bash
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate tta_npu
cd /home/pia/tta_test
```

### ① 사전점검 — 합의서 시험절차 1번

```bash
python3 preflight.py
```

장비 모델(DMI)·OS·NPU SW 버전·모델 md5·데이터셋 건수·결과 경로를 찍고 **`env_info.log`** 로 저장한다.
**12개 항목 공통이라 시험 시작 전 1회만 기록한다.** 화면에 `★` 가 하나도 없어야 다음으로 넘어간다.

### ② 12종 실행 — 합의서 시험절차 2~5번

```bash
./run_all.sh
```

항목마다 `추론 진행률(tqdm) → 소요·속도 → 판정 건수 → TP/FP/FN/TN → F1·판정` 순으로 찍히고,
끝나면 12종 집계표가 나오며 `SUMMARY.csv` 로 저장된다.

```bash
TTA_DEVICE_IDS=0 ./run_all.sh        # NPU 카드 지정 (기본 0 = 1장, 합의서 기준)
./run_all.sh fall fire               # 지정 항목만
cd fall && ./run_TC01_fall.sh        # 항목 하나만 (시험절차서 2~5번 단독 수행)
```

### ③ (선택) 클립 단위 판정 표

```bash
./run_clip_all.sh                    # NPU 재추론 없음 — 저장된 프레임 점수를 클립으로 재판정
```

---

## 8. 결과물이 나오는 곳

| 산출물 | 경로 | 합의서 근거 |
|---|---|---|
| 환경 정보 | `env_info.log` | 시험절차 1 |
| 추론 결과 | `<항목>/TC##_<항목>_infer.csv` | 시험절차 3 |
| F1 집계 | `<항목>/TC##_<항목>_f1score.csv` | 시험절차 5 |
| 정답 시트 | `<항목>/TC##_<항목>_Ground_Truth.csv` | 시료 |
| 상세 로그 | `<항목>/TC##_<항목>_result_log.md` | 증적 |
| 오탐·미탐 | `<항목>/TC##_<항목>_errors.csv` | 증적 |
| 12종 집계 | `SUMMARY.csv` | — |

`TC01`~`TC12` 접두어가 붙어 **파일명만으로 12개 항목이 구분**된다(성적서 증적 첨부 시 혼동 방지).
집계 스크립트 `calc_f1score.py` 는 12종이 내용 동일이라 루트에 1개만 둔다.

---

## 9. 막힐 때

| 증상 | 원인·조치 |
|---|---|
| `preflight.py` 에 `★NPU 장치 없음` | 드라이버 미설치 또는 카드 미인식 → `lspci \| grep -i mobilint`, `dmesg \| grep aries` |
| `import qbruntime` 실패 | wheel 의 cp 버전 불일치 → env 의 `python -V` 와 wheel 의 `cp3XX` 를 맞춘다 |
| `libqbruntime.so not found` | `export LD_LIBRARY_PATH=<SDK>/qbruntime/lib:$LD_LIBRARY_PATH` 또는 `ldconfig` 등록 |
| `Accelerator(0)` 에서 멈춤/실패 | 다른 프로세스가 카드 점유 → `mobilint-cli status` 로 확인, 빈 카드를 `TTA_DEVICE_IDS` 로 지정 |
| 추론이 비정상적으로 느림 | 같은 카드를 공유 중 → 위와 동일 |
| `★미배치 항목 있음` | dataset zip 을 code zip 과 다른 위치에 풀었다 → 같은 위치에 다시 푼다 |
| F1 이 기록과 다름 | `config/` 를 건드렸거나 torchvision 을 뺐을 때 발생한다 → zip 을 다시 푼다 |

---

## 10. 결과가 같은지 확인하는 법

같은 zip 을 서로 다른 서버(Xeon 96코어·NPU 8장 / i5-13600HE·NPU 1장)에서 돌려
**TP·FP·FN 이 한 건까지 동일**함을 확인했다. 카드 수를 바꿔도 결과는 같고 속도만 달라진다.

`SUMMARY.csv` 의 12행이 전부 `PASS` 면 정상이다.
