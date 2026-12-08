# 설치 → 실행 (TTA-26-03036 TC8·TC9·TC10)

모빌린트 **ARIES NPU**가 달린 Ubuntu 서버면 이 문서만 따라 하면 끝난다.

소요: 설치 **약 20분**, 시험 **약 1시간 35분**(TC8 87분 + TC9 즉시 + TC10 4분, NPU 1장).

> **12종 패키지(TTA-26-03361)와 완전히 독립이다.** 폴더(`ax_tta/` vs `tta_test/`)도
> conda env(`ax_npu` vs `tta_npu`)도 따로라, 한 서버에 둘 다 깔아도 서로 건드리지 않는다.
> 어느 쪽을 먼저 깔든 상관없다.

---

## 0. 전제 — 서버에 이미 있어야 하는 것

NPU 드라이버·런타임은 모빌린트 비공개 배포라 zip 에 넣을 수 없다. 합의서 2.2 가 전제하는 운영환경이다.

```bash
ls /dev/aries*                                    # /dev/aries0 이 보여야 한다
dpkg-query -W mobilint-aries-driver mobilint-npu-runtime
mobilint-cli status                               # 카드·펌웨어·점유율
```

지표를 산출한 서버의 값 — 다르면 성적서에 실측값을 적는다(합의서 "버전 시험 당일 기록").

| | 값 |
|---|---|
| `mobilint-aries-driver` | 1.13 |
| `mobilint-npu-runtime` | 0.30.0 |
| `mobilint-qb-runtime` | 1.3.2 |
| 펌웨어 | 1.2.4 |

> **TC10 은 NPU 가 비어 있어야 한다.** 지연시간을 재는 항목이라 다른 작업이 카드를 쓰면 숫자가 그대로 늘어난다.
> `mobilint-cli status` 의 Processes 칸이 비고 NPU-Util 이 0% 인지 확인할 것.

---

## 1. zip 풀기

```bash
cd /home/pia
unzip -q ax_tta_code.zip        # 코드·모델(PE/YOLO/Qwen3-VL)·설정·정답
unzip -q ax_tta_dataset.zip     # 평가 영상 400건
cd ax_tta && md5sum -c CHECKSUMS.md5
```

두 zip 을 **같은 위치**에 풀면 하나의 `ax_tta/` 로 합쳐진다.

## 2. miniconda

```bash
curl -fsSL -o /tmp/mc.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash /tmp/mc.sh -b -p $HOME/miniconda3
source $HOME/miniconda3/etc/profile.d/conda.sh
```

## 3. 전용 env `ax_npu` (python 3.11)

```bash
conda create -y -n ax_npu python=3.11 -c conda-forge --override-channels
conda activate ax_npu
```

> **python 3.11 고정**: qbruntime wheel 이 `cp311` 로 빌드돼 있다.
>
> **env 를 12종(`tta_npu`)과 나누는 이유** — 이쪽만 2차 판정 때문에
> `transformers` / `mblt-model-zoo` 가 더 들어간다. 한 env 를 같이 쓰면 둘 중 하나를
> 손볼 때 다른 쪽 시험 환경이 같이 바뀌어, "시험 중 설정을 바꾸지 않는다"를 보증할 수 없다.
> 디스크는 env 당 약 2 GB 다.

## 4. qbruntime wheel

모빌린트 SDK 번들 안에 있다. 지표를 낸 환경은 **1.2.0 / cp311** 이다.

```bash
find / -name "mobilint_qb_runtime-*cp311*.whl" 2>/dev/null
pip install <찾은 경로>
```

SDK 를 아직 안 푼 서버면 번들 안의 `qbruntime/qbruntime/python/` 에 파이썬 버전별로 들어 있다.
**`cp311`** 을 고른다 (`cp310`·`cp312` 를 깔면 `import qbruntime` 이 실패한다).

## 5. 나머지 의존성

```bash
cd /home/pia/ax_tta
pip install -r requirements.txt
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
```

> torch 는 **CPU 판**이다(추론은 전량 NPU). torchvision 은 PE 의 336 리사이즈가 torchvision 의
> antialias 양선형이라 필요하다 — cv2 로 바꾸면 임베딩이 미세하게 달라져 동결 임계값이 안 맞는다.

## 6. 설치 확인

```bash
python -c "import qbruntime,numpy,cv2,torch,torchvision,yaml,PIL,tqdm,transformers,mblt_model_zoo; print('OK', qbruntime.__version__)"
python -c "import qbruntime; qbruntime.Accelerator(0); print('NPU 열기 성공')"
```

지표를 낸 환경의 값 — `preflight.py` 가 §8 에 그대로 찍는다.

| | 값 | | 값 |
|---|---|---|---|
| python | 3.11.16 | torch | 2.14.0+cpu |
| qbruntime | 1.2.0 | torchvision | 0.29.0+cpu |
| numpy | 2.4.6 | transformers | 4.57.1 |
| cv2 | 5.0.0 | mblt_model_zoo | 1.3.1 |
| onnxruntime | 1.30.0 | PyYAML | 6.0.3 |
| tqdm | 4.70.1 | pillow | 12.3.0 |

---

## 7. 시험 실행

```bash
source $HOME/miniconda3/etc/profile.d/conda.sh && conda activate ax_npu
cd /home/pia/ax_tta

python3 preflight.py        # ① 사전점검 → env_info.log  (3항목 공통, 1회만)
./run_all.sh                # ②~⑦ TC8 → TC9 → TC10 → SUMMARY.csv
```

항목 하나만 돌리려면:

```bash
cd TC08_detection_f1      && ./run_TC08_detection_f1.sh
cd TC09_detection_recall  && ./run_TC09_detection_recall.sh      # TC8 선행 필요
cd TC10_e2e_latency       && ./run_TC10_e2e_latency.sh
```

TC10 을 Step2 없이 점검만 할 때(성적서용 아님):

```bash
python3 e2e_latency.py --no-step2
```

---

## 8. 막힐 때

| 증상 | 원인·조치 |
|---|---|
| `preflight.py` 에 `★NPU 장치 없음` | 드라이버 미설치/카드 미인식 → `lspci \| grep -i mobilint`, `dmesg \| grep aries` |
| `import qbruntime` 실패 | wheel 의 cp 버전 불일치 → env 의 `python -V` 와 wheel 의 `cp3XX` 를 맞춘다 |
| `libqbruntime.so not found` | `export LD_LIBRARY_PATH=<SDK>/qbruntime/lib:$LD_LIBRARY_PATH` |
| `No module named transformers.models.qwen3_vl` | transformers 가 4.57 미만 → `pip install transformers==4.57.1` |
| Qwen3-VL 적재 실패 / 메모리 부족 | PE·YOLO·Qwen3-VL 이 한 카드에 같이 올라간다(약 2.5GB). 다른 프로세스가 점유 중이면 비운다 |
| `[오류] Qwen3-VL 자산이 없다` | `MODELS/qwen3vl_2b/` 가 비었다 → code zip 을 다시 푼다 |
| TC10 드롭이 많다 | 영상 공급이 늦은 것 → 다른 부하를 끄고 재측정(합의서: 드롭률 1% 초과 시 무효·재측정) |
| TC8 결과가 기록과 다름 | `config/` 를 건드렸거나 torchvision 을 뺐을 때 발생 → zip 을 다시 푼다 |
| `★SHA-256 … 불일치` | 전송 중 깨진 것 → 그 파일을 다시 받는다 |
| 12종 쪽이 갑자기 깨짐 | env 를 섞어 쓴 것 → `conda activate` 를 확인한다 (12종 `tta_npu` / AX `ax_npu`) |
