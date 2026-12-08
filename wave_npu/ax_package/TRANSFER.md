# ax_tta — 다른 NPU 서버로 옮겨 실행하기

TTA-26-03036 (도시철도 역사 재난대응 AX디바이스) **TC8·TC9·TC10** 패키지.
12종 패키지(`tta_package/tta_test_*.zip`)와 **완전히 별개**다 — 같은 서버에 둘 다 풀어도 섞이지 않는다
(`ax_tta/` vs `tta_test/`).

| zip | 크기 | 내용 |
|---|---|---|
| `ax_tta_code.zip` | 2.71 GB | 코드·모델(PE/YOLO/Qwen3-VL 2B)·동결 설정·정답 시트 — 110 파일 |
| `ax_tta_dataset.zip` | 1.53 GB | 평가 영상 400건 (4종 × 100 = 이벤트 50 + 정상 50) |

## 1. 전송

```bash
# 보내는 서버에서
rsync -avP ax_tta_code.zip ax_tta_dataset.zip PACKAGE.md5 mobilint@<대상IP>:~/
```

외장 하드를 거칠 때도 **`PACKAGE.md5` 를 같이 들고 다닌다.** USB/외장 디스크 경유가
네트워크보다 조용히 깨지기 쉽다.

## 2. 무결성 확인 → 전개

```bash
# 대상 서버에서
cd ~
md5sum -c PACKAGE.md5          # 두 줄 다 OK 여야 한다
unzip -q ax_tta_code.zip
unzip -q ax_tta_dataset.zip    # 같은 위치에 풀면 ax_tta/ 아래로 합쳐진다
```

합의서 기준 경로(`/home/pia/ax_tta/`)에 두려면:

```bash
sudo mkdir -p /home/pia && sudo mv ax_tta /home/pia/ && sudo chown -R $USER /home/pia/ax_tta
```

## 3. 환경 구축

**`ax_tta/INSTALL.md` 를 그대로 따라간다** — 드라이버·런타임 확인 → miniconda →
`conda create -n ax_npu python=3.11` → qbruntime cp311 wheel → `pip install -r requirements.txt`
→ torch CPU 판. **약 20분.**

**12종 패키지와 env 를 공유하지 않는다.** 이쪽은 `ax_npu`, 12종은 `tta_npu` 로 따로 만든다.
2차 판정 때문에 `transformers` / `mblt-model-zoo` 가 이쪽에만 더 들어가는데, 한 env 를 같이 쓰면
한쪽을 손볼 때 다른 쪽 시험 환경이 같이 바뀌어 "시험 중 설정을 바꾸지 않는다"를 보증할 수 없다.
디스크는 env 당 약 2 GB 다.

12종을 이미 깐 서버에서도 `ax_npu` 를 새로 만든다 — 순서는 상관없다.

## 4. 사전점검

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ax_npu
cd /home/pia/ax_tta
python3 preflight.py
```

**`★` 가 하나도 없어야 한다.** 특히 아래 두 줄을 확인한다.

```
  합계             400       200     200     0      ← 영상 400 / 이벤트 200 / 정상 200 / 손상 0
  SHA-256     : SHA-256 대조 413건 — 불일치 0 / 없음 0
```

SHA-256 이 어긋나면 전송 중 깨진 것이다 — 다시 받는다.

## 5. 실행

```bash
TTA_DEVICE_IDS=0 ./run_all.sh         # TC8 → TC9 → TC10 → SUMMARY
./run_all.sh TC10                     # 항목만 골라서
```

NPU 1장 기준 **TC8 약 87분 / TC9 1초 미만 / TC10 약 4분**. TC8 이 거의 전부다.

> TC10 은 영상을 **원본 fps 로 실시간 재생**하며 재는 항목이라, 다른 프로세스가 같은 카드를
> 쓰면 지연시간이 늘어난다. `mobilint-cli status` 로 유휴 카드를 확인하고 돌릴 것.
> TC8 은 같은 카드를 나눠 써도 결과가 같고 속도만 달라진다.

## 6. 산출물

| 파일 | 내용 |
|---|---|
| `env_info.log` | 사전점검 전체 (각 TC 절차 ①) |
| `TC08_detection_f1/TC08_detection_f1_infer.csv` | 영상별 탐지여부·탐지시각 |
| `TC08_detection_f1/TC08_detection_f1_percat.csv` | 카테고리별 TP/FP/FN/TN·P·R·F1 |
| `TC08_detection_f1/TC08_detection_f1_f1score.csv` | Macro F1·판정 |
| `TC08_detection_f1/TC08_detection_f1_errors.csv` | 오탐·미탐 목록 |
| `TC09_detection_recall/TC09_detection_recall_recall.csv` | Recall·판정 |
| `TC10_e2e_latency/TC10_e2e_latency_log.csv` | 회차별 영상기준시각·이벤트시작·Step1·Step2·경보·지연 |
| `TC10_e2e_latency/TC10_e2e_latency_result.csv` | 평균 지연·판정 |
| `SUMMARY.csv` | TC8·TC9·TC10 집계표 |

가져올 때:

```bash
rsync -avP --include='*/' --include='*.csv' --include='*.json' --include='env_info.log' \
      --exclude='*' mobilint@<대상IP>:/home/pia/ax_tta/ ./결과/
```

## 7. 주의

- `config/` 와 `tta_ax_3.json` 의 임계값·프롬프트·윈도우 설정은 **시험 중 바꾸지 않는다**
  (합의서 TC8·TC10 사전조건). 바꾸면 그 회차는 무효다.
- zip 전개가 중간에 끊기면 mp4 가 열리기는 하나 프레임 수가 `-1` 로 나오고 그 영상의 판정만
  조용히 빠진다. `preflight.py` 가 잡아 주니 **실행 전 반드시 돌릴 것.**
- 합의서 시료란은 2026-10-06 판 기준 "각 50건, 총 200건"이고, 이 패키지는 정상영상 50건씩을
  더한 **각 100건·총 400건** 기준이다(수정 요청 중).
