# tta_test — 다른 NPU 서버로 옮겨 실행하기

TTA-26-03361 (이상상황 12종 탐지) 패키지. 대상 서버 예시: `NPU_TEST` (10.128.10.179, 사용자 `mobilint`)

AX 패키지(`ax_package/ax_tta_*.zip`)와 **완전히 별개**다 — 폴더(`tta_test/` vs `ax_tta/`)도
conda env(`tta_npu` vs `ax_npu`)도 따로라, 한 서버에 둘 다 깔아도 서로 건드리지 않는다.
어느 쪽을 먼저 깔든 상관없다.

## 1. 전송

```bash
# 보내는 서버에서
scp tta_test_code.zip    mobilint@10.128.10.179:~/
scp tta_test_dataset.zip mobilint@10.128.10.179:~/
scp PACKAGE.md5          mobilint@10.128.10.179:~/
```

12 GB 라 시간이 걸린다. 끊겨도 이어받도록 `rsync` 를 쓰는 편이 안전하다.

```bash
rsync -avP tta_test_code.zip tta_test_dataset.zip PACKAGE.md5 mobilint@10.128.10.179:~/
```

## 2. 무결성 확인 → 전개

```bash
# 대상 서버에서
cd ~
md5sum -c PACKAGE.md5          # 두 줄 다 OK 여야 한다
unzip -q tta_test_code.zip
unzip -q tta_test_dataset.zip  # 같은 위치에 풀면 tta_test/ 아래로 합쳐진다
```

합의서 기준 경로(`/home/pia/tta_test/`)에 두려면:

```bash
sudo mkdir -p /home/pia && sudo mv tta_test /home/pia/ && sudo chown -R $USER /home/pia/tta_test
```

## 3. 환경 확인

```bash
cd tta_test        # 또는 /home/pia/tta_test
python3 preflight.py
```

아래를 순서대로 출력하고 `env_info.log` 로도 남긴다.
시험 코드 위치 / 실행 명령어 / 모델·설정 파일(md5) / 데이터셋 경로 / 결과 저장 경로 /
서버 접속 / NPU·GPU / 라이브러리 버전 / 결과 CSV·로그 생성 여부.

**`★` 표시가 하나도 없어야 한다.** 자주 걸리는 것:

| 표시 | 뜻 | 조치 |
|---|---|---|
| NPU 장치 ★없음 | `/dev/aries*` 가 안 보임 | 드라이버·펌웨어 확인 (`mobilint-cli status`) |
| qbruntime (미설치) | 런타임 없음 | 런타임 설치 |
| dataset ★확인필요 | 영상 수 0 또는 손상 | 데이터 zip 다시 전개 |
| 손상 N건 | mp4 가 열리나 프레임 -1 | 그 파일만 다시 전개 (zip 전개 중단 흔적) |

필요 패키지: `numpy` `opencv-python` `torch` `torchvision` `onnxruntime` `tqdm`.
GPU 는 필요 없다.

## 4. 실행

```bash
TTA_DEVICE_IDS=0 ./run_all.sh          # 12종 전체 (NPU 1장)
TTA_DEVICE_IDS=0 ./run_all.sh fall     # 항목만 골라서
```

`TTA_DEVICE_IDS` 는 쓸 카드 번호(`/dev/aries<N>` 의 N). 여러 장이면 `0,1,2,3` —
**결과는 같고 속도만 빨라진다.**

NPU 1장 기준 전체 약 **3.5~4시간**. 병목은 NPU 추론(PE-Core 15.1 img/s)이고
디코딩은 111 f/s 라 CPU 는 여유가 있다.

## 5. 산출물

| 파일 | 내용 |
|---|---|
| `env_info.log` | 사전점검 전체 (시험절차 1번) |
| `<항목>/infer.csv` | `id,label` 추론 판정 |
| `<항목>/f1score.csv` | TP·FP·FN·TN·P·R·F1·기준·판정 |
| `<항목>/result_log.md` | 항목·추론·데이터구성·평가·환경·오탐미탐 |
| `<항목>/errors.csv` | 오탐·미탐 전체 목록 |
| `<항목>/run_info.json` | 추론 원자료 |
| `SUMMARY.csv` | 12종 집계표 |

가져올 때:

```bash
# 보내는 서버에서
rsync -avP mobilint@10.128.10.179:~/tta_test/SUMMARY.csv ./
rsync -avP --include='*/' --include='f1score.csv' --include='result_log.md' \
      --include='errors.csv' --include='infer.csv' --include='env_info.log' \
      --exclude='*' mobilint@10.128.10.179:~/tta_test/ ./결과/
```

## 6. 주의

- `config/` 의 규칙·임계값·K 는 **시험 중 바꾸지 않는다**(합의서 2.2). 바꾸면 결과가 무효다.
- 실행 전 `mobilint-cli status` 로 유휴 카드를 확인하고 `TTA_DEVICE_IDS` 를 지정한다.
  다른 프로세스가 같은 카드를 쓰면 속도만 떨어지고 결과는 같다.
- 데이터 zip 전개가 중간에 끊기면 mp4 가 열리기는 하나 프레임 수가 `-1` 로 나오고
  그 영상의 판정만 조용히 빠진다. `preflight.py` 가 잡아 주니 **실행 전 반드시 돌릴 것.**
