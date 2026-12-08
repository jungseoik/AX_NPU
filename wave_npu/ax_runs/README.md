# AX (TTA-26-03036) 실행 기록

패키지(`ax_package/`)와 분리해 둔다 — **zip 에 섞이면 안 되는 실행 산출물**이다.

## 20261013_프레임단위_구임계값/

AI BOX(10.128.10.179) 포맷 전에 회수한 것. 이 서버는 이후 포맷됐다.

**판정 단위를 프레임으로 바꾼 뒤, 임계값은 아직 재동결하기 전**의 실행 결과다.

| 항목 | 값 | 기준 | 판정 |
|---|---|---|---|
| TC8 Macro F1 (프레임) | 0.9481 | ≥0.90 | PASS |
| TC9 Recall (프레임) | 0.9170 | ≥0.90 | PASS |
| TC10 평균 지연 | 1,714.2 ms | ≤8,000 | PASS |

카테고리별 Recall — 쓰러짐 0.9674 / 화재 0.9763 / **연기 0.8283** / 침입 0.9327

### 설정 (이 실행 기준 — 현재 패키지와 다르다)

```
falldown  win=25  thr= 0.069653
fire      win=13  thr= 1.420899
smoke     win=25  thr=-0.008781
intrusion win=49  thr= 0.324246
```

→ 현재 패키지는 **B안**으로 재동결돼 있다(연기 win=71 등). 아래 참고.

### 파일

| | |
|---|---|
| `TC08_*`, `TC09_*`, `TC10_*` | 시험 산출물 일체 |
| `env_info.log` | 사전점검 — **구 임계값 기준** |
| `SUMMARY.csv` | 3항목 요약 |
| `run_frame.log` | 실행 로그 |
| **`frame_scores.npz`** | ★ 400건 전 프레임 1차 점수(378 KB) |
| `dump_scores.py` | 위 npz 를 뜬 스크립트 (NPU 필요, 약 90분) |

## ★ frame_scores.npz 가 핵심이다

400영상 × 전 프레임의 **평활 전 1차 점수**다. 이게 있으면 임계값·평활창·K·평가창
변형을 **재추론 없이 CPU numpy 로** 전부 돌려볼 수 있다. NPU 90분 짜리 일이 몇 초가 된다.

B안 임계값도 이걸로 찾았다. 쓰는 법:

```python
import numpy as np, json
d = np.load("frame_scores.npz", allow_pickle=True)
fps = json.loads(str(d["__fps__"]))        # {"falldown/falldown_pos_1.mp4": 24.0, ...}
raw = d["smoke/smoke_pos_1.mp4"]           # (T,) float32 — 평활 전
```

정답 구간은 패키지의 `TC08_detection_f1_Ground_Truth.csv` `이벤트구간_sec` 열.

단, 이 npz 는 **구 임계값 시점의 점수**가 아니라 **모델 출력 그대로**다 —
임계값과 무관하므로 B안에도 그대로 쓸 수 있다. 모델(`pe_full.mxq`/`yolo11m.mxq`)이
바뀌지 않는 한 유효하다.

## B안 검증은 미완

패키지에 동결된 B안 임계값은 **오프라인 계산으로만 검증**됐다(예상 Macro F1 0.9476 /
Recall 0.9574). NPU 실측은 AI BOX 가 공유 중이라 끝내지 못하고 중단했다.
→ **새 서버에서 `run_all.sh` 를 돌리는 것이 곧 이 검증이다.** 예상치와 비교할 것.
