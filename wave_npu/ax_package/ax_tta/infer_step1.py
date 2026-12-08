#!/usr/bin/env python3
"""TC8 추론 — 4종 × 100건, 카테고리마다 자기 100건을 판정한다 (전량 NPU).

합의서 TC8 시험절차 ②③:
  ② 검증용 영상 파일을 시험대상 시스템에 동일 조건으로 입력하여 분석
  ③ 각 영상의 시스템 예측 결과를 **탐지 구간(시작~종료 프레임)** 형태로 CSV 에 저장
     (사전조건: 이벤트명·탐지 여부·탐지 시각 에 더해 탐지 구간 을 포함한다)

판정 단위는 **프레임** 이다. 정답이 `이벤트구간_sec`(클립 안의 시작~끝)으로 주어지므로
집계도 같은 해상도에서 한다 — 이 파일은 **임계값을 넘은 프레임 구간**을 그대로 남기고,
정답 구간과의 교집합으로 TP/FP/FN 을 세는 일은 `calc_f1score.py` 가 한다.
클립 단위(영상 1건 = 판정 1건) 결과는 `탐지여부`·`탐지시각(s)` 열로 **참고 병기**한다
(이벤트 인정 = 임계값 초과 K 프레임 연속).

신호 경로
  falldown / fire / smoke   PE-Core MXQ 임베딩 → 고정 프롬프트 유사도 → 규칙·평활·임계값
  intrusion                 YOLO11m MXQ 사람검출 → 프레임 최대 confidence → 평활·임계값
PE 는 임베딩 1회로 3종 점수를 다 낼 수 있지만, 각 영상은 **자기 카테고리에 대해서만**
판정하면 되므로 폴더별로 해당 카테고리만 계산한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

PE_CATS = ["falldown", "fire", "smoke"]
CFG_NAME = {"falldown": "fall"}


def load_cfg(root, cat):
    with open(os.path.join(root, "config", f"{CFG_NAME.get(cat, cat)}.json"),
              encoding="utf-8") as f:
        return json.load(f)


def videos(root, cat):
    d = os.path.join(root, "dataset", cat)
    return [(f, os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".mp4")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default="TC08_detection_f1_infer.csv")
    ap.add_argument("--scores", default="TC08_detection_f1_scores.csv")
    ap.add_argument("--device-ids", default=os.environ.get("TTA_DEVICE_IDS", "0"))
    a = ap.parse_args()

    import numpy as np
    from tqdm import tqdm

    root = os.path.abspath(a.root)
    dev = [int(x) for x in a.device_ids.split(",") if x.strip() != ""]
    spec = json.load(open(os.path.join(root, "tta_ax_3.json"), encoding="utf-8"))
    K = int(spec["판정"]["연속프레임_K"])
    cats = spec["카테고리"]

    print("[TC08] 재난 탐지 정확도 — 추론")
    print(f"  카테고리 {len(cats)}종 × 100건  |  NPU 카드 {dev}")
    print(f"  판정 단위: 프레임(정답 = 이벤트 구간)   클립 참고값: 임계값 초과 {K}프레임 연속")

    rows, srows = [], []
    t0 = time.time()

    # -------------------------------------------------------------- PE 3종
    from pe_npu.inference import MXQInferenceFull
    from wave_npu.embed import decode_video, to_model_input
    from wave_npu.score import category_scores, sims_matrix, smooth

    model = MXQInferenceFull(full_mxq_path=os.path.join(root, "MODELS", "pe_full.mxq"),
                             device_ids=dev)
    for cat in PE_CATS:
        cf = load_cfg(root, cat)
        d = np.load(os.path.join(root, "config", f"text_{CFG_NAME.get(cat, cat)}.npz"))
        txt, cls = d["emb"].astype(np.float32), d["cls"].astype(np.int32)
        vs = videos(root, cat)
        for name, path in tqdm(vs, desc=f"  {cat:9s}", unit="건", ncols=78):
            u8, _idx, fps, _n = decode_video(path)
            emb = np.concatenate([model.infer(to_model_input(u8[s:s + 32]))
                                  for s in range(0, len(u8), 32)]).astype(np.float32)
            # 캐시 임베딩과 동일하게 L2 정규화 — 빼먹으면 고정 임계값이 전혀 안 맞는다.
            emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
            raw = category_scores(sims_matrix(emb, txt), cls, tuple(cf["cats"]), rule=cf["rule"],
                                  cat2cls={k: int(v) for k, v in cf["cat2cls"].items()},
                                  normal=int(cf["normal_class"]))
            sc = smooth(raw, np.zeros(len(raw), np.int32), cf["win"])[:, int(cf["cat_index"])]
            hit = sc >= cf["thr"]
            rows.append(_row(cat, name, hit, K, fps))
            srows.append((cat, name, f"{sc.max():.6f}"))
    model.dispose()

    # -------------------------------------------------------------- YOLO 침입
    from yolo_npu.detect import YOLONPU

    cfi = load_cfg(root, "intrusion")
    y = YOLONPU(os.path.join(root, "MODELS", cfi["model"]), device_ids=dev,
                conf_thres=float(cfi["conf"]))
    for name, path in tqdm(videos(root, "intrusion"), desc="  intrusion", unit="건", ncols=78):
        frames = _read_frames(path)
        conf = []
        for s in range(0, len(frames), 32):
            for det in y.detect_batch(frames[s:s + 32]):
                p = [x[4] for x in det if int(x[5]) == 0]     # class 0 = person
                conf.append(max(p) if p else 0.0)
        arr = np.asarray(conf, np.float32)[:, None]
        sm = smooth(arr, np.zeros(len(arr), np.int32), cfi["win"])[:, 0]
        hit = sm >= cfi["thr"]
        rows.append(_row("intrusion", name, hit, K, _fps_of(path)))
        srows.append(("intrusion", name, f"{sm.max():.6f}"))
    del y

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["category", "clip", "탐지여부", "탐지시각(s)",
                    "프레임수", "fps", "탐지구간_프레임", "탐지구간_sec"])
        w.writerows(rows)
    with open(a.scores, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["category", "clip", "최대점수"])
        w.writerows(srows)

    det, nhit, ntot = {}, 0, 0
    for r in rows:
        det[r[0]] = det.get(r[0], 0) + r[2]
        nhit += sum(b - a + 1 for a, b in _parse(r[6]))
        ntot += r[4]
    print(f"  클립 탐지 {det}  (총 {sum(det.values())}건 / {len(rows)}건)")
    print(f"  탐지 프레임 {nhit:,} / 전체 {ntot:,}")
    print(f"  [저장] {a.out} / {a.scores}")
    print(f"  소요 {time.time() - t0:.1f}s")
    return 0


def _fps_of(path):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.release()
    return fps


def _read_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def _runs(mask):
    """True 가 이어지는 구간 [(시작, 끝)] — 끝 포함, 프레임 인덱스."""
    out, st = [], None
    for i, x in enumerate(mask):
        if x and st is None:
            st = i
        elif not x and st is not None:
            out.append((st, i - 1))
            st = None
    if st is not None:
        out.append((st, len(mask) - 1))
    return out


def _parse(s):
    return [tuple(int(v) for v in seg.split("-")) for seg in s.split(";") if seg]


def _row(cat, name, hit, K, fps):
    """예측 1행 — 프레임 집계용 구간 + 클립 참고값."""
    fps = float(fps or 24.0)
    rr = _runs(hit)
    return (cat, name, int(_consecutive(hit) >= K), _detect_time(hit, K, fps),
            int(len(hit)), round(fps, 4),
            ";".join(f"{a}-{b}" for a, b in rr),
            ";".join(f"{a / fps:.3f}-{(b + 1) / fps:.3f}" for a, b in rr))


def _consecutive(mask) -> int:
    run = best = 0
    for x in mask:
        run = run + 1 if x else 0
        if run > best:
            best = run
    return best


def _detect_time(hit, k, fps):
    """탐지 시각 — 임계값 초과가 K 프레임 연속으로 처음 성립한 시점(초). 미탐이면 빈 값."""
    run = 0
    for i, x in enumerate(hit):
        run = run + 1 if x else 0
        if run >= k:
            return round((i - k + 1) / float(fps or 24.0), 3)
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
