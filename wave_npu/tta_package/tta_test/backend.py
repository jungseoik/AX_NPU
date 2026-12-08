#!/usr/bin/env python3
"""항목별 추론 구현 — `infer_tta.py` 가 호출한다.

수치를 만들어낸 코드를 그대로 쓰기 위해 `lib/` 에 vendor 된 `wave_npu`·`pe_npu`·`yolo_npu`
를 import 한다(재구현하지 않는다 → 다른 서버에서도 같은 결과).

신호별 경로:
  pe       PE-Core MXQ 임베딩 → 고정 프롬프트 마스크와 유사도 → 규칙·평활·임계값
  yolo     YOLO11 MXQ 사람검출 → 프레임 최대 confidence → 임계값
  clip_ebc CLIP-EBC trunk MXQ + CPU 꼬리 → 224 슬라이딩 윈도우 밀도맵 합 → 임계값
  detcls   PersonDet MXQ 검출 → 크롭 → WalljumpCls MXQ → 연속 K 프레임
  det      PersonDet MXQ 검출 → bbox 관계 특징 2축 융합 → 임계값
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))


def _clip_ids(vids):
    return [os.path.basename(v) for v in vids]


def _frame_rows(vid_name, labels):
    return [(f"{vid_name}#{i}", int(v)) for i, v in enumerate(labels)]


# 프레임 점수 수집기 — 클립 재판정(clip_judge.py)이 쓴다.
# 판정 로직은 건드리지 않고 **점수만 곁다리로 모은다**(메인 결과는 그대로).
SCORES: list = []


def run_item(it, cfg, vids, dev, root):
    sig = cfg["signal"]
    SCORES.clear()
    fn = {"pe": _run_pe, "yolo": _run_yolo, "clip_ebc": _run_ebc,
          "detcls": _run_detcls, "det": _run_det}[sig]
    return fn(it, cfg, vids, dev, root)


# ---------------------------------------------------------------- PE-Core

def _run_pe(it, cfg, vids, dev, root):
    """PE-Core MXQ 임베딩 → 고정 프롬프트와 유사도 → 규칙·평활·임계값.

    점수 계산은 `wave_npu.score` 의 함수를 그대로 쓴다(재구현 금지 — 수치가 달라진다).
    `smooth` 는 비디오 경계를 넘지 않게 vid 배열을 받으므로 영상 단위로 호출한다.
    """
    from tqdm import tqdm
    from pe_npu.inference import MXQInferenceFull
    from wave_npu.embed import decode_video, to_model_input
    from wave_npu.score import category_scores, sims_matrix, smooth

    txt, cls = _text_features(root, cfg)
    cats = tuple(cfg["cats"])
    cat2cls = {k: int(v) for k, v in cfg["cat2cls"].items()}
    ci = int(cfg["cat_index"])
    model = MXQInferenceFull(full_mxq_path=os.path.join(root, "MODELS", cfg["model"]),
                             device_ids=dev)
    rows = []
    for v in tqdm(vids, desc=f"  {it['tc']} 추론", unit="건", ncols=78):
        u8, _idx, _fps, _n = decode_video(v)
        emb = np.concatenate([model.infer(to_model_input(u8[s:s + 32]))
                              for s in range(0, len(u8), 32)]).astype(np.float32)
        # ★ 캐시 임베딩과 동일하게 L2 정규화한다(embed_dataset 이 저장 전에 하는 것) —
        #   빼먹으면 유사도 스케일이 달라져 고정 임계값이 전혀 안 맞는다.
        emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
        raw = category_scores(sims_matrix(emb, txt), cls, cats, rule=cfg["rule"],
                              cat2cls=cat2cls, normal=int(cfg["normal_class"]))
        vid = np.zeros(len(raw), np.int32)                 # 영상 1건씩 처리
        sc = smooth(raw, vid, cfg["win"])[:, ci]
        name = os.path.basename(v)
        SCORES.extend((f"{name}#{i}", float(x)) for i, x in enumerate(sc))
        if cfg["level"] == "frame":
            rows += _frame_rows(name, sc >= cfg["thr"])
        else:
            run = best = 0
            for x in (sc >= cfg["thr"]):
                run = run + 1 if x else 0
                best = max(best, run)
            rows.append((name, int(best >= cfg["k"])))
    model.dispose()
    return rows


def _text_features(root, cfg):
    """고정 마스크가 가리키는 문구만 텍스트 임베딩 → (임베딩, 클래스배열).

    패키지에 `config/text_<항목>.npz` 로 **미리 넣어둔다**(시험 장비에서 텍스트 인코더를
    돌릴 필요가 없게). 없으면 그 자리에서 만든다.
    """
    cache = os.path.join(root, "config", f"text_{cfg['item']}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["emb"].astype(np.float32), d["cls"].astype(np.int32)
    raise SystemExit(f"[오류] 텍스트 임베딩이 없다: {cache}\n"
                     f"  → 패키지 생성 서버에서 `python -m wave_npu.freeze_tta_text` 를 먼저 실행할 것")


# ---------------------------------------------------------------- YOLO / 검출

def _run_yolo(it, cfg, vids, dev, root):
    from tqdm import tqdm
    from yolo_npu.detect import YOLONPU
    from wave_npu.score import smooth
    det = YOLONPU(os.path.join(root, "MODELS", cfg["model"]), device_ids=dev,
                  conf_thres=float(cfg["conf"]))
    rows = []
    for v in tqdm(vids, desc=f"  {it['tc']} 추론", unit="건", ncols=78):
        frames = _read_frames(v)
        sc = []
        for s0 in range(0, len(frames), 32):
            for d in det.detect_batch(frames[s0:s0 + 32]):
                p = [x[4] for x in d if int(x[5]) == 0]
                sc.append(max(p) if p else 0.0)
        # smooth 는 (N,C) 와 vid 배열을 받는다 — 영상 1건이라 vid 는 전부 0
        arr = np.asarray(sc, np.float32)[:, None]
        sm = smooth(arr, np.zeros(len(arr), np.int32), cfg["win"])[:, 0]
        name = os.path.basename(v)
        SCORES.extend((f"{name}#{i}", float(x)) for i, x in enumerate(sm))
        rows += _frame_rows(name, sm >= cfg["thr"])
    del det
    return rows


def _read_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def _run_ebc(it, cfg, vids, dev, root):
    """CLIP-EBC 밀도회귀 — **판정 대상 프레임만** 본다.

    이 항목은 정답이 "영상 x 분" 마다 프레임 한 장에만 매겨져 있다(영상 100 x 10분 = 1,000건).
    전 프레임(영상당 600장)을 돌면 60,000건이 나와 정답과 대응이 안 되고 60배 느리다.
    그래서 `eval_targets.csv` 가 지정한 프레임만 읽어 판정한다.
    """
    import csv as _csv
    import cv2
    from tqdm import tqdm
    from wave_npu.crowd_direct import EBCNPU, ebc_count

    want = {}
    with open(os.path.join(root, it["folder"], f"{it['prefix']}_eval_targets.csv"),
              encoding="utf-8-sig", newline="") as f:
        for r in _csv.DictReader(f):
            v, i = r["id"].rsplit("#", 1)
            want.setdefault(v, []).append(int(i))
    n = sum(len(x) for x in want.values())
    print(f"  판정 대상: 영상 {len(want)}개의 프레임 {n}장 "
          f"(전 프레임이 아니라 정답이 매겨진 프레임만)")

    sess = EBCNPU(os.path.join(root, "MODELS", cfg["model"]), dev,
                  os.path.join(root, "MODELS", cfg["tail"]))
    rows = []
    for v in tqdm(vids, desc=f"  {it['tc']} 추론", unit="건", ncols=78):
        name = os.path.basename(v)
        idxs = sorted(want.get(name, []))
        if not idxs:
            continue
        cap = cv2.VideoCapture(v)
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                continue
            rows.append((f"{name}#{i}", int(ebc_count(sess, None, fr) >= cfg["thr"])))
        cap.release()
    sess.dispose()
    return rows


def _run_detcls(it, cfg, vids, dev, root):
    """검출(YOLO11m) → 사람 크롭 → 2클래스 분류기 → 프레임 점수 = 사람별 최대 이벤트 확률.

    `wave_npu.twostage.run_detcls` 와 같은 규약이다(크롭 확장·최소 박스·프레임당 상한).
    """
    from tqdm import tqdm
    from yolo_npu.detect import YOLONPU
    from wave_npu.twostage import (MAX_PERSON_PER_FRAME, MIN_PERSON_BOX, MXQModel,
                                   cls_preprocess, expand_box)
    det = YOLONPU(os.path.join(root, "MODELS", cfg["model"]), device_ids=dev,
                  conf_thres=float(cfg["det_conf"]))
    cls = MXQModel(os.path.join(root, "MODELS", cfg["cls_model"]), dev)
    ei, ex = int(cfg["event_index"]), float(cfg["expand"])
    rows = []
    for v in tqdm(vids, desc=f"  {it['tc']} 추론", unit="건", ncols=78):
        frames = _read_frames(v)
        sc = []
        for s0 in range(0, len(frames), 32):
            blk = frames[s0:s0 + 32]
            crops, owner = [], []
            for bi, (d, fr) in enumerate(zip(det.detect_batch(blk), blk)):
                H, W = fr.shape[:2]
                for x1, y1, x2, y2, _c, _k in [x for x in d
                                               if int(x[5]) == 0][:MAX_PERSON_PER_FRAME]:
                    x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, W, H, ex)
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(W, int(x2)), min(H, int(y2))
                    if x2 - x1 < MIN_PERSON_BOX or y2 - y1 < MIN_PERSON_BOX:
                        continue
                    crops.append(cls_preprocess(fr[y1:y2, x1:x2], int(cfg["cls_size"])))
                    owner.append(bi)
            prob = (cls.infer(np.stack(crops)).reshape(len(crops), -1)[:, ei]
                    if crops else None)
            own = np.asarray(owner, int)
            for bi in range(len(blk)):
                w = prob[own == bi] if crops else np.zeros(0)
                sc.append(float(w.max()) if len(w) else 0.0)
        run = best = 0
        for x in (np.asarray(sc) >= cfg["thr"]):
            run = run + 1 if x else 0
            best = max(best, run)
        rows.append((os.path.basename(v), int(best >= cfg["k"])))
    del det
    cls.dispose()
    return rows


def _run_det(it, cfg, vids, dev, root):
    """두 사람 bbox 관계 특징 2축을 **동결된 평균·표준편차**로 z-정규화해 가중합.

    평가셋 통계를 쓰지 않으므로 클립 하나만 보고 판정된다(freeze_tailgate 참조).
    """
    from tqdm import tqdm
    from yolo_npu.detect import YOLONPU
    from wave_npu.tailgate_fuse import bbox_frame_feats
    f1, f2 = cfg["feat1"], cfg["feat2"]
    det = YOLONPU(os.path.join(root, "MODELS", cfg["model"]), device_ids=dev,
                  conf_thres=float(cfg["det_conf_cache"]))
    rows = []
    for v in tqdm(vids, desc=f"  {it['tc']} 추론", unit="건", ncols=78):
        frames = _read_frames(v)
        H, W = frames[0].shape[:2]
        # 캐시 conf 로 한 번 검출해 두고, 특징별 conf 는 numpy 로 걸러 쓴다(원본과 동일)
        raw = []
        for s0 in range(0, len(frames), 32):
            for i, d in enumerate(det.detect_batch(frames[s0:s0 + 32])):
                raw += [[s0 + i, *map(float, x[:6])] for x in d if int(x[5]) == 0]
        R = np.asarray(raw, np.float32).reshape(-1, 7)
        s = 0.0
        for o, wt in ((f1, cfg["w"]), (f2, 1 - cfg["w"])):
            per = bbox_frame_feats(R, len(frames), [], W, H, o["conf"], o["roi"])
            q = float(np.quantile(per[:, o["index"]], o["quantile"]))
            s += wt * (q - o["mean"]) / (o["std"] + 1e-9)
        rows.append((os.path.basename(v), int(s >= cfg["thr"])))
    del det
    return rows
