"""2-stage 검출 — 운영 모듈(Product-AI-mono) 로직을 NPU로 이식.

왜 2-stage 인가: 전역 336² 임베딩 하나로는 **화면 일부의 작은 사건**을 못 잡는다.
실측에서 흡연 0.579 / 월담 0.601 / 따라들어가기 0.416 으로 무너진 원인이 이것이다.
운영 모듈은 전부 `검출기로 사람 박스를 잡아 크롭 → 확대해서 2단 모델에 투입` 한다.

  흡연(adlib_smoking) : YOLO(person) → 크롭 → PE-Core → 흡연/정상 프롬프트 top-K 투표
  월담(yonsei_walljump) / 따라들어가기(yonsei_tailgate)
                       : PersonDet → 크롭 → WalljumpCls(2class) → softmax[0] ≥ thr

여기서는 **흡연**을 구현한다(필요 모델이 전부 MXQ 로 이미 있다).
월담/따라들어가기는 PersonDet·WalljumpCls MXQ 컴파일 후 같은 골격에 붙인다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

# 운영 adlib_smoking/config.py 값
OD_CONF = 0.5
MIN_PERSON_BOX = 8
PERSON_EXPAND_RATIO = 0.0
TOP_CANDIDATE = 13
PE_SIZE = 336
MAX_PERSON_PER_FRAME = 8


def expand_box(x1, y1, x2, y2, W, H, ratio: float):
    if ratio <= 0:
        return x1, y1, x2, y2
    dw, dh = (x2 - x1) * ratio / 2, (y2 - y1) * ratio / 2
    return (max(0, x1 - dw), max(0, y1 - dh), min(W, x2 + dw), min(H, y2 + dh))


def pe_preprocess(crop_bgr) -> np.ndarray:
    """사람 크롭 → PE 입력 (3,336,336). pe_npu.preprocess 와 동일 규약(RGB, /255, 0.5 정규화)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    im = cv2.resize(rgb, (PE_SIZE, PE_SIZE), interpolation=cv2.INTER_LINEAR)
    x = im.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def frame_score_smoking(crop_embs: np.ndarray, txt: np.ndarray, is_evt: np.ndarray,
                        topk: int = TOP_CANDIDATE, rule: str = "margin") -> float:
    """사람 크롭 임베딩들 → 프레임 점수. 한 명이라도 흡연이면 양성이므로 크롭 최대값.

    rule="topk"   운영 adlib_smoking 방식 — 상위 topk 중 이벤트 프롬프트 비율.
                  프롬프트 수가 많고 불균형하면 0/1 로 포화돼 변별력이 떨어진다(실측 0.548).
    rule="margin" 이벤트 프롬프트 평균 − 정상 프롬프트 평균. 프롬프트 개수 불균형에 둔감하고
                  연속값이라 임계값을 세밀하게 잡을 수 있다(다른 카테고리에서 가장 좋았던 규칙).
    """
    if len(crop_embs) == 0:
        return 0.0
    s = crop_embs @ txt.T                                   # (P, N)
    if rule == "topk":
        k = min(topk, s.shape[1])
        top = np.argpartition(-s, k - 1, axis=1)[:, :k]
        return float(is_evt[top].mean(1).max())
    return float((s[:, is_evt].mean(1) - s[:, ~is_evt].mean(1)).max())


def run_smoking(a):
    from pe_npu.inference import MXQInferenceFull
    from yolo_npu.detect import YOLONPU
    from . import data

    temb, cls, _ = data.load_text(a.text)
    evt = cls == a.event_cls
    nrm = cls == 0
    sel = evt | nrm
    txt = temb[sel]
    is_evt = evt[sel]
    txt = txt / (np.linalg.norm(txt, axis=1, keepdims=True) + 1e-12)
    print(f"[프롬프트] 이벤트 {int(is_evt.sum())} / 정상 {int((~is_evt).sum())}  (top-{a.topk} 투표)")

    devs = [int(x) for x in a.device_ids.split(",")]
    det = YOLONPU.load("yolo11m", "single", device_ids=devs, conf_thres=a.od_conf)
    pe = MXQInferenceFull.from_hf(scheme="single", device_ids=devs)
    print(f"[NPU] YOLO {len(det)}카드 + PE {len(pe)}카드")

    clips = sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4")))
    out = {}
    for p in tqdm(clips, desc=f"  2-stage {a.item}", unit="건", ncols=78):
        cap = cv2.VideoCapture(p)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if not frames:
            continue
        scores = []
        for s in range(0, len(frames), a.batch):
            blk = frames[s:s + a.batch]
            dets = det.detect_batch(blk)
            crops, owner = [], []
            for bi, (d, fr) in enumerate(zip(dets, blk)):
                H, W = fr.shape[:2]
                ppl = [x for x in d if int(x[5]) == 0][:MAX_PERSON_PER_FRAME]
                for x1, y1, x2, y2, conf, _ in ppl:
                    x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, W, H, a.expand)
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(W, int(x2)), min(H, int(y2))
                    if x2 - x1 < MIN_PERSON_BOX or y2 - y1 < MIN_PERSON_BOX:
                        continue
                    crops.append(pe_preprocess(fr[y1:y2, x1:x2]))
                    owner.append(bi)
            if crops:
                emb = pe.infer(np.stack(crops))
                emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
            owner = np.asarray(owner, int)
            for bi in range(len(blk)):
                scores.append(frame_score_smoking(
                    emb[owner == bi] if crops else np.zeros((0, 1024), np.float32),
                    txt, is_evt, a.topk, a.rule))
        out[os.path.splitext(os.path.basename(p))[0]] = np.asarray(scores, np.float32)
    del det
    pe.dispose()

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"[저장] {a.out}  ({len(out)}클립)")


# ---------------------------------------------------------------- 검출기 + 분류기 2-stage
class MXQModel:
    """단일 입력/단일 출력 MXQ 래퍼. 카드당 1모델 + 멀티스레드 동기 infer(공식 권장 패턴)."""

    def __init__(self, mxq_path: str, device_ids, slots: int = 8):
        import qbruntime
        from concurrent.futures import ThreadPoolExecutor
        self.accs, self.models = [], []
        for d in device_ids:
            acc = qbruntime.Accelerator(d)
            m = qbruntime.Model(mxq_path)
            m.launch(acc)
            self.accs.append(acc)
            self.models.append(m)
        self.n = len(self.models)
        self.pool = ThreadPoolExecutor(max_workers=slots * self.n)

    def infer(self, x: np.ndarray) -> np.ndarray:
        """x: (B,3,H,W) float32 → (B, ...). NPU 입력은 HWC 이므로 여기서 전치한다."""
        out = [None] * len(x)

        def work(i):
            hwc = np.ascontiguousarray(x[i].transpose(1, 2, 0))
            o = self.models[i % self.n].infer(hwc)
            out[i] = np.asarray(o[0] if isinstance(o, (list, tuple)) else o)
        list(self.pool.map(work, range(len(x))))
        return np.stack(out)

    def dispose(self):
        self.pool.shutdown(wait=False)
        for m in self.models:
            try:
                m.dispose()
            except Exception:
                pass


def cls_preprocess(crop_bgr, size=224) -> np.ndarray:
    """분류기 입력 — letterbox + RGB + /255 (compile_prod calib 과 동일 규약)."""
    from .compile_prod import letterbox
    lb, _, _ = letterbox(crop_bgr, size)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def run_detcls(a):
    """운영 yonsei_walljump / adlib_smoking(CLS판) 구조:
    검출기로 사람 박스 → 크롭 → 2클래스 분류기 → 프레임 점수 = 사람별 최대 이벤트 확률.
    """
    from yolo_npu.detect import YOLONPU

    devs = [int(x) for x in a.device_ids.split(",")]
    det = YOLONPU.load("yolo11m", "single", device_ids=devs, conf_thres=a.od_conf)
    cls = MXQModel(a.cls_mxq, devs)
    print(f"[NPU] 검출 YOLO11 {len(det)}카드 + 분류 {os.path.basename(a.cls_mxq)} {cls.n}카드")

    clips = sorted(glob.glob(os.path.join(a.root, a.item, "*.mp4")))
    out = {}
    for p in tqdm(clips, desc=f"  det+cls {a.item}", unit="건", ncols=78):
        cap = cv2.VideoCapture(p)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        if not frames:
            continue
        scores = []
        for s in range(0, len(frames), a.batch):
            blk = frames[s:s + a.batch]
            crops, owner = [], []
            for bi, (d, fr) in enumerate(zip(det.detect_batch(blk), blk)):
                H, W = fr.shape[:2]
                for x1, y1, x2, y2, conf, c in [x for x in d if int(x[5]) == 0][:MAX_PERSON_PER_FRAME]:
                    x1, y1, x2, y2 = expand_box(x1, y1, x2, y2, W, H, a.expand)
                    # 검출 박스가 화면 밖으로 삐져나올 수 있어 프레임 안으로 자른다
                    # (클램프 없이는 폭/높이 0 크롭이 나와 letterbox 에서 0 나눗셈)
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(W, int(x2)), min(H, int(y2))
                    if x2 - x1 < MIN_PERSON_BOX or y2 - y1 < MIN_PERSON_BOX:
                        continue
                    crops.append(cls_preprocess(fr[y1:y2, x1:x2], a.cls_size))
                    owner.append(bi)
            prob = None
            if crops:
                raw = cls.infer(np.stack(crops)).reshape(len(crops), -1)
                prob = raw[:, a.event_index]            # 이벤트 클래스 확률(softmax 출력)
            owner = np.asarray(owner, int)
            for bi in range(len(blk)):
                v = prob[owner == bi] if crops else np.zeros(0)
                scores.append(float(v.max()) if len(v) else 0.0)
        out[os.path.splitext(os.path.basename(p))[0]] = np.asarray(scores, np.float32)
    del det
    cls.dispose()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"[저장] {a.out}  ({len(out)}클립)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", default="smoking")
    ap.add_argument("--root", default="eval/datasets/TTA_2종_흡연_배회")
    ap.add_argument("--text", default="wave_npu/cache/text_feats_rest5.npz")
    ap.add_argument("--event-cls", type=int, default=8, help="흡연=8 (prompts_rest5 기준)")
    ap.add_argument("--topk", type=int, default=TOP_CANDIDATE)
    ap.add_argument("--od-conf", type=float, default=OD_CONF)
    ap.add_argument("--rule", default="margin", choices=["margin", "topk"])
    ap.add_argument("--expand", type=float, default=PERSON_EXPAND_RATIO)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--out", default="wave_npu/cache/twostage_smoking.npz")
    ap.add_argument("--mode", default="pe", choices=["pe", "detcls"],
                    help="pe=PE-Core 검색(adlib_smoking) / detcls=검출+전용분류기(yonsei_walljump)")
    ap.add_argument("--cls-mxq", default=None, help="detcls: 분류기 MXQ 경로")
    ap.add_argument("--cls-size", type=int, default=224)
    ap.add_argument("--event-index", type=int, default=0,
                    help="분류기 출력에서 이벤트 클래스 인덱스 (walljump=0, SmokingCls abnormal=0)")
    a = ap.parse_args()
    if a.mode == "detcls":
        run_detcls(a)
    else:
        run_smoking(a)


if __name__ == "__main__":
    main()
