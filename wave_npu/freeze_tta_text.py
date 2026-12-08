"""선택된 프롬프트의 텍스트 임베딩을 패키지에 **미리 넣는다**.

시험 장비에서는 PE 텍스트 인코더(torch)를 돌릴 필요가 없어야 한다 — 비전 인코더만 NPU 로
돌리고, 텍스트 쪽은 고정된 결과를 읽어 쓴다. 프롬프트가 동결돼 있으니 임베딩도 상수다.

기존 `cache/text_feats*.npz` 에서 **마스크가 가리키는 행만** 꺼내 저장한다
(텍스트 인코더를 다시 돌리지 않으므로 수치가 바뀔 여지가 없다).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

# 항목 → (전체 텍스트 임베딩 npz, 그 항목이 쓰는 프롬프트 클래스 번호)
TEXT_SRC = {
    "fall":           ("wave_npu/cache/text_feats.npz",        1),
    "fire":           ("wave_npu/cache/text_feats.npz",        2),
    "smoke":          ("wave_npu/cache/text_feats.npz",        3),
    "loitering":      ("wave_npu/cache/text_feats_rest5.npz",  7),
    "smoking":        ("wave_npu/cache/text_feats_rest5.npz",  8),
    "violence":       ("wave_npu/cache/text_feats_3cat.npz",   6),
    "elevator_fall":  ("wave_npu/cache/text_feats_3cat_v2.npz", 4),
    "escalator_fall": ("wave_npu/cache/text_feats_3cat_v2.npz", 5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="wave_npu/tta_package/tta_test")
    a = ap.parse_args()

    cd = os.path.join(a.pkg, "config")
    print(f"{'항목':16s} {'전체':>8s} {'선택':>7s} {'cls':>4s} {'차원':>6s}")
    for item, (src, cls_no) in TEXT_SRC.items():
        cp = os.path.join(cd, item + ".json")
        if not os.path.exists(cp):
            print(f"  [!] 설정 없음: {cp}")
            continue
        cfg = json.load(open(cp, encoding="utf-8"))
        d = np.load(src)
        emb = d["emb"] if "emb" in d else d[d.files[0]]
        cls = d["cls"] if "cls" in d else d[d.files[1]]
        m = np.load(os.path.join(cd, cfg["mask"]))
        sel = m["mask"] if "mask" in m else m[m.files[0]]
        sel = sel.astype(bool) if sel.dtype == bool else np.isin(np.arange(len(emb)), sel)
        e, c = emb[sel].astype(np.float32), cls[sel].astype(np.int32)
        np.savez_compressed(os.path.join(cd, f"text_{item}.npz"), emb=e, cls=c)
        cfg["cls"] = cls_no
        cfg["normal_class"] = 0
        json.dump(cfg, open(cp, "w"), ensure_ascii=False, indent=1)
        print(f"{item:16s} {len(emb):8d} {len(e):7d} {cls_no:4d} {e.shape[1]:6d}")
    print(f"\n  [저장] {cd}/text_<항목>.npz")


if __name__ == "__main__":
    main()
