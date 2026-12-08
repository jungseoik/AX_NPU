"""프롬프트 CSV → PE-Core text tower 임베딩 (CPU).

vision 은 NPU(MXQ)지만 text tower 는 추론 경로가 아니다 — 프롬프트당 1회만 뽑아
캐시하면 이후 전부 numpy 연산이라 CPU 로 충분하다.

입력 CSV 컬럼: ID, class, prompt
출력 npz: { emb:(N,1024) float32 L2정규화, cls:(N,) int32, prompt:(N,) str,
            extra:(N,) bool — 텍스트에서 인코딩한 것이 아니라 **외부 임베딩**을 붙인 항목 }

`--extra-features` 로 **텍스트 없이 임베딩만 있는** 프롬프트를 덧붙일 수 있다.
예: `third_party/Product-AI-mono/assets/model/text_features.json` 의 class 5(esfalldown)
72개는 prompt 필드가 제거돼 있지만 1024-d feature 가 남아 있고, 같은 PE-Core text tower
산출물이라 **같은 임베딩 공간**이다(동일 클래스 max cos 0.94~0.96 vs 교차 0.85 로 검증).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

PIA_WAVE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "PIA_Wave")


def load_prompts(csv_path: str):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    prompts = [r["prompt"].strip() for r in rows]
    cls = np.asarray([int(r["class"]) for r in rows], np.int32)
    return prompts, cls


def encode_text(prompts, model_name="PE-Core-L14-336", batch=256):
    if PIA_WAVE not in sys.path:
        sys.path.insert(0, PIA_WAVE)
    import core.vision_encoder.pe as pe
    import core.vision_encoder.transforms as transforms

    model = pe.CLIP.from_config(model_name, pretrained=True).eval()
    tok = transforms.get_text_tokenizer(model.context_length)

    out, t0 = [], time.time()
    with torch.inference_mode():
        for s in range(0, len(prompts), batch):
            f = model(text=tok(prompts[s:s + batch]))[1].float()
            f = f / f.norm(dim=-1, keepdim=True)
            out.append(f.numpy())
            n = min(s + batch, len(prompts))
            el = time.time() - t0
            print(f"[text] {n}/{len(prompts)} | {n / el:.0f} p/s | "
                  f"ETA {el / n * (len(prompts) - n) / 60:.1f}m", flush=True)
    return np.concatenate(out, 0).astype(np.float32)


def load_extra_features(spec: str):
    """`<json경로>:<원본class>:<붙일class>[:라벨]` → (emb (N,1024), 라벨 리스트, 붙일class).

    JSON 은 `[{"class":int, "prompt":str|null, "feature":[float]*1024}, ...]` 형식.
    """
    parts = spec.split(":")
    path, src_cls, dst_cls = parts[0], int(parts[1]), int(parts[2])
    tag = parts[3] if len(parts) > 3 else os.path.splitext(os.path.basename(path))[0]
    items = [x for x in json.load(open(path, encoding="utf-8")) if int(x["class"]) == src_cls]
    if not items:
        raise SystemExit(f"{path} 에 class={src_cls} 항목이 없습니다")
    emb = np.asarray([x["feature"] for x in items], np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    return emb, [f"<extra:{tag}#{i}>" for i in range(len(items))], dst_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="third_party/PIA_Wave/data/text_features_tuningfree_v2_soil최종.csv")
    ap.add_argument("--out", default="wave_npu/cache/text_feats.npz")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--extra-features", action="append", default=[],
                    help="텍스트 없이 임베딩만 붙이기: <json>:<원본class>:<붙일class>[:라벨]. 여러 번 가능")
    a = ap.parse_args()

    prompts, cls = load_prompts(a.csv)
    print(f"[text] {len(prompts)} prompts, classes={np.bincount(cls).tolist()}", flush=True)
    emb = encode_text(prompts, batch=a.batch)
    extra = np.zeros(len(prompts), bool)

    for spec in a.extra_features:
        e, lab, dst = load_extra_features(spec)
        emb = np.concatenate([emb, e], 0)
        cls = np.concatenate([cls, np.full(len(e), dst, np.int32)])
        prompts = prompts + lab
        extra = np.concatenate([extra, np.ones(len(e), bool)])
        print(f"[text] + 외부 임베딩 {len(e)}개 → class {dst}   ({spec})", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, emb=emb, cls=cls, extra=extra,
                        prompt=np.asarray(prompts, dtype=object))
    print(f"[text] saved {a.out} {emb.shape}  (외부 임베딩 {int(extra.sum())}개 포함)", flush=True)


if __name__ == "__main__":
    main()
