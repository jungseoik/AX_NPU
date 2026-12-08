"""항목별 **고정 설정**을 패키지로 뽑아낸다 — 시험 중 바뀌면 안 되는 값 전부.

합의서 2.2: "시험 중 모델 재학습, 모델 교체, 임계값·설정값 변경은 수행하지 않는다."
그래서 규칙·평활창·임계값·K·프롬프트 마스크를 산출물에서 읽어 `config/<항목>.json`(+ mask npz)
으로 동결한다. 추론 시점에 재탐색하지 않고 이 파일만 읽는다.

출처(어느 산출물에서 뽑았는지)를 각 설정에 `_출처` 로 남겨 추적 가능하게 한다.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

A = "wave_npu/artifacts"
S = "wave_npu/specs"

# 항목 → 프롬프트 후보 CSV. T1~T4 는 원본 PIA_Wave 세트(16,125개)를 그대로 쓴다.
SPEC_OF = {
    "fall": f"{S}/tta_4cat.json", "fire": f"{S}/tta_4cat.json", "smoke": f"{S}/tta_4cat.json",
    "loitering": f"{S}/TTA_1종_배회.json", "smoking": f"{S}/TTA_1종_흡연HF.json",
    "violence": f"{S}/cats_3cat.json",
    "elevator_fall": f"{S}/cats_3cat_v2.json", "escalator_fall": f"{S}/cats_3cat_v2.json",
}

PROMPT_CSV = {
    "fall": f"{S}/prompts_4cat.csv", "fire": f"{S}/prompts_4cat.csv",
    "smoke": f"{S}/prompts_4cat.csv",
    "loitering": f"{S}/prompts_rest5.csv", "smoking": f"{S}/prompts_rest5.csv",
    "violence": f"{S}/prompts_3cat.csv",
    "elevator_fall": f"{S}/prompts_3cat_v2.csv", "escalator_fall": f"{S}/prompts_3cat_v2.csv",
}

# 항목폴더 → (프레임설정 json, 카테고리키, 마스크 npz, 클립설정 json|None)
PE_SRC = {
    "fall":           (f"{A}/pipeline_4cat.json",     "falldown",     f"{A}/pipeline_mask.npz", None),
    "fire":           (f"{A}/pipeline_4cat.json",     "fire",         f"{A}/pipeline_mask.npz", None),
    "smoke":          (f"{A}/pipeline_4cat.json",     "smoke",        f"{A}/pipeline_mask.npz", None),
    "loitering":      (f"{A}/pipeline_loiter.json",   "loitering",    f"{A}/mask_loiter.npz",   None),
    "elevator_fall":  (f"{A}/pipeline_3cat_v2.json",  "elv_falldown", f"{A}/mask_3cat_v2.npz",  None),
    "violence":       (f"{A}/pipeline_3cat.json",     "elv_violence", f"{A}/mask_3cat.npz",     f"{A}/clip_3cat.json"),
    "smoking":        (f"{A}/pipeline_smokehf.json",  "smoking",      f"{A}/mask_smokehf.npz",  f"{A}/clip_smokehf.json"),
    "escalator_fall": (f"{A}/pipeline_3cat_v2.json",  "esc_falldown", f"{A}/mask_3cat_v2.npz",  f"{A}/clip_3cat_v2.json"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="wave_npu/specs/tta_cert_12.json")
    ap.add_argument("--out", default="wave_npu/tta_package/tta_test")
    a = ap.parse_args()

    spec = json.load(open(a.spec, encoding="utf-8"))
    cd = os.path.join(a.out, "config")
    os.makedirs(cd, exist_ok=True)
    made = []

    for it in spec["items"]:
        f, lvl, sig = it["folder"], it["level"], it["signal"]
        cfg = {"tc": it["tc"], "item": f, "level": lvl, "signal": sig,
               "model": spec["models"][sig]["mxq"]}

        if sig == "pe":
            pj, cat, mask, cj = PE_SRC[f]
            # ★ 규칙 중 zmean_margin 은 **전체 클래스 목록**으로 정규화한다 → 원본 실행과
            #   같은 카테고리 구성을 그대로 실어야 점수가 재현된다(mean_margin 은 무관하지만
            #   항목마다 다르게 두면 실수하기 쉬워 전부 기록한다).
            sp = json.load(open(SPEC_OF[f], encoding="utf-8"))
            pe_cats = [k for k, v in sp["categories"].items() if v.get("source", "pe") == "pe"]
            cfg["cats"] = pe_cats
            cfg["cat_index"] = pe_cats.index(cat)
            cfg["cat2cls"] = {k: sp["categories"][k]["cls"] for k in pe_cats}
            cfg["normal_class"] = int(sp.get("normal_class") or 0)
            d = json.load(open(pj, encoding="utf-8"))[cat]
            cfg.update(cat=cat, rule=d["rule"], win=d["win"], thr=d["thr"],
                       mask=os.path.basename(mask), _출처=os.path.basename(pj))
            if lvl == "clip":
                c = json.load(open(cj, encoding="utf-8"))[cat]
                cfg.update(rule=c["rule"], win=c["win"], k=c["k"], thr=c["thr"],
                           _출처=f"{os.path.basename(pj)} + {os.path.basename(cj)}")
            shutil.copy2(mask, os.path.join(cd, os.path.basename(mask)))
            pc = PROMPT_CSV[f]
            shutil.copy2(pc, os.path.join(cd, os.path.basename(pc)))
            cfg["prompts"] = os.path.basename(pc)

        elif sig == "yolo":
            d = json.load(open(f"{A}/pipeline_4cat.json", encoding="utf-8"))["intrusion"]
            cfg.update(cat="intrusion", rule="max_conf", win=d["win"], thr=d["thr"],
                       conf=0.25, _출처="pipeline_4cat.json")

        elif sig == "clip_ebc":
            d = json.load(open(f"{A}/crowd_direct_npu.json", encoding="utf-8"))["tuned"]
            cfg.update(cat="crowd", rule="density_sum", thr=d["thr"],
                       window=224, stride=224, tail=spec["models"][sig]["tail"],
                       _출처="crowd_direct_npu.json (tuned)",
                       _주="임계값은 NPU 양자화 배율을 포함한 값이다(fp32 기준 30명 규칙과 다름)")

        elif sig == "detcls":
            d = json.load(open(f"{A}/detcls_walljump.json", encoding="utf-8"))["clip"]
            cfg.update(cat="walljump", rule="detcls_maxprob", thr=d["thr"], k=d["k"],
                       cls_model=spec["models"]["detcls"]["mxq"], det_conf=0.25,
                       _출처="detcls_walljump.json")

        elif sig == "det":
            d = json.load(open(f"{A}/tailgate_fuse.json", encoding="utf-8"))
            cfg.update(cat="tailgate", rule="bbox_fuse", thr=d["thr"],
                       feat1=d["feat1"], feat2=d["feat2"], w=d["w"],
                       roi="roi_tailgate_manual.json", _출처="tailgate_fuse.json")
            shutil.copy2("wave_npu/specs/roi_tailgate_manual.json",
                         os.path.join(cd, "roi_tailgate_manual.json"))

        cfg["기대_F1"] = it["f1"]
        json.dump(cfg, open(os.path.join(cd, f + ".json"), "w"), ensure_ascii=False, indent=1)
        made.append((it["tc"], f, lvl, cfg.get("rule"), cfg.get("thr"), cfg.get("k")))

    print(f"{'TC':5s} {'항목':16s} {'판정':5s} {'규칙':16s} {'임계값':>14s} {'K':>4s}")
    for tc, f, lvl, r, t, k in made:
        print(f"{tc:5s} {f:16s} {lvl:5s} {str(r):16s} "
              f"{(f'{t:.6f}' if isinstance(t, float) else str(t)):>14s} {str(k or '-'):>4s}")
    print(f"\n  [저장] {cd}  ({len(made)}개 항목)")


if __name__ == "__main__":
    main()
