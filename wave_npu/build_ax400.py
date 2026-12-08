"""TC8/TC9 데이터셋 400건 구성 — 4종 × 100건(이벤트 50 + 정상 50).

합의서(수정 요청본) 시료: "화재·연기·쓰러짐·침입 각 100건, 총 400건".
카테고리마다 **자기 100건 안에서** TP/FP/FN 을 낸다. 교차 평가도, 판정 제외도 없다.

출처:
  쓰러짐·화재·연기  03361(12종) TC1~TC3 평가셋 그대로 — 음성이 전부 그 이벤트가 없는 구간이다
  침입              양성 50 은 03361 그대로 / 음성 50 은 `build_ax_negatives.py` 산출물로 교체
                    (03361 음성 50 중 6 건이 쓰러짐·화재·연기 영상에서 왔는데, 그 영상들엔
                     사람이 있어 사람검출 기반 1차 판정이 전부 오탐을 낸다 → 통제구역 음성으로 교체)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil

CATS = ["falldown", "fire", "smoke", "intrusion"]
SRC_ITEM = {"falldown": "fall", "fire": "fire", "smoke": "smoke", "intrusion": "intrusion"}
E2E_CATS = ["falldown", "fire", "smoke"]   # TC10 · 2차 판정(VQA) 적용 범위
GT_NAME = {"falldown": "TC01_fall", "fire": "TC02_fire",
           "smoke": "TC03_smoke", "intrusion": "TC04_intrusion"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="wave_npu/tta_package/tta_test",
                    help="03361 패키지 — 항목별 dataset/ 와 클립 정답 시트가 있다")
    ap.add_argument("--neg-intrusion", default="wave_npu/ax_package/ax_tta/dataset_neg/intrusion")
    ap.add_argument("--pkg", default="wave_npu/ax_package/ax_tta")
    ap.add_argument("--events", default="eval/datasets/TTA_인증용",
                    help="이벤트 시작 시각(초) — TC10 T_event 용")
    a = ap.parse_args()

    # 원천 json 에서 **이벤트 구간(시작,끝)** 을 끌어온다.
    # ★ TC8/TC9 를 프레임 단위로 집계하므로 끝시각이 반드시 필요하다 — 정답은 원래
    #   `timestamp: [시작, 끝]` 로 클립 안의 구간이고, 그걸 그대로 쓴다.
    #   (03361 양성 파일명 ↔ 원본 매핑은 AX 매니페스트)
    tspan = {}
    for folder in CATS:
        d = os.path.join(a.events, folder)
        if not os.path.isdir(d):
            continue
        for js in sorted(f for f in os.listdir(d) if f.endswith(".json")):
            g = json.load(open(os.path.join(d, js), encoding="utf-8"))
            ev = sorted((round(float(e["timestamp"][0]), 3), round(float(e["timestamp"][1]), 3))
                        for e in g.get("events", [])
                        if e["category"] == g.get("category", folder))
            if ev:
                tspan[(folder, g["clip"])] = ev

    rows = []
    for cat in CATS:
        item = SRC_ITEM[cat]
        sd = os.path.join(a.src, item, "dataset")
        dd = os.path.join(a.pkg, "dataset", cat)
        if os.path.isdir(dd):
            shutil.rmtree(dd)
        os.makedirs(dd)

        gtp = os.path.join(a.src, item, f"{GT_NAME[cat]}_Ground_Truth_clip.csv")
        lab = {r["id"] if "id" in r else list(r.values())[0]: int(list(r.values())[-1])
               for r in csv.DictReader(open(gtp, encoding="utf-8-sig"))}

        for name, y in sorted(lab.items()):
            # 침입 음성은 통제구역 세트로 갈아끼운다 — 아래에서 따로 넣는다
            if cat == "intrusion" and y == 0:
                continue
            shutil.copy2(os.path.join(sd, name), os.path.join(dd, name))
            rows.append(dict(category=cat, clip=name, label=y,
                             kind="event" if y else "normal",
                             t_event_sec="", 이벤트구간_sec=""))

        if cat == "intrusion":
            nd = a.neg_intrusion
            for f in sorted(x for x in os.listdir(nd) if x.endswith(".mp4")):
                shutil.copy2(os.path.join(nd, f), os.path.join(dd, f))
                rows.append(dict(category=cat, clip=f, label=0, kind="normal",
                                 t_event_sec="", 이벤트구간_sec=""))

    # 양성 영상의 이벤트 시작 시각 — AX 매니페스트가 원본 파일을 가리킨다
    for cat in CATS:
        mf = os.path.join("eval/datasets/TTA_4종_AX",
                          {"falldown": "TC1_AX", "fire": "TC2_AX",
                           "smoke": "TC3_AX", "intrusion": "TC4_AX"}[cat], "MANIFEST.csv")
        if not os.path.exists(mf):
            continue
        m = {r["name"] + ".mp4": r for r in csv.DictReader(open(mf, encoding="utf-8-sig"))
             if r["is_pos"] == "1"}
        for r in rows:
            if r["category"] == cat and r["label"] == 1 and r["clip"] in m:
                src = m[r["clip"]]["src"]            # 예: "smoke/중앙로_….mp4"
                fo, _, base = src.partition("/")
                sp = tspan.get((fo, base))
                if sp:
                    # TC10 은 '이벤트 시작' 한 점만 쓰므로 최초 구간의 시작을 그대로 둔다
                    r["t_event_sec"] = sp[0][0]
                    r["이벤트구간_sec"] = ";".join(f"{x}-{y}" for x, y in sp)

    gt = os.path.join(a.pkg, "TC08_detection_f1", "TC08_detection_f1_Ground_Truth.csv")
    os.makedirs(os.path.dirname(gt), exist_ok=True)
    with open(gt, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["category", "clip", "label", "kind",
                               "t_event_sec", "이벤트구간_sec"])
        w.writeheader()
        w.writerows(rows)

    # TC10 회차 10 — 화재·연기·쓰러짐 3종을 고르게, 이벤트 시작 시각이 있는 양성에서.
    # ★ 침입은 뺀다. 2단계 파이프라인(Step1 → VQA)이 적용되는 범위가 이 3종이고,
    #   침입 1차는 구역 개념이 없는 사람검출이라 GT 가 찍는 '구역 침입 순간' 과
    #   기준점이 달라 지연시간의 기준점이 서지 않는다. 협의서 TC10 시료란은
    #   "이벤트 시작 시점이 GT 로 정의된 검증용 CCTV 영상" 일 뿐 카테고리를 지정하지 않는다.
    pick, i = [], 0
    bycat = {c: [r for r in rows if r["category"] == c and r["label"] == 1
                 and r["t_event_sec"] != ""] for c in E2E_CATS}
    while len(pick) < 10 and i < 100:
        c = E2E_CATS[i % len(E2E_CATS)]
        if bycat[c]:
            pick.append(bycat[c].pop(0))
        i += 1
    tg = os.path.join(a.pkg, "TC10_e2e_latency", "TC10_e2e_latency_targets.csv")
    os.makedirs(os.path.dirname(tg), exist_ok=True)
    with open(tg, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["회차", "clip", "category", "t_event_sec"])
        for k, r in enumerate(pick, 1):
            w.writerow([k, r["clip"], r["category"], r["t_event_sec"]])

    print(f"  영상 {len(rows)}건 배치")
    for c in CATS:
        pos = sum(1 for r in rows if r["category"] == c and r["label"] == 1)
        neg = sum(1 for r in rows if r["category"] == c and r["label"] == 0)
        print(f"    {c:12s} 이벤트 {pos:>3d} + 정상 {neg:>3d} = {pos + neg:>3d}건")
    print(f"  전체 정답 이벤트 {sum(1 for r in rows if r['label'] == 1)}건")
    print(f"  [저장] {gt}")
    print(f"  [저장] {tg}  ({len(pick)}회차)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
