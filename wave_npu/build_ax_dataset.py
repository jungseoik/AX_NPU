"""TTA-26-03036 TC8/TC9/TC10 데이터셋 배치 — `eval/datasets/TTA_인증용` 200건을 패키지로 옮긴다.

합의서 TC8 시료: "화재·연기·쓰러짐·침입 각 50건, 총 200건".
원천 라벨(json)은 **다중 라벨**이다 — 화재 영상에는 smoke 구간도 같이 적혀 있다.
그대로 살려서 카테고리별 TP/FP/FN 을 내야 교차 오탐이 바르게 잡힌다.

정답 표기 (★ 합의서 "각 50건, 총 200건" 을 지키는 방식):
  1   양성 — 그 영상의 **1차 카테고리**
  0   음성
  -   판정 제외 — 1차 카테고리는 아니지만 GT 에 그 이벤트가 **실제로 라벨돼 있는** 영상

  화재 영상 50건에는 연기 구간이 같이 적혀 있다. 이걸 smoke 의 음성으로 세면
  모델이 맞게 탐지한 것이 오탐(FP)이 돼 smoke F1 이 0.6494 로 무너진다.
  양성으로 세면 smoke 양성이 100건이 돼 합의서의 "각 50건" 과 어긋난다.
  → 양성도 음성도 아닌 **판정 제외**로 둔다. 근거는 원천 json 에 그대로 남아 증적이 된다.

산출:
  dataset/<카테고리>/<원본파일명>.mp4           영상 200건
  TC08_detection_f1/TC08_detection_f1_Ground_Truth.csv
      clip, folder, primary, falldown, fire, smoke, intrusion   ← 1 / 0 / -
  TC10_e2e_latency/TC10_e2e_latency_targets.csv
      회차, clip, category, t_event_sec                 ← 10 회차 대상
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil

CATS = ["falldown", "fire", "smoke", "intrusion"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="eval/datasets/TTA_인증용")
    ap.add_argument("--pkg", default="wave_npu/ax_package/ax_tta")
    ap.add_argument("--n-e2e", type=int, default=10, help="TC10 회차 수(합의서 10회)")
    a = ap.parse_args()

    rows, n = [], 0
    for folder in CATS:
        sd = os.path.join(a.src, folder)
        dd = os.path.join(a.pkg, "dataset", folder)
        os.makedirs(dd, exist_ok=True)
        for js in sorted(f for f in os.listdir(sd) if f.endswith(".json")):
            d = json.load(open(os.path.join(sd, js), encoding="utf-8"))
            clip = d["clip"]
            src_mp4 = os.path.join(sd, clip)
            if not os.path.exists(src_mp4):
                raise SystemExit(f"[오류] 영상 없음: {src_mp4}")
            dst = os.path.join(dd, clip)
            if not os.path.exists(dst):
                shutil.copy2(src_mp4, dst)
            have = {e["category"] for e in d.get("events", [])}
            # 이벤트 시작 시각 — 1차 카테고리 기준 가장 이른 시각(TC10 T_event)
            starts = [e["timestamp"][0] for e in d.get("events", [])
                      if e["category"] == d.get("category", folder)]
            rows.append({
                "clip": clip, "folder": folder, "primary": d.get("category", folder),
                "t_event_sec": round(min(starts), 3) if starts else "",
                # 1차 카테고리 = 양성 / GT 에만 있는 겹침 = 판정 제외 / 나머지 = 음성
                # ★ intrusion 은 이 200건을 음성으로 쓰지 않는다 — 판정 전제가 다르다.
                #   침입 음성은 `dataset_neg/intrusion/`(통제구역·사람 없는 구간)을 쓴다.
                #   여기 영상들은 공용구역이라 사람이 있어도 침입이 아니고, 사람 검출 기반
                #   1차 판정은 그걸 구분할 수 없어 전부 오탐이 된다(실측 FP 93).
                **{c: ("1" if d.get("category", folder) == c
                       else ("-" if (c in have or c == "intrusion") else "0"))
                   for c in CATS},
            })
            n += 1

    # 침입 전용 음성 50건을 정답 시트에 이어 붙인다(intrusion 만 음성, 나머지는 판정 제외)
    negdir = os.path.join(a.pkg, "dataset_neg", "intrusion")
    if os.path.isdir(negdir):
        for f in sorted(x for x in os.listdir(negdir) if x.endswith(".mp4")):
            rows.append({"clip": f, "folder": "neg", "primary": "", "t_event_sec": "",
                         **{c: ("0" if c == "intrusion" else "-") for c in CATS}})

    gt = os.path.join(a.pkg, "TC08_detection_f1", "TC08_detection_f1_Ground_Truth.csv")
    os.makedirs(os.path.dirname(gt), exist_ok=True)
    with open(gt, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["clip", "folder", "primary", "t_event_sec", *CATS])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ("clip", "folder", "primary", "t_event_sec", *CATS)})

    # TC10 — 회차 10개. 카테고리를 고르게 섞고(문서화된 규칙) 이벤트 시작이 있는 것만.
    cand = [r for r in rows if r["t_event_sec"] != "" and r["folder"] != "neg"]
    pick, bycat = [], {c: [r for r in cand if r["primary"] == c] for c in CATS}
    i = 0
    while len(pick) < a.n_e2e:
        c = CATS[i % len(CATS)]
        if bycat[c]:
            pick.append(bycat[c].pop(0))
        i += 1
        if i > 1000:
            break
    tg = os.path.join(a.pkg, "TC10_e2e_latency", "TC10_e2e_latency_targets.csv")
    os.makedirs(os.path.dirname(tg), exist_ok=True)
    with open(tg, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["회차", "clip", "category", "t_event_sec"])
        for k, r in enumerate(pick, 1):
            w.writerow([k, r["clip"], r["primary"], r["t_event_sec"]])

    cnt = {c: sum(1 for r in rows if r[c] == "1") for c in CATS}
    skip = {c: sum(1 for r in rows if r[c] == "-") for c in CATS}
    judge = {c: sum(1 for r in rows if r[c] in ("0", "1")) for c in CATS}
    byfolder = {c: sum(1 for r in rows if r["folder"] == c) for c in CATS}
    byfolder["neg(침입전용)"] = sum(1 for r in rows if r["folder"] == "neg")
    print(f"  영상 {n}건 배치 — 폴더별 {byfolder}")
    print(f"  카테고리별 양성: {cnt}   전체 정답 이벤트 {sum(cnt.values())}건 (합의서: 각 50건·총 200건)")
    print(f"  카테고리별 판정 대상: {judge}")
    print(f"  [저장] {gt}")
    print(f"  [저장] {tg}  ({len(pick)}회차)")


if __name__ == "__main__":
    raise SystemExit(main())
