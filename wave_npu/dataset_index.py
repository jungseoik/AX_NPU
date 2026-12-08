"""eval/datasets/ 의 TTA 평가 데이터셋 전체 인덱스 — 구조·건수·라벨 형식 일람.

    python -m wave_npu.dataset_index            # 표로 출력
    python -m wave_npu.dataset_index --check    # 전수 무결성 검증(느림)
    python -m wave_npu.dataset_index --json <경로>

TTA-26-03361 12종 시험항목(T1~T12)과 데이터셋 폴더의 대응을 한 곳에서 관리한다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

# TTA 시험항목 ↔ (데이터셋 폴더, 항목 폴더)
TTA_ITEMS = [
    ("T1",  "쓰러짐",                 "TTA_인증용",                 "falldown",   "json"),
    ("T2",  "화재",                   "TTA_인증용",                 "fire",       "json"),
    ("T3",  "연기",                   "TTA_인증용",                 "smoke",      "json"),
    ("T4",  "침입",                   "TTA_인증용",                 "intrusion",  "json"),
    ("T5",  "배회",                   "TTA_2종_흡연_배회",          "loitering",  "csv"),
    ("T6",  "폭력",                   "TTA_3종_엘쓰_에쓰_엘폭",     "elv_violence", "csv"),
    ("T7",  "흡연",                   "TTA_2종_흡연_배회",          "smoking",    "csv"),
    ("T8",  "군중 혼잡",              "TTA_1종_군중혼잡",           "crowd",      "csv"),
    ("T9",  "엘리베이터 내 쓰러짐",   "TTA_3종_엘쓰_에쓰_엘폭",     "elv_falldown", "csv"),
    ("T10", "에스컬레이터 내 쓰러짐", "TTA_3종_엘쓰_에쓰_엘폭",     "esc_falldown", "csv"),
    ("T11", "월담",                   "TTA_2종_월담_따라들어가기",  "walljump",   "csv"),
    ("T12", "따라 들어가기",          "TTA_2종_월담_따라들어가기",  "tailgate",   "csv"),
]
ROOT = "eval/datasets"


def scan(ds: str, item: str, fmt: str, root: str = ROOT) -> dict:
    d = os.path.join(root, ds, item)
    if not os.path.isdir(d):
        return {"exists": False}
    mp4 = sorted(glob.glob(f"{d}/*.mp4"))
    lab = sorted(glob.glob(f"{d}/*.{fmt}"))
    out = {"exists": True, "n": len(mp4), "label": len(lab),
           "mb": round(sum(os.path.getsize(p) for p in mp4) / 1e6, 1)}
    mf = os.path.join(root, ds, "MANIFEST.csv")
    if os.path.exists(mf):
        rows = [r for r in csv.DictReader(open(mf, encoding="utf-8-sig"))
                if r.get("item") == item]
        if rows:
            out["pos"] = sum(int(r["is_pos"]) for r in rows)
            out["neg"] = len(rows) - out["pos"]
            fr = sum(int(r["frames_video"]) for r in rows)
            out["sec"] = round(sum(int(r["frames_video"]) / float(r["fps"]) for r in rows), 0)
            p = [r for r in rows if r["is_pos"] == "1"]
            out["ev_ratio"] = round(sum(int(r["event_frames"]) for r in p)
                                    / max(sum(int(r["frames_video"]) for r in p), 1), 3)
            out["res"] = sorted({r["width"] + "x" + r["height"] for r in rows})
    elif fmt == "json":                        # TTA_인증용 은 json 라벨·MANIFEST 없음
        npos = 0
        for j in lab:
            ev = json.load(open(j, encoding="utf-8")).get("events", [])
            npos += any(e["category"] == item for e in ev)
        out["pos"], out["neg"] = npos, len(mp4) - npos
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--check", action="store_true", help="영상·라벨 프레임수 전수 대조")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    print(f"{'ID':>4s} {'시험항목':22s} {'데이터셋':26s} {'폴더':14s} {'라벨':5s} "
          f"{'건수':>5s} {'양성':>5s} {'음성':>5s} {'총초':>7s} {'MB':>7s}")
    print("-" * 124)
    rows, miss = [], []
    for tid, name, ds, item, fmt in TTA_ITEMS:
        s = scan(ds, item, fmt, a.root)
        if not s["exists"]:
            print(f"{tid:>4s} {name:22s} {ds:26s} {item:14s} {'—':5s} {'없음':>5s}")
            miss.append(tid)
            continue
        print(f"{tid:>4s} {name:22s} {ds:26s} {item:14s} {fmt:5s} "
              f"{s['n']:5d} {s.get('pos', 0):5d} {s.get('neg', 0):5d} "
              f"{s.get('sec', 0):7.0f} {s['mb']:7.1f}")
        rows.append({"tid": tid, "name": name, "dataset": ds, "item": item,
                     "label_format": fmt, **s})
    print("-" * 124)
    tot = sum(r["n"] for r in rows)
    print(f"{'합계':>4s} {len(rows)}/12 항목   클립 {tot}건   "
          f"{sum(r['mb'] for r in rows) / 1024:.2f} GB"
          + (f"   미확보: {', '.join(miss)}" if miss else "   ★ 12종 전부 확보"))

    if a.check:
        import cv2
        print("\n[전수 검증]")
        for r in rows:
            if r["label_format"] != "csv":
                continue
            d = os.path.join(a.root, r["dataset"], r["item"])
            bad = 0
            for p in sorted(glob.glob(f"{d}/*.mp4")):
                c = cv2.VideoCapture(p); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.release()
                v = list(csv.reader(open(p[:-4] + ".csv")))[1:]
                if len(v) != n:
                    bad += 1
            print(f"  {r['tid']:>4s} {r['item']:14s} 프레임수≠라벨행수 {bad}건")

    if a.json:
        json.dump(rows, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"\n[저장] {a.json}")


if __name__ == "__main__":
    main()
