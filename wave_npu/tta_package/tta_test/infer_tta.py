#!/usr/bin/env python3
"""TTA-26-03361 — 항목별 일괄 추론 (시험절차 2·3번).

`dataset/` 의 평가용 영상을 시험대상 모델(전부 MXQ, ARIES NPU)에 일괄 입력하고
판정 결과를 `infer.csv`(`id,label`)로 저장한다. 집계는 `calc_f1score.py` 가 맡는다.

판정 단위는 항목마다 다르고 `tta_cert_12.json` 에 고정돼 있다.
  · frame : id = "<영상파일명>#<프레임번호>"   (TC1~TC5, TC8, TC9)
  · clip  : id = "<영상파일명>"                (TC6, TC7, TC10~TC12)

★ 임계값·규칙·프롬프트는 전부 `config/<항목>.json` 에 **고정**돼 있고 실행 중 바뀌지 않는다
  (합의서 2.2: 시험 중 모델·임계값·후처리 조건 변경 금지).

진행률은 tqdm 으로 표시한다 — 시험 입회자가 모니터로 같이 볼 수 있어야 한다.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import platform
import socket
import subprocess
import sys
import time

import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(root, item):
    spec = json.load(open(os.path.join(root, "tta_cert_12.json"), encoding="utf-8"))
    it = next((x for x in spec["items"] if x["folder"] == item), None)
    if it is None:
        raise SystemExit(f"[오류] tta_cert_12.json 에 항목 '{item}' 이 없다")
    cfg_path = os.path.join(root, "config", item + ".json")
    if not os.path.exists(cfg_path):
        raise SystemExit(f"[오류] 고정 설정이 없다: {cfg_path}")
    return it, json.load(open(cfg_path, encoding="utf-8"))


def videos(d):
    return sorted(glob.glob(os.path.join(d, "*.mp4")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True)
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--out", default="infer.csv")
    ap.add_argument("--device-ids", default=os.environ.get("TTA_DEVICE_IDS", "0"))
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    it, cfg = load_cfg(root, a.item)
    ds = os.path.join(root, a.item, "dataset")
    vids = videos(ds)
    if not vids:
        raise SystemExit(f"[오류] 평가용 영상이 없다: {ds}")

    dev = [int(x) for x in a.device_ids.split(",")]
    print(f"[{it['tc']}] {it['name']}  |  영상 {len(vids)}건  |  NPU 카드 {dev}")
    print(f"  모델: {cfg['model']}   규칙: {cfg.get('rule', '-')}   "
          f"임계값: {cfg['thr']}" + (f"  K={cfg['k']}" if "k" in cfg else ""))

    sys.path.insert(0, root)
    from backend import run_item, SCORES   # 항목별 추론 구현 (패키지 동봉)

    t0 = time.time()
    start = datetime.datetime.now().isoformat(timespec="seconds")
    rows = run_item(it, cfg, vids, dev, root)
    el = time.time() - t0
    end = datetime.datetime.now().isoformat(timespec="seconds")

    # 결과 로그가 쓸 추론 정보를 남긴다(합의서 협의 항목: 시작·종료·소요·NPU·호스트·속도)
    import cv2
    res = sorted({f"{int(c.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
                  for c in [cv2.VideoCapture(v) for v in vids[:20]]})
    json.dump({
        "name": it["name"], "n_videos": len(vids), "n_targets": len(rows),
        "start": start, "end": end, "elapsed_s": round(el, 1),
        "npu": f"ARIES x{len(dev)} (device_ids={dev})",
        "host": socket.gethostname(),
        "speed": f"{len(vids)/max(el,1e-9):.2f} 영상/s  ({el/max(len(vids),1):.2f} s/영상)",
        "os": subprocess.run(". /etc/os-release && echo $PRETTY_NAME", shell=True,
                             capture_output=True, text=True).stdout.strip(),
        "resolutions": ",".join(res),
        "model_input": "336x336 (PE-Core)" if cfg["signal"] == "pe" else
                       ("640x640 (YOLO11)" if cfg["signal"] in ("yolo", "det", "detcls")
                        else "224x224 슬라이딩 윈도우 (CLIP-EBC)"),
        "sampling": cfg.get("sampling", "전 프레임"),
    }, open(f"{os.path.basename(a.out)[:-len('infer.csv')]}run_info.json"
            if os.path.basename(a.out).endswith("infer.csv") else "run_info.json",
            "w"), ensure_ascii=False, indent=1)
    print(f"  소요 {el:.1f}s  ({len(vids)/max(el,1e-9):.2f} 영상/s)")

    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        w.writerows(rows)
    # 프레임 점수를 따로 남긴다 — 클립 재판정(run_clip_all.sh)이 이 파일만 읽는다.
    # 메인 산출물(infer.csv)과 판정은 전혀 바뀌지 않는다.
    if SCORES:
        base = os.path.basename(a.out)
        pre = base[:-len("infer.csv")] if base.endswith("infer.csv") else ""
        sp = os.path.join(os.path.dirname(os.path.abspath(a.out)) or ".", f"{pre}scores.csv")
        with open(sp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "score"]); w.writerows(SCORES)
        print(f"  프레임 점수 {len(SCORES)}건  [저장] {os.path.basename(sp)}")

    n1 = sum(1 for _, v in rows if v == 1)
    print(f"  판정 {len(rows)}건 (이벤트 {n1} / 정상 {len(rows)-n1})")
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
