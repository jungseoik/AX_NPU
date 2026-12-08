"""TTA 인증 시험 패키지 생성 — 다른 Mobilint NPU 서버에서 동일 재현.

합의서(TTA-26-03361, 시험절차서 붙임)가 요구하는 구조를 그대로 만든다.

    /home/pia/tta_test/
    ├── env_info.log            ← 절차 1번: HW·OS·NPU SW 버전, 모델 체크섬, 데이터 식별정보
    ├── MODELS/                 ← MXQ 일체 + md5 (합의서 "컴파일 로그와 md5 체크섬 제출")
    ├── CHECKSUMS.md5
    ├── README.md
    └── <항목폴더>/             ← fall, fire, smoke, intrusion, loitering, violence,
        ├── dataset/            smoking, crowding, elevator_fall, escalator_fall,
        ├── Ground_Truth.csv    climbing, tailgating
        ├── run.sh              ← 절차 2번: 일괄 추론 → infer.csv → calc_f1score.py
        ├── calc_f1score.py     ← 절차 4·5번: TP/FP/FN 집계 → f1score.csv
        ├── infer.csv           (실행 산출)
        └── f1score.csv         (실행 산출)

`--no-dataset` 이면 영상은 넣지 않고 뼈대만 만든다(영상은 시험 장비 내장 스토리지에 사전 배치).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess

SPEC = "wave_npu/specs/tta_cert_12.json"


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def hf_mxq(rel):
    """HF 캐시에서 미리 받아둔 mxq 를 찾는다."""
    base = os.path.expanduser("~/.cache/huggingface/hub/models--PIA-SPACE-LAB--MXQ_NPU/snapshots")
    hits = sorted(glob.glob(os.path.join(base, "*", rel)), key=os.path.getmtime)
    return hits[-1] if hits else None


def collect_models(dst):
    """MXQ 를 한곳에 모으고 md5 를 남긴다."""
    os.makedirs(dst, exist_ok=True)
    src = {
        "pe_full.mxq": hf_mxq("single/pe_full.mxq"),
        "yolo11m.mxq": hf_mxq("yolo/yolo11m/single/yolo11m.mxq"),
        "yolo11l.mxq": hf_mxq("yolo/yolo11l/single/yolo11l.mxq"),
        "PersonDet_v3.7.0_single.mxq": "wave_npu/cache/models/PersonDet_v3.7.0_single.mxq",
        "PersonWalljumpCls_v2.7.0_single.mxq":
            "wave_npu/cache/models/PersonWalljumpCls_v2.7.0_single.mxq",
        "CLIP_EBC_trunk_b1_single.mxq": "wave_npu/cache/models/CLIP_EBC_trunk_b1_single.mxq",
        "CLIP_EBC_tail.onnx": "wave_npu/cache/models/CLIP_EBC_tail.onnx",
    }
    rows = []
    for name, p in src.items():
        if not p or not os.path.exists(p):
            print(f"  [!] 없음: {name}  ({p})")
            continue
        shutil.copy2(p, os.path.join(dst, name))
        rows.append((name, md5(p), os.path.getsize(p)))
        print(f"  {name:38s} {rows[-1][1]}  {rows[-1][2]/1e6:7.1f} MB")
    return rows


def env_info(path, model_rows):
    """절차 1번이 요구하는 환경 정보. 값은 **이 서버에서 실제로 읽은 것**만 적는다."""
    def run(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                  timeout=20).stdout.strip() or "(확인 실패)"
        except Exception:
            return "(확인 실패)"

    cpu = run("lscpu | sed -n 's/^Model name: *//p' | head -1")
    mem = run("free -h | sed -n 's/^Mem: *\\([^ ]*\\).*/\\1/p'")
    dev = run("ls /dev/aries* 2>/dev/null | tr '\\n' ' '")
    cli = run("mobilint-cli status 2>&1 | head -30")
    ver = lambda m: run("python -c 'import %s;print(%s.__version__)' 2>&1 | tail -1" % (m, m))

    L = ["# TTA-26-03361 시험 환경 정보", "",
         f"수집 시각: {run('date -Is')}", "",
         "## 하드웨어 / OS",
         f"- 호스트: {platform.node()}",
         f"- OS: {run('. /etc/os-release && echo $PRETTY_NAME')}",
         f"- 커널: {platform.release()} ({platform.machine()})",
         f"- CPU: {cpu}",
         f"- MEM: {mem}",
         "", "## NPU",
         f"- 장치: {dev}",
         "- mobilint-cli status:", "```", cli, "```",
         "", "## 소프트웨어",
         f"- python: {platform.python_version()}",
         f"- qbruntime: {ver('qbruntime')}",
         f"- torch: {ver('torch')}",
         f"- torchvision: {ver('torchvision')}",
         f"- onnxruntime: {ver('onnxruntime')}",
         "", "## 모델 체크섬 (md5)", "",
         "| 파일 | md5 | 크기 |", "|---|---|---|"]
    for n, h, sz in model_rows:
        L.append(f"| {n} | `{h}` | {sz/1e6:.1f} MB |")
    L += ["", "> 합의서 2.2 특이사항: NPU 드라이버·런타임·펌웨어 버전은 시험 시작 시점 상태로 고정하며",
          "> 시험 중 변경하지 않는다. 모델 재학습·교체·임계값 변경도 수행하지 않는다."]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"  [저장] {path}")


RUN_SH = """#!/usr/bin/env bash
# TTA-26-03361 {tc} {name} — 시험절차 2~5번
#   2. dataset/ 의 평가용 영상 100건을 시험대상 모델에 일괄 입력
#   3. 추론 결과를 infer.csv 로 저장
#   4. calc_f1score.py 가 Ground_Truth.csv 와 대조해 TP/FP/FN 집계
#   5. F1-score 를 f1score.csv 로 저장
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"

echo "[{tc}] {name} — 판정 단위: {level}"
python3 "$ROOT/infer_tta.py" --item {folder} --root "$ROOT" --out infer.csv
python3 calc_f1score.py --infer infer.csv --gt Ground_Truth.csv --out f1score.csv \
        --item {folder} --config "$ROOT/config/{folder}.json" --runinfo run_info.json
"""

CALC = r'''#!/usr/bin/env python3
"""infer.csv 와 Ground_Truth.csv 를 대조해 TP/FP/FN 집계 → F1-score (시험절차 4·5번).

두 파일 모두 `id,label` 형식이다(label 은 0/1). id 는 판정 단위 식별자로,
클립 판정 항목이면 영상 파일명, 프레임 판정 항목이면 `<영상>#<프레임>` 이다.

F1 = 2PR/(P+R),  P = TP/(TP+FP),  R = TP/(TP+FN)   — 합의서 산정식 그대로.
"""
import argparse
import csv


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: int(r["label"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--item", default="")
    a = ap.parse_args()

    pred, gt = load(a.infer), load(a.gt)
    miss = set(gt) - set(pred)
    extra = set(pred) - set(gt)
    if miss or extra:
        raise SystemExit(f"[오류] 정답과 추론의 판정 대상이 다르다 "
                         f"(정답에만 {len(miss)}건, 추론에만 {len(extra)}건)")

    tp = sum(1 for k in gt if gt[k] == 1 and pred[k] == 1)
    fp = sum(1 for k in gt if gt[k] == 0 and pred[k] == 1)
    fn = sum(1 for k in gt if gt[k] == 1 and pred[k] == 0)
    tn = sum(1 for k in gt if gt[k] == 0 and pred[k] == 0)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    score = round(100 * f1, 2)

    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1(점)", "기준", "판정"])
        w.writerow([a.item, tp, fp, fn, tn, round(p, 4), round(r, 4), score, "≥90",
                    "PASS" if score >= 90 else "FAIL"])
    print(f"  판정대상 {len(gt)}건  TP{tp} FP{fp} FN{fn} TN{tn}")
    print(f"  P {p:.4f}  R {r:.4f}  **F1 {score:.2f}점**  → "
          f"{'PASS' if score >= 90 else 'FAIL'} (기준 90)")
    print(f"  [저장] {a.out}")


if __name__ == "__main__":
    main()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=SPEC)
    ap.add_argument("--out", default="wave_npu/tta_package/tta_test")
    ap.add_argument("--no-dataset", action="store_true", help="영상은 복사하지 않고 뼈대만")
    a = ap.parse_args()

    spec = json.load(open(a.spec, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)

    print("[1/3] MXQ 수집")
    rows = collect_models(os.path.join(a.out, "MODELS"))
    with open(os.path.join(a.out, "CHECKSUMS.md5"), "w") as f:
        f.writelines(f"{h}  MODELS/{n}\n" for n, h, _ in rows)

    print("\n[2/3] 항목 폴더 생성")
    for it in spec["items"]:
        d = os.path.join(a.out, it["folder"])
        os.makedirs(os.path.join(d, "dataset"), exist_ok=True)
        open(os.path.join(d, "run.sh"), "w").write(RUN_SH.format(**it))
        os.chmod(os.path.join(d, "run.sh"), 0o755)
        open(os.path.join(d, "calc_f1score.py"), "w").write(CALC)
        print(f"  {it['tc']:5s} {it['folder']:16s} 판정={it['level']:5s} 기대 F1 {it['f1']:.2f}")

    print("\n[3/3] 환경 정보")
    env_info(os.path.join(a.out, "env_info.log"), rows)
    shutil.copy2(a.spec, os.path.join(a.out, "tta_cert_12.json"))
    print(f"\n[완료] {a.out}")


if __name__ == "__main__":
    main()
