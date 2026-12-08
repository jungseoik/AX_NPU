#!/usr/bin/env python3
"""시험 전 사전점검 — TTA 담당자와 합의한 확인 항목을 **순서대로** 출력한다.

합의서 절차 1번(시험 장비 구성 정보·모델 체크섬·데이터 식별정보 수집)에 대응하며,
출력 전체가 `env_info.log` 로도 저장된다.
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
import socket
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STORAGE_CMD = "lsblk -dn -o NAME,SIZE,MODEL | grep -v '^loop' | head -1 | xargs"
DEB_VER_CMD = "dpkg-query -W %s 2>/dev/null | cut -f2"
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def head(n, t):
    say("")
    say(f"─── {n}. {t} " + "─" * max(0, 62 - len(t)))


def sh(cmd, default="(확인 실패)"):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=25)
        return r.stdout.strip() or default
    except Exception:
        return default


def ver(mod):
    return sh(f'python3 -c "import {mod}; print({mod}.__version__)" 2>/dev/null', "(미설치)")


def md5(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default=os.path.join(HERE, "env_info.log"))
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    spec = json.load(open(os.path.join(root, "tta_cert_12.json"), encoding="utf-8"))

    say("=" * 78)
    say("  TTA-26-03361  NPU 기반 이상상황 12종 탐지 — 시험 전 사전점검")
    say(f"  수집 시각: {sh('date -Is')}")
    say("=" * 78)

    head(1, "시험 코드 위치")
    say(f"  루트        : {root}")
    for f in ("run_all.sh", "run_clip_all.sh", "infer_tta.py", "backend.py",
              "calc_f1score.py", "preflight.py"):
        p = os.path.join(root, f)
        say(f"  {f:14s}: {'있음' if os.path.exists(p) else '★없음'}  {p}")
    say(f"  vendor 코드 : {os.path.join(root, 'lib')} "
        f"(wave_npu / pe_npu / yolo_npu — 지표를 산출한 코드 그대로)")

    head(2, "실행 명령어")
    say(f"  전체 12종   : cd {root} && ./run_all.sh")
    say(f"  개별 항목   : cd {root}/<항목> && ./run.sh")
    say(f"  사전점검만  : python3 {os.path.join(root, 'preflight.py')}")
    say(f"  NPU 카드 지정: TTA_DEVICE_IDS=0 ./run_all.sh   (기본 0 = 1장)")

    head(3, "모델 및 설정 파일")
    md = os.path.join(root, "MODELS")
    say(f"  {'파일':40s} {'md5':34s} {'크기':>9s}")
    for p in sorted(glob.glob(os.path.join(md, "*"))):
        say(f"  {os.path.basename(p):40s} {md5(p):34s} {os.path.getsize(p)/1e6:8.1f}MB")
    say("")
    say(f"  {'항목':16s} {'판정':5s} {'모델':30s} {'규칙':15s} {'임계값':>12s} {'K':>4s}")
    for it in spec["items"]:
        c = json.load(open(os.path.join(root, "config", it["folder"] + ".json"),
                           encoding="utf-8"))
        t = c.get("thr")
        say(f"  {it['folder']:16s} {it['level']:5s} {c['model']:30s} "
            f"{str(c.get('rule')):15s} "
            f"{(f'{t:.6f}' if isinstance(t, float) else str(t)):>12s} "
            f"{str(c.get('k', '-')):>4s}")
    say("  ※ 합의서 2.2: 시험 중 모델·임계값·후처리 설정을 변경하지 않는다.")

    head(4, "데이터셋 경로")
    # ★ 영상 무결성까지 본다 — 전개가 중간에 끊긴 mp4 는 열리기는 하나 프레임 수가 -1 이고
    #   (moov atom not found) 그 영상의 판정만 조용히 빠져 정답과 개수가 어긋난다.
    #   실제로 zip 전개가 끊겨 1개 파일이 깨져 있었고 이 검사로 잡았다.
    say(f"  {'항목':16s} {'dataset/':>9s} {'정답시트':>10s} {'정답 판정대상':>14s} {'손상':>6s}")
    ok_ds = True
    bad_all = []
    for it in spec["items"]:
        d = os.path.join(root, it["folder"])
        vids = sorted(glob.glob(os.path.join(d, "dataset", "*.mp4")))
        g = os.path.join(d, f"{it['prefix']}_Ground_Truth.csv")
        ng = (sum(1 for _ in open(g, encoding="utf-8-sig")) - 1) if os.path.exists(g) else 0
        bad = []
        try:
            import cv2
            for v in vids:
                c = cv2.VideoCapture(v)
                nf = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
                c.release()
                if nf <= 0:
                    bad.append(os.path.basename(v))
        except ImportError:
            pass
        bad_all += [f"{it['folder']}/{b}" for b in bad]
        flag = "" if (vids and ng and not bad) else "  ★확인필요"
        ok_ds &= bool(vids and ng and not bad)
        say(f"  {it['folder']:16s} {len(vids):8d}건 {('있음' if ng else '없음'):>10s} "
            f"{ng:13d}건 {len(bad):6d}{flag}")
    say(f"  기준 경로   : {root}/<항목>/dataset/")
    if bad_all:
        say(f"  ★ 열리지 않는 영상 {len(bad_all)}건 — 다시 전개할 것:")
        for b in bad_all[:10]:
            say(f"      {b}")

    head(5, "결과 저장 경로")
    say(f"  추론 결과   : {root}/<항목>/<TC>_<항목>_infer.csv")
    say(f"  집계 결과   : {root}/<항목>/f1score.csv      (TP·FP·FN·TN·P·R·F1·판정)")
    say(f"  상세 로그   : {root}/<항목>/result_log.md    (항목·추론·데이터·환경·오탐미탐)")
    say(f"  오탐/미탐   : {root}/<항목>/errors.csv")
    say(f"  전체 집계   : {root}/SUMMARY.csv")
    say(f"  환경 정보   : {a.out}")

    head(6, "서버 접속 가능 여부")
    say(f"  호스트명    : {socket.gethostname()}")
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        ip = "(확인 실패)"
    say(f"  IP          : {ip}")
    say(f"  사용자      : {sh('whoami')}")
    say(f"  SSH 데몬    : {sh('systemctl is-active ssh 2>/dev/null || systemctl is-active sshd 2>/dev/null')}")
    say(f"  현장시험    : 신청기업 서버에서 직접 수행(합의서 4항) — 원격 접속 불필요")

    head(7, "NPU / GPU 사용 가능 여부")
    dev = sorted(glob.glob("/dev/aries*"))
    say(f"  NPU 장치    : {len(dev)}개  {' '.join(dev) if dev else '★없음'}")
    say(f"  사용 카드   : TTA_DEVICE_IDS={os.environ.get('TTA_DEVICE_IDS', '0')} "
        f"(합의서 기준 ARIES 1기)")
    st = sh("mobilint-cli status 2>&1 | head -12", "(mobilint-cli 없음)")
    for ln in st.splitlines():
        say(f"    {ln}")
    # 합의서 2.2 가 드라이버/런타임/펌웨어 버전을 명시하므로 입회자가 로그만으로 대조할 수 있어야 한다.
    say("  NPU SW 버전 : (합의서 2.2 대조용)")
    for pkg in ("mobilint-aries-driver", "mobilint-npu-runtime",
                "mobilint-qb-runtime", "mobilint-cli"):
        say(f"    {pkg:24s} {sh(DEB_VER_CMD % pkg, '(미설치)')}")
    say("    펌웨어(firmware)         위 Mobilint-NPU-Monitor 표의 Firmware Version 열")
    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null", "")
    say(f"  GPU         : {gpu if gpu else '없음 — 추론은 전량 NPU, GPU 미사용'}")

    head(8, "시험 장비 모델 및 주요 라이브러리 버전")
    # 합의서 2.2 하드웨어 정보(장비 모델·메인보드·BIOS)를 SMBIOS/DMI 에서 그대로 읽어 적는다.
    def dmi(f):
        try:
            with open(f"/sys/class/dmi/id/{f}", encoding="utf-8") as fh:
                return fh.read().strip()
        except Exception:
            return "(확인 실패)"
    say(f"  장비 제조사 : {dmi('sys_vendor')}")
    say(f"  장비 모델   : {dmi('product_name')} (Ver. {dmi('product_version')})"
        f"   ← DMI System Product Name")
    say(f"  메인보드    : {dmi('board_vendor')} {dmi('board_name')} (Ver. {dmi('board_version')})"
        f"   ← DMI Baseboard Product Name")
    say(f"  BIOS        : {dmi('bios_vendor')} {dmi('bios_version')}")
    say(f"  OS          : {sh('. /etc/os-release && echo $PRETTY_NAME')}")
    say(f"  커널        : {platform.release()} ({platform.machine()})")
    cpu = sh("lscpu | grep -m1 'Model name' | cut -d: -f2 | xargs")
    core = sh("lscpu | grep -m1 '^Core(s) per socket' | cut -d: -f2 | xargs")
    thr = sh("lscpu | grep -m1 '^CPU(s):' | cut -d: -f2 | xargs")
    mem = sh("free -h | grep -m1 Mem | awk '{print $2}'")
    say(f"  CPU         : {cpu} ({core}코어 / {thr}스레드)")
    say(f"  MEM         : {mem}")
    say(f"  Storage     : {sh(STORAGE_CMD)}")
    say(f"  python      : {platform.python_version()}")
    for m in ("qbruntime", "numpy", "torch", "torchvision", "cv2", "onnxruntime", "tqdm"):
        say(f"  {m:12s}: {ver(m)}")
    say(f"  ffmpeg      : {sh('ffmpeg -version 2>/dev/null | head -1')}")

    head(9, "결과 CSV / 로그 생성 여부")
    made = 0
    for it in spec["items"]:
        d = os.path.join(root, it["folder"])
        P = it["prefix"]
        have = [f for f in (f"{P}_infer.csv", f"{P}_f1score.csv", f"{P}_result_log.md")
                if os.path.exists(os.path.join(d, f))]
        made += len(have) == 3
        say(f"  {it['folder']:16s} {', '.join(have) if have else '(미생성 — 시험 시 생성)'}")
    say(f"  생성 완료   : {made}/{len(spec['items'])} 항목")

    say("")
    say("=" * 78)
    say(f"  사전점검 요약: NPU {len(dev)}개 / 데이터 {'배치 완료' if ok_ds else '★미배치 항목 있음'}"
        f" / 결과 {made}/{len(spec['items'])} 항목")
    say("=" * 78)

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
    print(f"\n  [저장] {a.out}")
    return 0 if ok_ds else 1


if __name__ == "__main__":
    sys.exit(main())
