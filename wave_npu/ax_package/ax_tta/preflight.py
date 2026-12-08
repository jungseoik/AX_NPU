#!/usr/bin/env python3
"""시험 전 사전점검 (TTA-26-03036 TC8·TC9·TC10).

각 TC 시험절차 ① "시험환경, 모델/소프트웨어 버전, 시험 데이터셋 및 Ground Truth 의
식별정보를 기록한다" 에 대응하며, 출력 전체가 `env_info.log` 로도 저장된다.
3개 시험항목 공통 정보이므로 시험 시작 전 1회만 기록한다.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STORAGE_CMD = "lsblk -dn -o NAME,SIZE,MODEL | grep -v '^loop' | head -1 | xargs"
CPU_CMD = "lscpu | grep -m1 'Model name' | cut -d: -f2 | xargs"
MEM_CMD = "free -h | grep -m1 Mem | awk '{print $2}'"
DEB_VER_CMD = "dpkg-query -W %s 2>/dev/null | cut -f2"
CATS = ["falldown", "fire", "smoke", "intrusion"]
OUT: list = []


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


def md5(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ver(mod):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "(버전 미상)")
    except Exception:
        return "★미설치"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--out", default=os.path.join(HERE, "env_info.log"))
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    sys.path.insert(0, os.path.join(root, "lib"))
    spec = json.load(open(os.path.join(root, "tta_ax_3.json"), encoding="utf-8"))

    say("=" * 78)
    say("  TTA-26-03036  재난대응 이상상황 탐지 — TC8·TC9·TC10 시험 전 사전점검")
    say(f"  수집 시각: {sh('date -Is')}")
    say("=" * 78)

    head(1, "시험 코드 위치")
    say(f"  루트        : {root}")
    for f in ("run_all.sh", "infer_step1.py", "calc_f1score.py", "calc_recall.py",
              "e2e_latency.py", "preflight.py", "summarize.py"):
        p = os.path.join(root, f)
        say(f"  {f:18s}: {'있음' if os.path.exists(p) else '★없음'}  {p}")
    say(f"  vendor 코드 : {os.path.join(root, 'lib')} (wave_npu / pe_npu / yolo_npu / vlm_npu)")

    head(2, "실행 명령어")
    say(f"  전체 3종    : cd {root} && ./run_all.sh")
    say(f"  개별 항목   : cd {root}/<항목폴더> && ./run_<항목폴더>.sh")
    say(f"  사전점검만  : python3 {root}/preflight.py")
    say(f"  NPU 카드 지정: TTA_DEVICE_IDS=0 ./run_all.sh   (기본 0 = 1장)")

    head(3, "모델 및 파이프라인 설정")
    say("  " + "파일".ljust(42) + "md5".ljust(36) + "크기".rjust(10))
    mdir = os.path.join(root, "MODELS")
    for p in sorted(glob.glob(os.path.join(mdir, "**", "*"), recursive=True)):
        if os.path.isfile(p) and os.path.getsize(p) > 1_000_000:
            rel = os.path.relpath(p, mdir)
            say(f"  {rel:44s}{md5(p):36s}{os.path.getsize(p) / 1e6:>9.1f}MB")
    pl = spec["파이프라인"]
    say("")
    say(f"  Step1 (Retrieval) : {pl['step1']['모델']}  [{pl['step1']['장치']}]")
    say(f"  Step2 (2차 판정)  : {pl['step2']['모델']}  [{pl['step2']['장치']}]")
    say(f"     적용 범위      : {pl['step2']['적용범위']}")
    say(f"     판정 기준      : {pl['step2']['판정']}")
    vp = os.path.join(root, "config", "vqa_prompts.yaml")
    say(f"     프롬프트       : config/vqa_prompts.yaml  md5 {md5(vp) if os.path.exists(vp) else '★없음'}")
    wsz = pl["윈도우"]["크기_프레임"]
    afps = pl["윈도우"]["분석_fps"]
    say(f"  분석 간격         : TC8·TC9 = 전 프레임(간격 1)  /  TC10 = "
        f"{pl['윈도우']['이동간격_프레임']}프레임마다")
    say(f"    TC8·TC9        : {afps['TC8_TC9']}")
    say(f"    TC10           : {afps['TC10']}")
    say("    크기(평활창)    : " + " / ".join(f"{k} {v}프레임" for k, v in wsz.items()))
    say("    ※ 임계값은 이 이동평균을 거친 신호 기준으로 동결됐다 — 평활과 임계값은 한 쌍이다.")
    say(f"  재생 조건         : 원본 프레임레이트 (합의서 TC10 사전조건)")
    say("")
    say(f"  {'카테고리':12s}{'1차 모델':16s}{'규칙':16s}{'임계값':>14s}")
    for c in CATS:
        n = {"falldown": "fall"}.get(c, c)
        cf = json.load(open(os.path.join(root, "config", f"{n}.json"), encoding="utf-8"))
        say(f"  {c:12s}{cf['model']:16s}{cf['rule']:16s}{cf['thr']:>14.6f}")
    say("  ※ 합의서 TC8 사전조건: 시험 중 임계값·프롬프트·모델·후처리 조건을 변경하지 않는다.")

    head(4, "데이터셋 및 정답 식별정보")
    gtp = os.path.join(root, "TC08_detection_f1", "TC08_detection_f1_Ground_Truth.csv")
    ok = True
    if not os.path.exists(gtp):
        say("  ★정답 시트 없음: " + gtp)
        ok = False
    else:
        with open(gtp, encoding="utf-8-sig", newline="") as f:
            gt = list(csv.DictReader(f))
        say(f"  정답 시트   : {os.path.relpath(gtp, root)}  md5 {md5(gtp)}  {len(gt)}행")
        say("  " + "폴더".ljust(12) + "영상".rjust(6) + "이벤트".rjust(10)
            + "정상".rjust(8) + "손상".rjust(6))
        tot = bad = ev = 0
        for c in CATS:
            d = os.path.join(root, "dataset", c)
            mp4 = sorted(glob.glob(os.path.join(d, "*.mp4")))
            n_bad = sum(1 for p in mp4 if os.path.getsize(p) < 10_000)
            rows = [r for r in gt if r["category"].strip() == c]
            pos = sum(1 for r in rows if r["label"].strip() == "1")
            neg = sum(1 for r in rows if r["label"].strip() == "0")
            say(f"  {c:12s}{len(mp4):>6d}{pos:>10d}{neg:>8d}{n_bad:>6d}")
            tot += len(mp4)
            bad += n_bad
            ev += pos
            if len(mp4) != 100 or pos != 50 or neg != 50:
                ok = False
        say(f"  {'합계':12s}{tot:>6d}{ev:>10d}{tot - ev:>8d}{bad:>6d}")
        say(f"  ※ 합의서 TC8 시료: 화재·연기·쓰러짐·침입 각 100건(이벤트 50 + 정상 50), 총 400건")
        say(f"  ※ 카테고리마다 자기 100건 안에서 TP/FP/FN 을 낸다 — 교차 평가 없음")
        if tot != 400 or bad:
            ok = False

        # 프레임 단위 집계의 정답 = 이벤트 구간. 양성 전건에 구간이 있어야 한다.
        if "이벤트구간_sec" not in (gt[0] if gt else {}):
            say("  ★정답 시트에 '이벤트구간_sec' 열이 없다 — 프레임 단위 집계 불가")
            ok = False
        else:
            noev = [r["clip"] for r in gt
                    if r["label"].strip() == "1" and not r["이벤트구간_sec"].strip()]
            nspan = sum(len([x for x in r["이벤트구간_sec"].split(";") if x])
                        for r in gt if r["label"].strip() == "1")
            dur = 0.0
            for r in gt:
                for seg in r["이벤트구간_sec"].split(";"):
                    if seg:
                        a, _, b = seg.partition("-")
                        dur += float(b) - float(a)
            say(f"  이벤트 구간 : 양성 {ev}건에 구간 {nspan}개, 합계 {dur:,.1f}초"
                f"  (구간 없는 양성 {len(noev)}건)")
            say(f"  ※ 판정 단위는 프레임이다 — 정답은 이 구간 안의 프레임, 예측은 임계값을")
            say(f"    넘은 프레임. TC9 Recall 의 분모는 이 구간들의 프레임 총합이다.")
            if noev:
                say(f"    ★구간 없는 양성: {', '.join(noev[:5])}")
                ok = False
    # 합의서 사전조건 — 파일명·해시값을 시험 전 확정하여 기록한다(해시는 SHA-256)
    hs = os.path.join(root, "DATASET_SHA256.txt")
    if os.path.exists(hs):
        import subprocess as _sp
        r = _sp.run([sys.executable, os.path.join(root, "make_hashes.py"),
                     "--root", root, "--check"], capture_output=True, text=True, timeout=600)
        last = [l for l in r.stdout.strip().splitlines() if l.strip()]
        say(f"  SHA-256     : {last[-1].strip() if last else '(확인 실패)'}")
        if r.returncode != 0:
            ok = False
            for l in last[:-1]:
                say(f"    {l.strip()}")
    else:
        say("  ★SHA-256 목록 없음 — `python3 make_hashes.py` 로 먼저 생성할 것")
        ok = False

    tgt = os.path.join(root, "TC10_e2e_latency", "TC10_e2e_latency_targets.csv")
    if os.path.exists(tgt):
        with open(tgt, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        say(f"  TC10 회차   : {len(rows)}회 (합의서 10회)  md5 {md5(tgt)}")
    else:
        say("  ★TC10 회차 목록 없음")
        ok = False

    # ── 합의서가 "시험 전 확정·기록" 을 요구하는 항목들. 수치가 아니라 선언이라
    #    코드가 자동으로 못 낸다 — 성적서에 그대로 옮겨 적을 수 있게 여기서 문장으로 남긴다.
    head(5, "시험 전 확정·선언 사항 (합의서 사전조건·예외사항)")
    K = spec["판정"]["연속프레임_K"]
    say("  [TC8 사전조건] 검증용 데이터셋과 학습 데이터셋의 분리")
    say("    모델 가중치 학습에는 쓰이지 않았다 — Step1 PE-Core 와 YOLO11m, Step2 Qwen3-VL 은")
    say("    모두 사전학습 가중치를 그대로 쓰고 이 데이터로 추가 학습한 적이 없다.")
    say("    ★ 다만 Step1 의 임계값(config/*.json)과 프롬프트 선정은 이 영상들에서 F1 을")
    say("      최대화해 뽑은 값이다(출처 artifacts/pipeline_4cat.json, 기준 데이터셋 TTA_인증용).")
    say("      양성 200건은 그 데이터셋의 영상과 동일하고, 정상 200건도 같은 영상에서 잘라냈다.")
    say("      즉 임계값 산정과 평가가 같은 영상 위에서 이뤄진 in-sample 조건이다 —")
    say("      성적서에 이 사실을 명시하고, 판정의 해석 범위를 TTA 와 합의할 것.")
    say("    동결 시점의 해시는 CHECKSUMS.md5 에 남아 있고 시험 중에는 바꾸지 않는다.")
    say("")
    say(f"  [TC8·TC9 사전조건] 판정 단위와 탐지 인정 기준 (시험 전 고정)")
    say(f"    판정 단위는 **프레임** 이다. 정답 시트가 이벤트를 클립 안의 구간")
    say(f"    (`이벤트구간_sec` 의 시작~끝)으로 정의하므로, 집계도 같은 해상도에서 한다.")
    say(f"      정답 양성 = 이벤트 구간 안의 프레임 (정상 영상은 전 프레임 음성)")
    say(f"      예측 양성 = 평활 점수가 임계값 이상인 프레임")
    say(f"      구간→프레임 : a = round(시작×fps), b = round(끝×fps), 양끝 포함.")
    say(f"                    범위를 벗어나면 [0, 프레임수-1] 로 절단한다 — 정답의 종료시각이")
    say(f"                    영상 길이와 소수점 단위로 어긋나 b 가 마지막 프레임을 1 넘는 경우가 있다.")
    say(f"    영상 1건을 '이벤트 있음/없음' 한 비트로 뭉개면 15초 중 한 프레임만 맞혀도")
    say(f"    정답 처리가 되어 재현율이 포화된다 — 그래서 원래 라벨 해상도를 쓴다.")
    say(f"    ★ 모델·임계값·평활·프롬프트는 바꾸지 않는다. 집계 눈금만 정한 것이다.")
    say(f"    [참고 병기] 클립 단위(영상 1건 = 판정 1건, 임계값 초과 {K}프레임 연속 시 이벤트")
    say(f"    있음) 값도 `참고_클립F1` 열에 함께 남긴다. 판정은 프레임 값으로 한다.")
    say("")
    say("  [TC10 사전조건] 시각 동기화")
    say("    영상 재생과 경보 기록이 같은 프로세스의 단일 단조시계(time.monotonic)를 쓴다.")
    say("    재생 시작을 원점 T0 으로 잡고 원본 프레임레이트로 재생하므로 영상 시각과")
    say("    로그 시각이 1:1 로 대응한다 — 기계 간 시계 동기화가 개입할 여지가 없다.")
    say(f"    단조시계 분해능 : {time.get_clock_info('monotonic').resolution * 1e9:.0f} ns")
    say(f"    현재 시각(TZ)   : {sh('date -Is')}")
    say("")
    say("  [TC10 예외사항] 네트워크 전송 지연의 시험 범위 포함 여부")
    say("    포함하지 않는다. 영상 입력·1차 판정·2차 판정·경보 생성이 모두 이 서버 안에서")
    say("    끝나는 단일 호스트 구성이라 네트워크 구간 자체가 없다.")
    say("    측정 구간은 GT 이벤트 시작 시각 ~ 경보 생성 시각이고, 모델 적재는 재생 시작")
    say("    전에 끝내므로 측정 구간 밖이다(운영에서 모델은 상주한다).")

    head(6, "결과 저장 경로")
    for it in spec["items"]:
        say(f"  {it['tc']:5s} {os.path.join(root, it['folder'])}/{it['prefix']}_*.csv")
    say(f"  전체 집계   : {root}/SUMMARY.csv")
    say(f"  환경 정보   : {a.out}")

    head(7, "서버 접속 가능 여부")
    say(f"  호스트명    : {sh('hostname')}")
    say(f"  사용자      : {sh('whoami')}")
    say(f"  SSH 데몬    : {sh('systemctl is-active ssh 2>/dev/null || systemctl is-active sshd 2>/dev/null')}")
    say(f"  현장시험    : 신청기업 서버에서 직접 수행 — 원격 접속 불필요")

    head(8, "NPU / GPU 사용 가능 여부")
    dev = sorted(glob.glob("/dev/aries*"))
    say(f"  NPU 장치    : {len(dev)}개  {' '.join(dev) if dev else '★없음'}")
    say(f"  사용 카드   : TTA_DEVICE_IDS={os.environ.get('TTA_DEVICE_IDS', '0')} (합의서 기준 ARIES 1기)")
    for ln in sh("mobilint-cli status 2>&1 | head -12", "(mobilint-cli 없음)").splitlines():
        say(f"    {ln}")
    say("  NPU SW 버전 : (합의서 2.2 대조용)")
    for pkg in ("mobilint-aries-driver", "mobilint-npu-runtime",
                "mobilint-qb-runtime", "mobilint-cli"):
        say(f"    {pkg:24s} {sh(DEB_VER_CMD % pkg, '(미설치)')}")
    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null", "")
    say(f"  GPU         : {gpu if gpu else '없음 — 추론은 전량 NPU, GPU 미사용'}")

    head(9, "시험 장비 모델 및 주요 라이브러리 버전")

    def dmi(f):
        try:
            with open(f"/sys/class/dmi/id/{f}", encoding="utf-8") as fh:
                return fh.read().strip()
        except Exception:
            return "(확인 실패)"

    say(f"  장비 제조사 : {dmi('sys_vendor')}")
    say(f"  장비 모델   : {dmi('product_name')} (Ver. {dmi('product_version')})   ← DMI System Product Name")
    say(f"  메인보드    : {dmi('board_vendor')} {dmi('board_name')} (Ver. {dmi('board_version')})   ← DMI Baseboard Product Name")
    say(f"  BIOS        : {dmi('bios_vendor')} {dmi('bios_version')}")
    say(f"  OS          : {sh('. /etc/os-release && echo $PRETTY_NAME')}")
    say(f"  커널        : {platform.release()} ({platform.machine()})")
    core = sh("lscpu | grep -m1 '^Core(s) per socket' | cut -d: -f2 | xargs")
    thr = sh("lscpu | grep -m1 '^CPU(s):' | cut -d: -f2 | xargs")
    say(f"  CPU         : {sh(CPU_CMD)} ({core}코어 / {thr}스레드)")
    say(f"  MEM         : {sh(MEM_CMD)}")
    say(f"  Storage     : {sh(STORAGE_CMD)}")
    say(f"  python      : {platform.python_version()}")
    for m in ("qbruntime", "numpy", "torch", "torchvision", "cv2", "transformers",
              "mblt_model_zoo", "yaml", "PIL", "tqdm"):
        say(f"  {m:16s}: {ver(m)}")
    say(f"  ffmpeg      : {sh('ffmpeg -version 2>/dev/null | head -1')}")

    head(10, "결과 CSV / 로그 생성 여부")
    made = 0
    for it in spec["items"]:
        d = os.path.join(root, it["folder"])
        have = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, f"{it['prefix']}_*.csv"))
                      if not p.endswith("_Ground_Truth.csv") and not p.endswith("_targets.csv"))
        made += bool(have)
        say(f"  {it['tc']:5s} {', '.join(have) if have else '(미생성 — 시험 시 생성)'}")
    say(f"  생성 완료   : {made}/{len(spec['items'])} 항목")

    say("")
    say("=" * 78)
    say(f"  사전점검 요약: NPU {len(dev)}개 / 데이터 {'배치 완료' if ok else '★확인 필요'}"
        f" / 결과 {made}/{len(spec['items'])} 항목")
    say("=" * 78)

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
    print(f"\n  [저장] {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
