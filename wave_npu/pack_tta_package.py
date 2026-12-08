"""인증 패키지를 zip 으로 묶는다 — 다른 Mobilint NPU 서버에서 그대로 재현.

영상은 용량이 커서(약 8 GB) 두 가지로 나눈다.
  · 코드·모델·설정·정답 zip  : 항상 만든다 (약 0.6 GB)
  · 데이터셋 zip             : `--with-dataset` 일 때만 (약 8 GB)

`dataset/` 이 심볼릭 링크로 깔려 있어도 zip 에는 **실제 파일**을 담는다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile

SKIP_DIR = {"__pycache__", ".ipynb_checkpoints"}
GEN = {"infer.csv", "f1score.csv", "result_log.md", "errors.csv", "run_info.json"}


def md5(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def add(z, path, arc, seen):
    if arc in seen:
        return 0
    seen.add(arc)
    z.write(os.path.realpath(path), arc)
    return os.path.getsize(os.path.realpath(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="wave_npu/tta_package/tta_test")
    ap.add_argument("--out", default="wave_npu/tta_package")
    ap.add_argument("--with-dataset", action="store_true")
    ap.add_argument("--keep-results", action="store_true",
                    help="실행 산출물(infer.csv 등)도 포함 — 사전 테스트 증빙용")
    a = ap.parse_args()

    base = os.path.abspath(a.pkg)
    top = os.path.basename(base)
    # ★ --pkg 기본값이 상대경로라 다른 cwd 에서 돌리면 조용히 빈 zip 이 기존 zip 을 덮어쓴다 — 먼저 막는다.
    if not os.path.isdir(base):
        raise SystemExit(f"[!] 패키지 폴더가 없다: {base}\n    --pkg 로 절대경로를 주거나 레포 최상위에서 실행할 것")
    os.makedirs(a.out, exist_ok=True)

    code_zip = os.path.join(a.out, "tta_test_code.zip")
    data_zip = os.path.join(a.out, "tta_test_dataset.zip")

    ncode = nd = scode = sdata = 0
    seen_c, seen_d = set(), set()
    zc = zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6)
    zd = (zipfile.ZipFile(data_zip, "w", zipfile.ZIP_STORED)   # 영상은 이미 압축돼 있다
          if a.with_dataset else None)
    try:
        for r, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = [d for d in dirs if d not in SKIP_DIR]
            rel = os.path.relpath(r, base)
            is_ds = rel.endswith("dataset") or "/dataset" in rel
            for fn in sorted(files):
                p = os.path.join(r, fn)
                arc = os.path.join(top, "" if rel == "." else rel, fn)
                if is_ds:
                    if zd is not None:
                        sdata += add(zd, p, arc, seen_d); nd += 1
                    continue
                if fn in GEN and not a.keep_results:
                    continue
                scode += add(zc, p, arc, seen_c); ncode += 1
    finally:
        zc.close()
        if zd is not None:
            zd.close()

    if ncode == 0:
        raise SystemExit(f"[!] 담긴 파일이 0개다 — {base} 를 확인할 것")
    print(f"[코드·모델·설정·정답]  {ncode:5d} 파일  원본 {scode/1e9:5.2f} GB "
          f"→ {os.path.getsize(code_zip)/1e9:5.2f} GB")
    print(f"  {code_zip}")
    print(f"  md5 {md5(code_zip)}")
    if zd is not None:
        print(f"[데이터셋]             {nd:5d} 파일  원본 {sdata/1e9:5.2f} GB "
              f"→ {os.path.getsize(data_zip)/1e9:5.2f} GB")
        print(f"  {data_zip}")
        print(f"  md5 {md5(data_zip)}")
    else:
        print("[데이터셋] 생략 — 포함하려면 --with-dataset")

    man = os.path.join(a.out, "PACKAGE.md5")
    with open(man, "w") as f:
        for p in (code_zip, data_zip):
            if os.path.exists(p):
                f.write(f"{md5(p)}  {os.path.basename(p)}\n")
    print(f"  [저장] {man}")
    print("\n다른 서버에서:")
    print("  unzip tta_test_code.zip && unzip tta_test_dataset.zip   # 같은 위치에 풀면 합쳐진다")
    print("  cd tta_test && python3 preflight.py                     # 환경 확인")
    print("  TTA_DEVICE_IDS=0 ./run_all.sh                           # 12종 실행")


if __name__ == "__main__":
    main()
