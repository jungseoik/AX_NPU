"""ax_tta 인증 패키지를 zip 으로 묶는다 (TTA-26-03036 TC8·TC9·TC10).

  · 코드·모델·설정·정답 zip : 항상 (약 3.2 GB — Qwen3-VL 2B 가 2.7 GB)
  · 데이터셋 zip            : `--with-dataset` 일 때만 (약 1.4 GB, 영상 400건)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import zipfile

SKIP_DIR = {"__pycache__", ".ipynb_checkpoints"}


def md5(p, chunk=1 << 22):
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
    ap.add_argument("--pkg", default="wave_npu/ax_package/ax_tta")
    ap.add_argument("--out", default="wave_npu/ax_package")
    ap.add_argument("--with-dataset", action="store_true")
    a = ap.parse_args()

    base = os.path.abspath(a.pkg)
    top = os.path.basename(base)
    # ★ --pkg 기본값이 상대경로라 다른 cwd 에서 돌리면 조용히 빈 zip 이 나온다 — 먼저 막는다.
    if not os.path.isdir(base):
        raise SystemExit(f"[!] 패키지 폴더가 없다: {base}\n    --pkg 로 절대경로를 주거나 레포 최상위에서 실행할 것")
    os.makedirs(a.out, exist_ok=True)
    code_zip = os.path.join(a.out, "ax_tta_code.zip")
    data_zip = os.path.join(a.out, "ax_tta_dataset.zip")

    nc = nd = sc = sd = 0
    zc = zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=6)
    zd = (zipfile.ZipFile(data_zip, "w", zipfile.ZIP_STORED)   # 영상은 이미 압축돼 있다
          if a.with_dataset else None)
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIR]
        for f in files:
            p = os.path.join(root, f)
            arc = os.path.join(top, os.path.relpath(p, base))
            if os.path.relpath(p, base).startswith("dataset" + os.sep):
                if zd is not None:
                    zd.write(os.path.realpath(p), arc)
                    nd += 1
                    sd += os.path.getsize(os.path.realpath(p))
            else:
                zc.write(os.path.realpath(p), arc)
                nc += 1
                sc += os.path.getsize(os.path.realpath(p))
    zc.close()
    if nc == 0:
        raise SystemExit(f"[!] 담긴 파일이 0개다 — {base} 를 확인할 것")
    print(f"[코드·모델·설정·정답] {nc:6d} 파일  원본 {sc / 1e9:5.2f} GB → "
          f"{os.path.getsize(code_zip) / 1e9:5.2f} GB")
    print(f"  {code_zip}")
    print(f"  md5 {md5(code_zip)}")
    if zd is not None:
        zd.close()
        print(f"[데이터셋]          {nd:6d} 파일  원본 {sd / 1e9:5.2f} GB → "
              f"{os.path.getsize(data_zip) / 1e9:5.2f} GB")
        print(f"  {data_zip}")
        print(f"  md5 {md5(data_zip)}")
    else:
        print("[데이터셋] 생략 — 포함하려면 --with-dataset")
    print("\n다른 서버에서:")
    print("  unzip ax_tta_code.zip && unzip ax_tta_dataset.zip")
    print("  cd ax_tta && python3 preflight.py && ./run_all.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
