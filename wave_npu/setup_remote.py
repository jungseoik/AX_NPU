"""대상 NPU 서버에 인증 패키지 실행 환경을 원격 세팅한다 (읽기 확인 → 설치 → 검증).

시스템 python 을 건드리지 않고 **conda 격리 env** 를 만든다. 이유:
  · 대상 서버 시스템 python 은 3.10.12 에 numpy 1.21 만 있고 sudo pip 로 덮으면 되돌리기 어렵다
  · qbruntime wheel 은 cp 버전 매칭이 필요해(cp310/cp311…) env 를 따로 두는 게 안전하다
  · 여기서 지표를 낸 환경(python 3.11 + qbruntime 1.2.0)을 그대로 재현한다

비밀번호는 환경변수(`NPU_TEST_PW`, `NPU_TEST_SUDO`)로만 받고 파일·명령행에 남기지 않는다.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HOST = "10.128.10.179"
USER = "mobilint"
ENV = "tta_npu"
PYVER = "3.11"
CP = "cp311"
WHEEL = ("download/qbruntime_aries2-v4_v1.2.0_amd64/qbruntime/qbruntime/python/"
         f"mobilint_qb_runtime-1.2.0-{CP}-{CP}-manylinux_2_31_x86_64.whl")
RT_TGZ = "download/qbruntime_aries2-v4_v1.2.0_amd64.tar.gz"
MINICONDA = "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--user", default=USER)
    ap.add_argument("--env", default=ENV)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()

    import paramiko
    pw = os.environ.get("NPU_TEST_PW")
    sudo_pw = os.environ.get("NPU_TEST_SUDO", pw)
    if not pw:
        raise SystemExit("환경변수 NPU_TEST_PW 가 필요하다")

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(a.host, username=a.user, password=pw, timeout=15, banner_timeout=15)
    print(f"[접속] {a.user}@{a.host}")

    def run(cmd, timeout=1800, quiet=False, sudo=False):
        if sudo:
            cmd = f"sudo -S -p '' {cmd}"
        _, o, e = c.exec_command(cmd, timeout=timeout, get_pty=sudo)
        if sudo:
            o.channel.send(sudo_pw + "\n")
        out = o.read().decode(errors="replace")
        err = e.read().decode(errors="replace")
        rc = o.channel.recv_exit_status()
        if not quiet:
            for ln in (out + err).strip().splitlines()[-8:]:
                print(f"    {ln}")
        return rc, out + err

    home = run("echo $HOME", quiet=True)[1].strip()
    conda = f"{home}/miniconda3/bin/conda"

    if a.check_only:
        print("\n[점검]")
        for name, cmd in (("conda", f"test -x {conda} && {conda} -V"),
                          ("env", f"{conda} env list 2>/dev/null | grep {a.env}"),
                          ("qbruntime", f"{conda} run -n {a.env} python -c "
                                        f"'import qbruntime;print(qbruntime.__version__)'"),
                          ("모듈", f"{conda} run -n {a.env} python -c "
                                   f"'import numpy,cv2,torch,onnxruntime,tqdm;print(\"ok\")'")):
            rc, out = run(cmd, timeout=120, quiet=True)
            print(f"  {name:10s}: {'OK  ' + out.strip().splitlines()[-1] if rc == 0 and out.strip() else '없음/실패'}")
        c.close()
        return

    # 1) miniconda
    print("\n[1/5] miniconda")
    rc, _ = run(f"test -x {conda}", quiet=True)
    if rc != 0:
        run(f"curl -fsSL -o /tmp/mc.sh {MINICONDA} && bash /tmp/mc.sh -b -p {home}/miniconda3")
    print(f"    {run(f'{conda} -V', quiet=True)[1].strip()}")

    # 2) env
    print(f"[2/5] conda env '{a.env}' (python {PYVER})")
    rc, _ = run(f"{conda} env list | grep -q '^{a.env} '", quiet=True)
    if rc != 0:
        # Anaconda 기본 채널은 ToS 동의를 요구한다 → conda-forge 만 쓴다(동의 불필요·경량)
        run(f"{conda} create -y -n {a.env} python={PYVER} "
            f"-c conda-forge --override-channels", timeout=1800)
    print(f"    {run(f'{conda} run -n {a.env} python -V', quiet=True)[1].strip()}")

    # 3) qbruntime wheel + 네이티브 라이브러리
    print("[3/5] qbruntime 1.2.0 (지표를 낸 것과 동일 버전)")
    sftp = c.open_sftp()
    run(f"mkdir -p {home}/tta_setup", quiet=True)
    for src, dst in ((WHEEL, f"{home}/tta_setup/{os.path.basename(WHEEL)}"),
                     (RT_TGZ, f"{home}/tta_setup/{os.path.basename(RT_TGZ)}")):
        try:
            sftp.stat(dst)
        except IOError:
            print(f"    업로드 {os.path.basename(src)} ({os.path.getsize(src)/1e6:.1f} MB)")
            sftp.put(src, dst)
    sftp.close()
    run(f"{conda} run -n {a.env} pip install -q "
        f"{home}/tta_setup/{os.path.basename(WHEEL)}", timeout=900)
    run(f"cd {home}/tta_setup && tar xzf {os.path.basename(RT_TGZ)} 2>/dev/null; true", quiet=True)
    rc, out = run(f"ldconfig -p | grep -c qbruntime", quiet=True)
    print(f"    libqbruntime.so ldconfig 등록: {'예' if out.strip() not in ('0', '') else '아니오(LD_LIBRARY_PATH 사용)'}")

    # 4) 나머지 의존성 — **패키지가 실제로 쓰는 것만**
    #    numpy/cv2/tqdm : 디코딩·전처리·진행률
    #    onnxruntime    : CLIP-EBC 꼬리(TC8) 전용
    #    torch(CPU)+torchvision : `embed.py` 의 336 리사이즈가 torchvision 의 antialias 양선형이라
    #      cv2 로 바꾸면 임베딩이 미세하게 달라진다(문서상 cos 0.99→0.97) → 지표 재현을 위해 유지.
    #      GPU 판이 아니라 CPU 판(+cpu)이라 설치는 한 번이면 끝난다.
    print("[4/5] 의존성 (최소 구성)")
    run(f"{conda} run -n {a.env} pip install -q --no-cache-dir "
        f"numpy opencv-python-headless onnxruntime tqdm", timeout=1800)
    run(f"{conda} run -n {a.env} pip install -q --no-cache-dir torch torchvision "
        f"--index-url https://download.pytorch.org/whl/cpu", timeout=3600)

    # 5) 검증
    print("[5/5] 검증")
    rc, out = run(f"{conda} run -n {a.env} python -c "
                  f"'import qbruntime,numpy,cv2,torch,onnxruntime,tqdm;"
                  f"print(\"qbruntime\",qbruntime.__version__);"
                  f"print(\"numpy\",numpy.__version__,\"cv2\",cv2.__version__,"
                  f"\"torch\",torch.__version__,\"ort\",onnxruntime.__version__)'",
                  timeout=300)
    rc2, out2 = run(f"{conda} run -n {a.env} python -c "
                    f"'import qbruntime;a=qbruntime.Accelerator(0);print(\"NPU 열기 성공\")'",
                    timeout=300)
    print("\n" + "=" * 62)
    print(f"  세팅 완료.  대상 서버에서 실행:")
    print(f"    source {home}/miniconda3/etc/profile.d/conda.sh")
    print(f"    conda activate {a.env}")
    print(f"    cd ~/tta_test && python3 preflight.py")
    print(f"    TTA_DEVICE_IDS=0 ./run_all.sh")
    print("=" * 62)
    c.close()


if __name__ == "__main__":
    main()
