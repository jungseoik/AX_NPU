"""TC8 침입 전용 음성 50건 생성 — 통제구역, 사람 없는 구간.

왜 따로 만드는가:
  침입 1차 판정은 YOLO11 **사람 검출 최대 confidence** 다. 통제구역 개념이 없다.
  그래서 쓰러짐·화재·연기 영상을 침입의 음성으로 쓰면, 그 영상에 **사람이 있다는 이유만으로**
  전부 오탐이 된다(실측: 쓰러짐 50/50, 화재 20/50, 연기 23/50 → FP 93, F1 0.5181).
  정답 라벨이 틀린 게 아니라 — 대합실에 사람이 서 있는 건 침입이 아니다 —
  **음성의 전제가 다른 것**이다.

  그래서 침입의 음성은 **같은 통제구역에서 사람이 들어오기 전 구간**으로 한다.
  03361(12종) TC4 가 쓴 구성과 동일하고 거기서 F1 95.15 가 나왔다.

★ 선택은 점수와 무관하다 — 원천 json 의 이벤트 시작 시각만 보고 자른다.
  모델 출력을 보고 고르면 측정이 아니라 자기확인이 된다.

규칙:
  쓸 수 있는 구간 = [0, 이벤트시작 − MARGIN]
  그 구간에서 앞에서부터 최대 MAXLEN 초를 자른다(최소 MINLEN 초).
  50건이 안 차면 구간이 긴 영상부터 두 번째 클립을 더 자른다.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess

MARGIN = 0.5      # 이벤트 시작 직전은 사람이 프레임에 걸칠 수 있어 띄운다
MINLEN = 2.0
MAXLEN = 5.0


def _ffmpeg():
    """시스템에 ffmpeg 가 없어도 되도록 imageio-ffmpeg 번들을 쓴다(augment_ax 와 동일)."""
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FF = None


def ffmpeg_cut(src, dst, start, dur):
    # -ss 를 입력 **뒤에** 둔다 — 정확한 프레임 경계를 위해(augment_ax.cut 과 동일 규약).
    cmd = [FF, "-y", "-loglevel", "error", "-i", src, "-ss", f"{start:.3f}",
           "-t", f"{dur:.3f}", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-an", dst]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"[오류] ffmpeg 실패: {dst}\n{r.stderr.decode()[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="eval/datasets/TTA_인증용/intrusion")
    ap.add_argument("--out", default="wave_npu/ax_package/ax_tta/dataset_neg/intrusion")
    ap.add_argument("--manifest", default="wave_npu/ax_package/ax_tta/TC08_detection_f1/"
                                          "TC08_detection_f1_negatives.csv")
    ap.add_argument("-n", type=int, default=50)
    a = ap.parse_args()

    global FF
    FF = _ffmpeg()

    spans = []
    for js in sorted(f for f in os.listdir(a.src) if f.endswith(".json")):
        d = json.load(open(os.path.join(a.src, js), encoding="utf-8"))
        ev = [e["timestamp"][0] for e in d.get("events", []) if e["category"] == "intrusion"]
        if not ev:
            continue
        spans.append((d["clip"], max(0.0, min(ev) - MARGIN)))

    os.makedirs(a.out, exist_ok=True)
    rows, k = [], 0
    # 1차: 영상마다 1건씩(파일명 순) — 치우치지 않게
    for clip, usable in spans:
        if k >= a.n or usable < MINLEN:
            continue
        k += 1
        dur = min(MAXLEN, usable)
        name = f"intrusion_neg_{k:02d}.mp4"
        ffmpeg_cut(os.path.join(a.src, clip), os.path.join(a.out, name), 0.0, dur)
        rows.append(dict(name=name, src_clip=clip, start=0.0, dur=round(dur, 3),
                         usable=round(usable, 3), 차수=1))
    # 2차: 모자라면 구간이 긴 영상부터 두 번째 클립
    for clip, usable in sorted(spans, key=lambda x: -x[1]):
        if k >= a.n:
            break
        s2 = MAXLEN + 0.5
        if usable - s2 < MINLEN:
            continue
        k += 1
        dur = min(MAXLEN, usable - s2)
        name = f"intrusion_neg_{k:02d}.mp4"
        ffmpeg_cut(os.path.join(a.src, clip), os.path.join(a.out, name), s2, dur)
        rows.append(dict(name=name, src_clip=clip, start=round(s2, 3), dur=round(dur, 3),
                         usable=round(usable, 3), 차수=2))

    os.makedirs(os.path.dirname(a.manifest), exist_ok=True)
    with open(a.manifest, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, ["name", "src_clip", "start", "dur", "usable", "차수"])
        w.writeheader()
        w.writerows(rows)

    tot = sum(r["dur"] for r in rows)
    print(f"  침입 음성 {len(rows)}건 생성 (1차 {sum(1 for r in rows if r['차수']==1)} / "
          f"2차 {sum(1 for r in rows if r['차수']==2)})  총 {tot:.1f}초")
    print(f"  선택 기준: 이벤트 시작 −{MARGIN}s 이전 구간, 점수 미사용")
    print(f"  [저장] {a.out}/")
    print(f"  [저장] {a.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
