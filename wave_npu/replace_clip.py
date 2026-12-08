"""GT 가 성립하지 않는 클립을 **같은 장면의 미사용 원본 클립으로 교체**.

발견된 결함: `tailgate_pos_1`(원본 `ktt_7th/export/tailgate/f_tailgate_6_68.mp4`)은
63 프레임 내내 **배경 대비 변화 픽셀 0.0%** — 사람도 움직임도 없는데 구간 json 은
5 프레임을 따라들어가기로 표시한다. 원본(NAS)도 동일하게 정지 영상이라 **KTT 쪽 export
오프셋 오류**다. 모델이 맞힐 수 없는 표본이므로 지표에서 빼는 게 맞고, 항목당 100건을
유지해야 하므로 버리지 않고 교체한다.

교체 후보 선정은 **모델 점수와 무관**하다. 같은 장면(수동 ROI 가 있는 카메라)의 미사용
원본 클립을 경로 사전순으로 훑어 두 가지 타당성 조건만 본다.
  1. 배경 대비 변화 픽셀 최대값 ≥ `--min-motion` (정지 영상 배제)
  2. 구간 json 에서 복원한 클립 내 이벤트 프레임 ≥ 1
조건을 통과한 **첫 번째** 후보를 쓴다(점수 비교 없음).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import subprocess

import cv2
import numpy as np

from .relabel_ktt import NAS, load_segments
from .roi_build import scene_of


def motion_max(path, size=(240, 180), thr=25):
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, size).astype(np.float32))
    cap.release()
    if len(fr) < 3:
        return -1.0, len(fr)
    bg = np.median(np.stack(fr), 0)
    return max(float((np.abs(f - bg).mean(2) > thr).mean()) for f in fr), len(fr)


def frame_labels(src_rel, n, item):
    """클립 프레임 → 원본 프레임 매핑으로 0/1 라벨 복원(relabel_ktt 와 동일 규칙)."""
    m = re.match(r"^(.*)_(\d+)_(\d+)$", os.path.basename(src_rel)[:-4])
    if not m:
        return None
    stem, s0, e0 = m.group(1), int(m.group(2)), int(m.group(3))
    ktt = src_rel.split("/export/")[0]
    jp = os.path.join(NAS, ktt, stem + ".json")
    if not os.path.exists(jp):
        return None
    seg = load_segments(jp).get(item, [])
    sf = s0 + np.arange(n) * max(e0 - s0, 1) / max(n - 1, 1)
    lab = np.zeros(n, bool)
    for lo, hi in seg:
        lab |= (sf >= lo) & (sf <= hi)
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="eval/datasets/TTA_2종_월담_따라들어가기")
    ap.add_argument("--name", required=True, help="교체할 클립 이름 (예: tailgate_pos_1)")
    ap.add_argument("--min-motion", type=float, default=0.005, help="정지 영상 배제 기준")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    mfp = os.path.join(a.dst, "MANIFEST.csv")
    rows = list(csv.DictReader(open(mfp, encoding="utf-8-sig")))
    tgt = next((r for r in rows if r["name"] == a.name), None)
    if tgt is None:
        raise SystemExit(f"MANIFEST 에 {a.name} 없음")
    item, scene = tgt["item"], scene_of(tgt["src"])
    used = {r["src"] for r in rows}
    cur = os.path.join(a.dst, item, a.name + ".mp4")
    mm, nf = motion_max(cur)
    print(f"[현재] {a.name}  src={tgt['src']}  장면={scene}\n"
          f"       프레임 {nf}, 배경대비 최대 변화 {mm*100:.3f}%  "
          f"(라벨 이벤트 {tgt['event_frames']} 프레임)")

    ktt = tgt["src"].split("/export/")[0]
    cands = sorted(p for p in glob.glob(f"{NAS}/{ktt}/export/{item}/*.mp4")
                   if f"{ktt}/export/{item}/{os.path.basename(p)}" not in used
                   and scene_of(f"{ktt}/export/{item}/{os.path.basename(p)}") == scene)
    print(f"[후보] 같은 장면 미사용 원본 {len(cands)}건 — 사전순으로 타당성 검사")

    pick = None
    for p in cands:
        rel = f"{ktt}/export/{item}/{os.path.basename(p)}"
        m, n = motion_max(p)
        if m < a.min_motion:
            print(f"  ✗ {os.path.basename(p):38s} 움직임 {m*100:6.3f}% (정지)")
            continue
        lab = frame_labels(rel, n, item)
        if lab is None or not lab.any():
            print(f"  ✗ {os.path.basename(p):38s} 움직임 {m*100:6.3f}% / 이벤트 프레임 0")
            continue
        print(f"  ✓ {os.path.basename(p):38s} 움직임 {m*100:6.3f}% / 이벤트 {int(lab.sum())}/{n} 프레임 → 채택")
        pick = (p, rel, n, lab, m)
        break
    if pick is None:
        raise SystemExit("타당한 후보 없음")
    p, rel, n0, lab0, mo = pick
    if a.dry_run:
        return

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", p, "-vf", f"scale=-2:{a.height}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf),
                    "-pix_fmt", "yuv420p", "-an", cur], check=True)
    cap = cv2.VideoCapture(cur)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    lab = frame_labels(rel, n, item)
    with open(cur[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_frame", item])
        w.writerows([[i, int(v)] for i, v in enumerate(lab)])

    cap = cv2.VideoCapture(p)
    sfps = cap.get(cv2.CAP_PROP_FPS); sn = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); sH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    tgt.update({"src": rel, "fps": round(fps, 3), "width": W, "height": H,
                "frames_video": n, "frames_label": n, "event_frames": int(lab.sum()),
                "out_mb": round(os.path.getsize(cur) / 1e6, 2), "src_fps": round(sfps, 3),
                "src_wh": f"{sW}x{sH}", "src_dur": round(sn / max(sfps, 1), 2),
                "src_mb": round(os.path.getsize(p) / 1e6, 1), "label_src": "원본 구간 json"})
    with open(mfp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n[교체] {a.name}: {rel}  {W}x{H} {n}프레임 "
          f"이벤트 {int(lab.sum())} · 배경대비 최대 변화 {mo*100:.2f}%")
    print(f"  [갱신] {mfp}")


if __name__ == "__main__":
    main()
