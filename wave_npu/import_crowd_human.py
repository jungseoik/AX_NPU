"""군중혼잡(T8) 평가셋을 **사람이 라벨링한 정답**으로 재구성 — CrowdHuman.

왜 바꾸나: 기존 `TTA_dataset_fps1` 의 `labels.csv` 는 `count` 가 1000행 전부 소수점
(31.1 / 41.79 …)인 **밀도회귀 모델 출력**이고 `label` 은 거기에 30명 임계값을 건 파생값이다.
그 정답으로 CLIP-EBC 를 재면 추정-라벨 상관이 1.0000 이 나온다 — 같은 모델을 자기 출력으로
채점하는 꼴이라 F1 이 100 이어도 탐지 성능의 근거가 못 된다.

CrowdHuman(val 4,370장)은 사람이 직접 친 전신 bbox 라 **인원수가 사람 정답**이고,
30명 경계 양쪽에 충분히 분포한다(≥30 990장 / <30 3,380장 / 20~45 구간 1,283장).

표본 추출 규칙 — **모델 점수를 보지 않는다**:
  · 양성 = GT 인원 ≥ `--thr`(운영 규칙 30명), 음성 = 미만
  · 각 풀에서 **고정 시드 균등 무작위**로 40 / 60 을 뽑는다(다른 항목과 같은 40:60)
  · 경계 근처를 피하거나 쉬운 것만 고르지 않는다 — 풀 안에서 자연 분포 그대로다
정지 이미지라 흡연 HF 반입과 같이 2초 클립으로 만들고, 프레임 라벨은 전 구간 동일값이다.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import zipfile

import numpy as np
from tqdm import tqdm

REPO = "sshao0516/CrowdHuman"


def person_count(rec) -> int:
    """`ignore` 표시가 없는 person 박스 개수 = 사람이 센 인원."""
    return sum(1 for b in rec["gtboxes"]
               if b.get("tag") == "person" and not b.get("extra", {}).get("ignore", 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", default="eval/datasets/TTA_1종_군중혼잡_사람라벨")
    ap.add_argument("--thr", type=int, default=30, help="혼잡 판정 인원(운영 규칙)")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--crf", type=int, default=23)
    a = ap.parse_args()

    from huggingface_hub import hf_hub_download
    ann = hf_hub_download(REPO, "annotation_val.odgt", repo_type="dataset",
                          token=os.environ.get("HF_TOKEN"))
    recs = {}
    for line in open(ann):
        d = json.loads(line)
        recs[d["ID"]] = person_count(d)
    pos = sorted(k for k, v in recs.items() if v >= a.thr)
    neg = sorted(k for k, v in recs.items() if v < a.thr)
    print(f"[풀] CrowdHuman val {len(recs)}장 — 양성(≥{a.thr}명) {len(pos)} / 음성 {len(neg)}")

    rng = np.random.RandomState(a.seed)
    pick = ([(k, recs[k], 1) for k in rng.choice(pos, a.n_pos, replace=False)]
            + [(k, recs[k], 0) for k in rng.choice(neg, a.n_neg, replace=False)])
    cs = np.array([c for _, c, _ in pick])
    print(f"[표본] {len(pick)}장  인원 min {cs.min()} 중앙 {int(np.median(cs))} max {cs.max()}"
          f"  (경계 20~45 구간 {int(((cs >= 20) & (cs <= 45)).sum())}장 포함)")

    zp = hf_hub_download(REPO, "CrowdHuman_val.zip", repo_type="dataset",
                         token=os.environ.get("HF_TOKEN"))
    print(f"[zip] {zp}  ({os.path.getsize(zp) / 1e9:.2f} GB)")

    item = "crowd"
    out = os.path.join(a.dst, item)
    os.makedirs(out, exist_ok=True)
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    nf = int(round(a.seconds * a.fps))
    rows = []
    with zipfile.ZipFile(zp) as z:
        inzip = {os.path.basename(n): n for n in z.namelist() if n.lower().endswith(".jpg")}
        for i, (cid, cnt, lab) in enumerate(tqdm(pick, desc="  클립 생성", unit="건", ncols=78)):
            src = inzip.get(cid + ".jpg")
            if src is None:
                continue
            name = f"crowd_{'pos' if lab else 'neg'}_{sum(1 for r in rows if r['is_pos'] == lab) + 1}"
            mp4 = os.path.join(out, name + ".mp4")
            img = os.path.join(out, "_tmp.jpg")
            with open(img, "wb") as f:
                f.write(z.read(src))
            subprocess.run([ff, "-y", "-loglevel", "error", "-loop", "1", "-i", img,
                            "-t", str(a.seconds), "-r", str(a.fps),
                            "-vf", f"scale=-2:{a.height}", "-c:v", "libx264",
                            "-preset", "veryfast", "-crf", str(a.crf),
                            "-pix_fmt", "yuv420p", "-an", mp4], check=True)
            with open(mp4[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["clip_frame", item])
                w.writerows([[k, lab] for k in range(nf)])
            rows.append({"item": item, "name": name, "subtype": "pos" if lab else "neg",
                         "is_pos": lab, "event_col": item, "fps": a.fps,
                         "frames_video": nf, "frames_label": nf,
                         "event_frames": nf if lab else 0,
                         "gt_person": cnt, "thr": a.thr,
                         "out_mb": round(os.path.getsize(mp4) / 1e6, 2),
                         "src": f"CrowdHuman/val/{cid}.jpg",
                         "label_src": "CrowdHuman 사람 bbox 개수"})
            os.remove(img)

    mfp = os.path.join(a.dst, "MANIFEST.csv")
    with open(mfp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\n[완료] {len(rows)}건 → {a.dst}\n  [저장] {mfp}")


if __name__ == "__main__":
    main()
