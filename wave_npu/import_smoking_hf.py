"""흡연(T7) 평가셋을 HF 공개 데이터셋으로 재구성.

기존 `PIA_Smoking` 기반 평가셋은 **사람 키가 125px**(화면의 0.57%)이라 담배가 2~4픽셀이다.
크롭·확대·전용 분류기(SmokingCls)를 다 써도 67점에서 막혔다 — 모델이 아니라 해상도 한계다.
→ 근접 촬영된 공개 이미지 데이터셋으로 교체한다.

원천: HF `ccclllwww/smoking_img_final` (apache-2.0 계열, smoking 1889 / not_smoking 1031)
  이미지 분류셋이라 영상이 아니다 → 평가 파이프라인(클립+프레임 라벨)에 맞추려고
  **이미지 1장을 정지 영상 클립으로** 만든다(프레임 라벨은 전 구간 동일).

선별: YOLO11(NPU)로 사람 bbox 면적을 재서 **근접 촬영분 우선**(요청: "가까이서 보여지는 것").
      평가 대상(PE/SmokingCls)이 아닌 별개 검출기라 순환 선별이 아니다.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess

import cv2
import numpy as np
from tqdm import tqdm

REPO = "ccclllwww/smoking_img_final"


def fetch(repo: str, want_pos: int, want_neg: int, cache: str):
    """HF 에서 이미지 목록을 받아 로컬로 내려받는다. (경로, 양성여부) 리스트."""
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = api.list_repo_files(repo, repo_type="dataset")
    pos = [f for f in files if "/smoking/" in f and f.lower().endswith((".jpg", ".png", ".jpeg"))]
    neg = [f for f in files if "/not_smoking/" in f and f.lower().endswith((".jpg", ".png", ".jpeg"))]
    rng = np.random.default_rng(42)
    rng.shuffle(pos); rng.shuffle(neg)
    # 근접 선별로 버릴 것을 감안해 넉넉히 받는다
    take = [(f, 1) for f in pos[:want_pos * 4]] + [(f, 0) for f in neg[:want_neg * 3]]
    os.makedirs(cache, exist_ok=True)
    out = []
    for f, y in tqdm(take, desc="  HF 다운로드", unit="장", ncols=78):
        try:
            p = hf_hub_download(repo, f, repo_type="dataset")
        except Exception:
            continue
        out.append((p, y))
    return out


def score_closeness(items, device_ids, batch=32):
    """YOLO11 로 사람 bbox 최대 면적비 → 근접도. 사람 없으면 0."""
    from yolo_npu.detect import YOLONPU
    det = YOLONPU.load("yolo11m", "single",
                       device_ids=[int(x) for x in device_ids.split(",")], conf_thres=0.25)
    out = []
    for s in tqdm(range(0, len(items), batch), desc="  근접도", unit="배치", ncols=78):
        blk = items[s:s + batch]
        imgs, keep = [], []
        for p, y in blk:
            im = cv2.imread(p)
            if im is not None:
                imgs.append(im); keep.append((p, y, im.shape[0], im.shape[1]))
        if not imgs:
            continue
        for d, (p, y, H, W) in zip(det.detect_batch(imgs), keep):
            a = max(((x[2] - x[0]) * (x[3] - x[1]) / (H * W)
                     for x in d if int(x[5]) == 0), default=0.0)
            out.append({"path": p, "is_pos": y, "area": float(a), "h": H, "w": W})
    del det
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--dst", default="eval/datasets/TTA_1종_흡연HF")
    ap.add_argument("--item", default="smoking")
    ap.add_argument("--n-pos", type=int, default=40)
    ap.add_argument("--n-neg", type=int, default=60)
    ap.add_argument("--sec", type=float, default=2.0, help="정지 이미지를 몇 초 클립으로")
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--min-area", type=float, default=0.05, help="근접 하한(사람 면적비)")
    ap.add_argument("--device-ids", default="1,3,4,5")
    ap.add_argument("--cache", default="wave_npu/cache/_smokehf")
    a = ap.parse_args()

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()

    items = fetch(a.repo, a.n_pos, a.n_neg, a.cache)
    print(f"[원천] {len(items)}장 다운로드")
    sc = score_closeness(items, a.device_ids)
    pos = sorted([x for x in sc if x["is_pos"]], key=lambda r: -r["area"])
    neg = sorted([x for x in sc if not x["is_pos"]], key=lambda r: -r["area"])
    pos = [x for x in pos if x["area"] >= a.min_area][:a.n_pos]
    neg = [x for x in neg if x["area"] >= a.min_area][:a.n_neg]
    print(f"[선별] 양성 {len(pos)}/{a.n_pos}  음성 {len(neg)}/{a.n_neg}  "
          f"(사람 면적비 ≥ {a.min_area})")
    if pos:
        print(f"  양성 면적비 {pos[0]['area']:.3f} ~ {pos[-1]['area']:.3f}")

    d = os.path.join(a.dst, a.item)
    os.makedirs(d, exist_ok=True)
    rows = []
    n = int(a.sec * a.fps)
    for tag, group in (("pos", pos), ("neg", neg)):
        for i, r in enumerate(tqdm(group, desc=f"  {tag} 클립화", unit="장", ncols=78), 1):
            name = f"{a.item}_{tag}_{i}"
            dst = os.path.join(d, name + ".mp4")
            cmd = [ff, "-y", "-loglevel", "error", "-loop", "1", "-i", r["path"],
                   "-t", f"{a.sec}", "-r", str(a.fps),
                   "-vf", f"scale=-2:{a.height}", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "20", "-pix_fmt", "yuv420p", dst]
            if subprocess.run(cmd, capture_output=True).returncode != 0:
                continue
            cap = cv2.VideoCapture(dst)
            nf, w, h = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(3)), int(cap.get(4))
            cap.release()
            with open(dst[:-4] + ".csv", "w", encoding="utf-8", newline="") as f:
                wr = csv.writer(f); wr.writerow(["clip_frame", a.item])
                wr.writerows([[j, r["is_pos"]] for j in range(nf)])
            rows.append({"item": a.item, "name": name, "subtype": tag, "is_pos": r["is_pos"],
                         "event_col": a.item, "fps": float(a.fps), "width": w, "height": h,
                         "frames_video": nf, "frames_label": nf,
                         "event_frames": nf if r["is_pos"] else 0,
                         "out_mb": round(os.path.getsize(dst) / 1e6, 3),
                         "person_area": round(r["area"], 4),
                         "src": os.path.basename(r["path"]), "src_wh": f"{r['w']}x{r['h']}",
                         "label_src": f"HF {a.repo} 폴더라벨(smoking/not_smoking)"})
    cols = list(rows[0].keys())
    with open(os.path.join(a.dst, "MANIFEST.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=cols); w_.writeheader(); w_.writerows(rows)
    p_ = [r for r in rows if r["is_pos"]]
    print(f"\n[완료] {a.dst}  {len(rows)}건 (양성 {len(p_)} / 음성 {len(rows) - len(p_)})  "
          f"{sum(r['out_mb'] for r in rows):.0f} MB")
    print(f"  사람 면적비 중앙 {np.median([r['person_area'] for r in rows]):.3f} "
          f"(기존 PIA_Smoking 은 0.006)")


if __name__ == "__main__":
    main()
