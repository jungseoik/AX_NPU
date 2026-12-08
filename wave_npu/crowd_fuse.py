"""군중 혼잡(T8) 신호 결합·평가 — 프레임 점수 npz 를 만들고 클립 F1 을 스윕한다.

신호원
  pe   : PE-Core 임베딩 × crowd 프롬프트 (mean_margin)
  yolo : YOLO11 사람 카운트 (wave_npu/cache/crowd_cnt.npz, 값×30 = 인원수)
  ebc  : CLIP-EBC 밀도추정 카운트 (wave_npu.crowd_ebc)

사용:
  python -m wave_npu.crowd_fuse pe   --out wave_npu/cache/crowd_pe.npz
  python -m wave_npu.crowd_fuse eval --scores a.npz[,b.npz] [--fuse z|max] [--agg none|mean|max]
"""
from __future__ import annotations

import argparse
import csv
import glob
import itertools
import os

import numpy as np

ROOT = "eval/datasets/TTA_1종_군중혼잡"
ITEM = "crowd"


def load_labels(root=ROOT, item=ITEM):
    out = {}
    for p in sorted(glob.glob(os.path.join(root, item, "*.csv"))):
        rows = list(csv.reader(open(p)))[1:]
        out[os.path.splitext(os.path.basename(p))[0]] = np.asarray([int(r[1]) for r in rows], bool)
    return out


def prf1(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return (2 * p * r / max(p + r, 1e-12), p, r, tp, fp, fn)


def clip_f1(scores: dict, gt_clip: dict, ks=(1, 2, 3, 4, 6), steps=400):
    """임계값 × 연속 K 스윕 → 최고 클립 F1."""
    names = sorted(scores)
    gt = np.asarray([gt_clip[n] for n in names])
    allv = np.concatenate([scores[n] for n in names])
    grid = np.unique(np.quantile(allv, np.linspace(0.01, 0.995, steps)))
    best = None
    for thr in grid:
        runs = []
        for n in names:
            x = scores[n] >= thr
            mx = run = 0
            for v in x:
                run = run + 1 if v else 0
                mx = max(mx, run)
            runs.append(mx)
        runs = np.asarray(runs)
        for k in ks:
            f, p, r, tp, fp, fn = prf1(runs >= k, gt)
            if best is None or f > best[0]:
                best = (f, float(thr), k, p, r, tp, fp, fn)
    return best


def zscore(d):
    v = np.concatenate([d[k] for k in sorted(d)])
    m, s = v.mean(), v.std() + 1e-9
    return {k: (x - m) / s for k, x in d.items()}


def agg_scores(d, how):
    if how == "none":
        return d
    f = {"mean": np.mean, "max": np.max, "median": np.median, "min": np.min}[how]
    return {k: np.full(len(v), f(v), np.float32) for k, v in d.items()}


# ---------------------------------------------------------------- PE 점수
def cmd_pe(a):
    from . import data, prompts
    from .score import category_scores, sims_matrix, smooth
    ds = data.load(a.emb, ROOT, fps_sample=0.0, categories=("crowd",),
                   folders=("crowd",), label_format="csv")
    temb, cls, plist, extra = data.load_text(a.text, with_extra=True)
    mask = np.load(a.mask)["mask"]
    te, cl = temb[mask], cls[mask]
    sims = sims_matrix(ds.emb, te)
    raw = category_scores(sims, cl, ("crowd",), rule=a.rule,
                          cat2cls={"crowd": 9}, normal=0)
    sc = smooth(raw, ds.vid, a.win)[:, 0]
    out = {}
    for i, key in enumerate(ds.keys):
        out[key.split("/")[-1]] = sc[ds.vid == i].astype(np.float32)
    np.savez(a.out, **out)
    print(f"[저장] {a.out}  클립 {len(out)}")


# ---------------------------------------------------------------- 평가
def cmd_eval(a):
    lab = load_labels()
    gt_clip = {k: bool(v.any()) for k, v in lab.items()}
    srcs = []
    for path in a.scores.split(","):
        z = np.load(path)
        srcs.append({k: z[k].astype(np.float32) for k in z.files})
    names = sorted(set.intersection(*[set(s) for s in srcs]) & set(lab))
    srcs = [{k: s[k] for k in names} for s in srcs]

    def report(tag, d):
        d = agg_scores(d, a.agg)
        f, thr, k, p, r, tp, fp, fn = clip_f1(d, gt_clip, ks=[int(x) for x in a.ks.split(",")])
        print(f"  {tag:28s} 클립F1 {100*f:6.2f}  (P {p:.3f} R {r:.3f} thr {thr:.4f} K {k} "
              f"TP {tp} FP {fp} FN {fn})")
        return 100 * f

    print(f"클립 {len(names)}개 (양성 {sum(gt_clip[n] for n in names)})  agg={a.agg}")
    for i, s in enumerate(srcs):
        report(f"src{i}", s)
    if len(srcs) > 1:
        zs = [zscore(s) for s in srcs]
        for w in np.round(np.arange(0.1, 1.0, 0.1), 2):
            report(f"z-fuse w={w:.1f}", {k: w * zs[0][k] + (1 - w) * zs[1][k] for k in names})



# ---------------------------------------------------------------- 최종 결합 산출
def cmd_fuse(a):
    """z-정규화 가중합으로 최종 프레임 점수 npz 를 쓴다. --spec "경로:가중치,..." """
    parts = [p.rsplit(":", 1) for p in a.spec.split(",")]
    srcs = [(np.load(p), float(w)) for p, w in parts]
    names = sorted(set.intersection(*[set(z.files) for z, _ in srcs]))
    zs = [(zscore({n: z[n].astype(np.float32) for n in names}), w) for z, w in srcs]
    out = {n: sum(w * d[n] for d, w in zs).astype(np.float32) for n in names}
    np.savez(a.out, **out)
    print(f"[저장] {a.out}  클립 {len(out)}  가중치 {[w for _, w in parts]}")



# ---------------------------------------------------------------- 라벨 정합 진단
def cmd_offset(a):
    """클립 창이 '라벨을 잰 프레임'에서 몇 초 떨어져 있는지로 층화해 F1 을 본다.

    원본 라벨(labels/TTA_XXX.csv)의 count 는 **그 분의 첫 프레임(frame_idx=60·minute)**
    한 장에서 잰 값인데, 평가 클립은 그 분 안의 임의 6초 창이다. 창이 멀수록 클립
    내용과 GT 가 어긋난다 — 그 크기를 재는 진단이다(GT 를 고치지 않는다).
    """
    import glob as _glob
    import zipfile
    lab_min = {}
    if a.labels_zip:
        z = zipfile.ZipFile(a.labels_zip)
        srcs = [(n, z.open(n)) for n in z.namelist() if "/labels/" in n and n.endswith(".csv")]
    else:
        srcs = [(p, open(p, "rb")) for p in _glob.glob(os.path.join(a.labels_dir, "*.csv"))]
    for _, fh in srcs:
        for r in csv.DictReader(l.decode("utf-8-sig") for l in fh):
            lab_min[(r["clip_id"], int(r["minute"]))] = float(r["count"])

    rows = list(csv.DictReader(open(os.path.join(a.root, "MANIFEST.csv"), encoding="utf-8-sig")))
    z = np.load(a.scores)
    rec = []
    for r in rows:
        st = int(r["src_start_frame"]); m = st // 60
        rec.append((int(r["is_pos"]), st - 60 * m,
                    float(z[r["name"]].mean()), lab_min[(r["src"].replace(".mp4", ""), m)]))
    print(f"{'오프셋(초)':<12}{'n':>5}{'양성':>5}  {'최적F1':>8}  {'thr=30':>8}  corr(EBC,라벨count)")
    for lo, hi in ((0, 10), (11, 20), (21, 30), (31, 45), (46, 60), (0, 60)):
        sel = [x for x in rec if lo <= x[1] <= hi]
        if not sel:
            continue
        y = np.asarray([x[0] for x in sel], bool); e = np.asarray([x[2] for x in sel])
        c = np.asarray([x[3] for x in sel])
        if y.all() or not y.any():
            continue
        best = max((prf1(e >= t, y)[0], t) for t in np.unique(e))
        f30 = prf1(e >= 30, y)[0]
        print(f"{lo}-{hi:<9}{len(sel):>5}{int(y.sum()):>5}  {100*best[0]:8.2f}  {100*f30:8.2f}  "
              f"{np.corrcoef(e, c)[0, 1]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pe")
    p.add_argument("--emb", default="wave_npu/cache/emb_TTA_1종_군중혼잡")
    p.add_argument("--text", default="wave_npu/cache/text_feats_rest5.npz")
    p.add_argument("--mask", default="wave_npu/artifacts/mask_TTA_1종_군중혼잡.npz")
    p.add_argument("--rule", default="mean_margin")
    p.add_argument("--win", type=int, default=13)
    p.add_argument("--out", default="wave_npu/cache/crowd_pe.npz")
    p.set_defaults(fn=cmd_pe)
    e = sub.add_parser("eval")
    e.add_argument("--scores", required=True)
    e.add_argument("--agg", default="none", choices=["none", "mean", "max", "median", "min"])
    e.add_argument("--ks", default="1,2,3,4,6")
    e.set_defaults(fn=cmd_eval)
    g = sub.add_parser("fuse")
    g.add_argument("--spec", required=True, help="npz경로:가중치 를 콤마로")
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_fuse)
    o = sub.add_parser("offset")
    o.add_argument("--root", default=ROOT)
    o.add_argument("--scores", required=True)
    o.add_argument("--labels-zip",
                   default="nas192tb/TTA/중앙로_혼잡라벨_fps1/TTA_dataset_fps1.zip")
    o.add_argument("--labels-dir", default=None)
    o.set_defaults(fn=cmd_offset)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

