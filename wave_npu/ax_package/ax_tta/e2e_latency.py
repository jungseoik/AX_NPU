#!/usr/bin/env python3
"""TC10 E2E 탐지·알림 지연시간 — 실시간 재생 → Step1(PE/NPU) → Step2(Qwen3-VL 2B/NPU) → 경보.

합의서 TC10 시험절차:
  ① 시험환경·파이프라인 설정·시각 동기화·GT 이벤트 시작 시각 확인
  ② 시험 영상을 **원본 프레임레이트 기준으로 재생**하여 E2E 파이프라인에 입력
  ③ GT 의 이벤트 시작 시각 T_event 를 기록
  ④ 2차 판정 완료 후 최종 경보가 생성·출력된 시각 T_alarm 을 기록
  ⑤ Latency = T_alarm − T_event
  ⑥ ②~⑤ 를 10회 반복
  ⑦ 10회 평균 ≤ 8,000 ms 판정

시계 기준 (합의서 사전조건 "영상 재생 시각과 시스템 로그 시각이 동일 기준시계"):
    T0           재생 시작 벽시계(`time.monotonic`)
    T_event(벽)  = T0 + GT 이벤트 시작 초
    T_alarm(벽)  = 경보가 생성된 순간의 벽시계
    Latency      = T_alarm − T_event(벽)
  재생을 원본 fps 로 하기 때문에 영상 시각과 벽시계가 1:1 로 대응한다.
  (빨리 돌리면 둘의 대응이 깨져 지연시간이 의미를 잃는다 — 합의서가 실시간 재생을 요구하는 이유다.)

★ 모델 적재는 측정 구간 **밖**이다. 운영 환경에서 모델은 상주하므로, 재생 시작(T0) 전에 전부 올린다.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

CFG_NAME = {"falldown": "fall"}
# 2차 판정(VQA)이 적용되는 범위 = TC10 대상. 침입은 1차로 끝나 2차 단계가 없다.
E2E_CATS = ["falldown", "fire", "smoke"]


def load_targets(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--out", default="TC10_e2e_latency_result.csv")
    ap.add_argument("--log", default="TC10_e2e_latency_log.csv")
    ap.add_argument("--runinfo", default="TC10_e2e_latency_run_info.json")
    ap.add_argument("--device-ids", default=os.environ.get("TTA_DEVICE_IDS", "0"))
    ap.add_argument("--vlm", default="MODELS/qwen3vl_2b",
                    help="Qwen3-VL 2B 자산 경로(상대면 root 기준)")
    ap.add_argument("--no-step2", action="store_true",
                    help="2차 판정 없이 Step1 만 — 사전 점검용(성적서용 아님)")
    a = ap.parse_args()

    import cv2
    import numpy as np

    root = os.path.abspath(a.root)
    dev = [int(x) for x in a.device_ids.split(",") if x.strip() != ""]
    spec = json.load(open(os.path.join(root, "tta_ax_3.json"), encoding="utf-8"))
    win = spec["파이프라인"]["윈도우"]
    stride = int(win["이동간격_프레임"])
    tgt = load_targets(a.targets or os.path.join(root, "TC10_e2e_latency",
                                                 "TC10_e2e_latency_targets.csv"))

    print("[TC10] E2E 탐지·알림 지연시간")
    print(f"  회차 {len(tgt)}  |  NPU 카드 {dev}  |  기준 평균 ≤ 8,000 ms")
    print(f"  윈도우 {win['크기_프레임']}프레임 / 이동간격 {stride}프레임  (시험 전 확정, 시험 중 불변)")
    print(f"  재생: 원본 프레임레이트 (합의서 TC10 사전조건)")

    # ---------------------------------------------------- 모델 적재 (측정 구간 밖)
    print("\n  모델 적재 중 — 측정 구간 밖이다(운영 시 상주).")
    t_load = time.time()
    from pe_npu.inference import MXQInferenceFull
    from wave_npu.embed import to_model_input
    from wave_npu.score import category_scores, sims_matrix

    cfgs, txt = {}, {}
    for c in ("falldown", "fire", "smoke"):
        n = CFG_NAME.get(c, c)
        cfgs[c] = json.load(open(os.path.join(root, "config", f"{n}.json"), encoding="utf-8"))
        d = np.load(os.path.join(root, "config", f"text_{n}.npz"))
        txt[c] = (d["emb"].astype(np.float32), d["cls"].astype(np.int32))
    # ★ TC10 은 2단계 파이프라인(Step1 → VQA)의 지연시간을 재는 항목이고,
    #   2차 판정이 적용되는 범위가 화재·연기·쓰러짐 3종이다(config/vqa_prompts.yaml).
    #   침입은 1차(사람검출)로 끝나 2차 단계가 없으므로 이 항목의 대상이 아니다.
    bad = sorted({r["category"] for r in tgt} - set(E2E_CATS))
    if bad:
        raise SystemExit(f"[오류] TC10 대상이 아닌 카테고리: {', '.join(bad)}\n"
                         f"       2차 판정 적용 범위는 {', '.join(E2E_CATS)} 3종이다 — "
                         f"TC10_e2e_latency_targets.csv 를 확인할 것")
    pe = MXQInferenceFull(full_mxq_path=os.path.join(root, "MODELS", "pe_full.mxq"),
                          device_ids=dev)
    yolo = None

    vqa = None
    if not a.no_step2:
        vqa = _load_vqa(root, a.vlm, dev)
    prompts = _load_prompts(os.path.join(root, "config", "vqa_prompts.yaml"))
    print(f"  적재 완료 — {time.time() - t_load:.1f}s")

    rows = []
    for r in tgt:
        n = int(r["회차"])
        cat = r["category"]
        clip = r["clip"]
        path = os.path.join(root, "dataset", cat, clip)
        if not os.path.exists(path):
            raise SystemExit(f"[오류] 영상 없음: {path}")
        t_event_sec = float(r["t_event_sec"])

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        print(f"\n  [{n:2d}/{len(tgt)}] {cat:10s} {clip[:46]}")
        print(f"        fps {fps:.3f}   T_event(영상) {t_event_sec:.3f}s")

        # TC8 은 `win` 프레임 **중앙** 이동평균 뒤에 임계값을 본다. 실시간은 미래 프레임을
        # 못 쓰므로 같은 시간폭의 **꼬리** 이동평균으로 간다 — 인과적이고, 운영에서 쓰는 형태다.
        # 분석은 stride 프레임마다 하므로 win 프레임 구간 = round(win/stride) 개 표본.
        win_f = int(cfgs[cat]["win"])
        nwin = max(1, int(round(win_f / stride)))
        buf = collections.deque(maxlen=nwin)
        print(f"        평활창 {win_f}프레임 / 분석간격 {stride}프레임 → 꼬리평균 표본 {nwin}개")

        import datetime
        t0 = time.monotonic()                      # ★ 재생 시작 = 기준시계 원점
        t0_wall = datetime.datetime.now().astimezone()      # 영상 기준시각(절대)
        t_alarm = t_s1 = t_s2 = None
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            due = t0 + i / fps                     # 이 프레임이 나와야 할 시각
            now = time.monotonic()
            if now < due:
                time.sleep(due - now)              # ← 원본 fps 로 재생(합의서 TC10 사전조건)
            if t_alarm is None and i % stride == 0:
                buf.append(_step1(cat, fr, pe, yolo, cfgs, txt, to_model_input,
                                  sims_matrix, category_scores, np))
                if sum(buf) / len(buf) >= cfgs[cat]["thr"]:
                    t_s1 = time.monotonic()        # 단계별 처리 시각 — 1차 판정 완료
                    # TC10 은 지연시간 항목이다. 2차 판정의 yes/no 는 측정 대상이 아니고
                    # (그건 TC8 의 몫), 2차 판정이 끝나 경보가 나가기까지의 시간을 잰다.
                    if not a.no_step2:
                        _step2(vqa, fr, prompts, cat)
                    t_s2 = time.monotonic()        # 단계별 처리 시각 — 2차 판정 완료
                    t_alarm = t_s2                 # ★ 최종 경보 출력 시각
            i += 1
        cap.release()

        t_event_wall = t0 + t_event_sec
        if t_alarm is None:
            lat = None
            print(f"        경보 없음(미탐) — 합의서 예외사항에 따라 별도 기록")
        else:
            lat = (t_alarm - t_event_wall) * 1000.0
            print(f"        Step1 {t_s1 - t0:6.3f}s → Step2 {t_s2 - t0:6.3f}s → "
                  f"경보 {t_alarm - t0:6.3f}s   지연 {lat:8.1f} ms")
        rows.append(dict(회차=n, clip=f"{cat}/{clip}", category=cat, fps=round(fps, 3),
                         영상기준시각=t0_wall.isoformat(timespec="milliseconds"),
                         이벤트시작시각_s=t_event_sec,
                         Step1완료시각_s=round(t_s1 - t0, 3) if t_s1 else "",
                         Step2완료시각_s=round(t_s2 - t0, 3) if t_s2 else "",
                         경보출력시각_s=round(t_alarm - t0, 3) if t_alarm else "",
                         지연시간_ms=round(lat, 1) if lat is not None else "",
                         결과="경보" if t_alarm else "미탐"))

    pe.dispose()
    lats = [r["지연시간_ms"] for r in rows if r["지연시간_ms"] != ""]
    avg = statistics.fmean(lats) if lats else float("inf")
    verdict = "PASS" if lats and avg <= 8000 else "FAIL"

    print("\n  " + "-" * 62)
    print("  " + "회차".rjust(4) + "카테고리".rjust(12) + "이벤트시작(s)".rjust(14)
          + "Step1(s)".rjust(10) + "Step2(s)".rjust(10) + "경보(s)".rjust(10)
          + "지연(ms)".rjust(11))
    for r in rows:
        print(f"  {r['회차']:>4d}{r['category']:>12s}{r['이벤트시작시각_s']:>14.3f}"
              f"{str(r['Step1완료시각_s']):>10s}{str(r['Step2완료시각_s']):>10s}"
              f"{str(r['경보출력시각_s']):>10s}{str(r['지연시간_ms']):>11s}")
    print("  " + "-" * 62)
    print(f"  유효 {len(lats)}/{len(rows)}회   평균 E2E 지연시간 = **{avg:.1f} ms**"
          f"  (기준 ≤ 8,000)  → {verdict}")

    with open(a.log, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["지표", "회차수", "유효회차", "값", "기준", "판정"])
        w.writerow(["평균 E2E 지연시간(ms)", len(rows), len(lats), f"{avg:.1f}", "≤8000", verdict])
    json.dump({"평균_ms": round(avg, 1), "회차": len(rows), "유효회차": len(lats),
               "판정": verdict, "윈도우": win, "회차별": rows},
              open(a.runinfo, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  [저장] {a.out} / {a.log} / {a.runinfo}")
    return 0 if verdict == "PASS" else 1


# ------------------------------------------------------------------ Step1 / Step2

def _step1(cat, frame, pe, yolo, cfgs, txt, to_model_input, sims_matrix, category_scores, np):
    """프레임 1장의 1차 **원시 점수**. 판정(평활→임계값)은 호출부가 한다.

    ★ 임계값(`config/*.json` 의 `thr`)은 **`win` 프레임 이동평균을 거친 신호** 기준으로
      동결된 값이다. 원시 1프레임을 그대로 이 임계값과 비교하면 순간 튐에 반응해
      실제보다 훨씬 이르게 탐지된 것처럼 나온다 — 그래서 여기서 판정하지 않는다.
    """
    cf = cfgs[cat]
    emb = pe.infer(to_model_input(_prep(frame))).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
    raw = category_scores(sims_matrix(emb, txt[cat][0]), txt[cat][1], tuple(cf["cats"]),
                          rule=cf["rule"], cat2cls={k: int(v) for k, v in cf["cat2cls"].items()},
                          normal=int(cf["normal_class"]))
    return float(raw[0, int(cf["cat_index"])])


def _prep(bgr):
    """cv2 BGR 프레임 1장 → uint8 (1,3,336,336).

    ★ `wave_npu.embed.decode_video` 와 **같은 순서**로 해야 한다
      (BGR→RGB → CHW → torchvision bilinear+antialias 336). cv2.resize 로 바꾸면
      임베딩이 미세하게 달라져 동결 임계값이 안 맞는다.
    """
    import torch
    from torchvision.transforms import functional as TF
    from torchvision.transforms import InterpolationMode
    import cv2
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    t = TF.resize(t, [336, 336], interpolation=InterpolationMode.BILINEAR, antialias=True)
    return t.unsqueeze(0).numpy()


def _step2(vqa, frame, prompts, cat):
    """Qwen3-VL 2B 2차 이벤트 판정 — 프레임 + 운영 프롬프트 → 1토큰.

    반환값(yes/no)은 **증적용 기록**이다. TC10 의 측정 대상은 이 호출이 끝나기까지의
    시간이지 판정 내용이 아니다.
    """
    from PIL import Image
    model, processor, ask = vqa
    img = Image.fromarray(frame[:, :, ::-1])
    ans = ask(model, processor, img, prompts[cat], max_new_tokens=1)
    return "yes" if ans.strip().lower().startswith("y") else "no"


def _load_vqa(root, rel, dev):
    sys.path.insert(0, os.path.join(root, "lib"))
    from vlm_npu import ask, load_vlm
    p = rel if os.path.isabs(rel) else os.path.join(root, rel)
    if not os.path.exists(p):
        raise SystemExit(f"[오류] Qwen3-VL 자산이 없다: {p}\n"
                         f"  → INSTALL.md §5 를 보고 내려받거나, 점검만 하려면 --no-step2 를 준다")
    model, processor = load_vlm(p, device_id=dev[0])
    return model, processor, ask


def _load_prompts(p):
    import yaml
    d = yaml.safe_load(open(p, encoding="utf-8"))
    return {k: v["text"] for k, v in d.items() if k != "__meta__"}


if __name__ == "__main__":
    raise SystemExit(main())
