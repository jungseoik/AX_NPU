"""Product-AI-mono 운영 모델(ONNX) → MXQ 컴파일. calib 은 **TTA 평가 클립에서 직접** 뽑는다.

대상 (HF `PIA-SPACE-LAB/<파일명에서 확장자 뗀 것>` 규칙 — 운영 테스트 fixture 와 동일):
  PersonDet_v3.7.0         (3,640,640)  사람 검출  — T5 배회 / T11 월담 / T12 따라들어가기
  PersonWalljumpCls_v2.7.0 (3,224,224)  2클래스 분류 — T11/T12 2단계

운영 TRT 빌드는 동적 배치(min/opt/max profile)를 쓰지만 **MXQ 는 고정 배치**다.
→ batch=1 로 고정 컴파일하고, 배치는 `pe_npu`/`yolo_npu` 와 같이
   **카드당 1모델 + 멀티스레드 동기 infer** 로 처리한다.

calib: 평가에 쓸 TTA 클립에서 프레임을 뽑아 각 모델의 **실제 입력 형식**으로 저장한다.
  · 검출기  = letterbox 640 + RGB + /255      (운영 preprocess 와 동일)
  · 분류기  = 사람 bbox 크롭 → letterbox 224 + RGB + /255
    분류기 calib 은 "사람 크롭" 분포여야 하므로 **YOLO11(NPU)로 먼저 사람을 잡아** 크롭한다.

실행은 컴파일러 컨테이너 안에서:
  docker exec mblt_compiler python -m wave_npu.compile_prod --model det --calib-num 64
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np

MODELS = {
    "det": {"repo": "PIA-SPACE-LAB/PersonDet_v3.7.0", "file": "PersonDet_v3.7.0.onnx",
            "size": 640, "kind": "detect"},
    "cls": {"repo": "PIA-SPACE-LAB/PersonWalljumpCls_v2.7.0",
            "file": "PersonWalljumpCls_v2.7.0.onnx", "size": 224, "kind": "classify"},
    # SmokingCls 는 HF 에 .pt 만 있다 → ultralytics 로 CPU export 한 onnx 를 쓴다.
    # (구버전 체크포인트가 ClassifyLetterbox 를 참조하므로 로드 전에 스텁을 채워야 한다)
    "smokecls": {"repo": None, "file": "SmokingCls_v0.1.0.onnx", "size": 224,
                 "kind": "classify"},
    # CLIP-EBC 군중 밀도회귀. 입력이 이미 224 고정(슬라이딩 윈도우 전용)이라 배치만 1 로 고정.
    # calib 은 군중 클립에서 **224 윈도우**를 뽑아야 한다(프레임 전체가 아니라).
    "crowd": {"repo": "PIA-SPACE-LAB/CLIP_EBC_nwpu_rmse_onnx",
              "file": "CLIP_EBC_nwpu_rmse_onnx.onnx", "size": 224, "kind": "window"},
    # 그대로는 컴파일이 안 된다 — 마지막 노드가 Softmax(axis=1)라 NHWC 에서 지원 밖이다.
    # `python -m wave_npu.split_ebc` 가 그 직전에서 자른 trunk 를 쓰고, 꼬리(softmax·bin 가중합)는
    # numpy 로 붙인다. 이미 batch 고정본이라 fix_batch 를 다시 타지 않는다.
    "crowd_trunk": {"repo": None, "file": "CLIP_EBC_trunk_b1.onnx", "size": 224,
                    "kind": "window", "prefixed": True},
}
SCHEMES = ["single", "multi", "global4", "global8"]
# calib 을 뽑을 평가 클립 (해당 모델이 실제로 쓰일 항목)
CALIB_SRC = ["eval/datasets/TTA_2종_월담_따라들어가기/walljump",
             "eval/datasets/TTA_2종_월담_따라들어가기/tailgate",
             "eval/datasets/TTA_2종_흡연_배회/loitering"]


def letterbox(img, size, color=114):
    """비율 유지 리사이즈 + 패딩. (이미지, 비율, (dw,dh))"""
    import cv2
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((size, size, 3), color, np.uint8)
    dh, dw = (size - nh) // 2, (size - nw) // 2
    out[dh:dh + nh, dw:dw + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, (dw, dh)


def _frames_from_clips(dirs, n_frames: int, per_clip: int = 2):
    """평가 클립들에서 프레임을 고르게 뽑는다 (BGR ndarray 리스트)."""
    import cv2
    clips = []
    for d in dirs:
        clips += sorted(glob.glob(os.path.join(d, "*.mp4")))
    if not clips:
        raise FileNotFoundError(f"calib 클립 없음: {dirs}")
    rng = np.random.default_rng(42)
    rng.shuffle(clips)
    out = []
    for p in clips:
        if len(out) >= n_frames:
            break
        cap = cv2.VideoCapture(p)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in np.linspace(0, max(n - 1, 0), per_clip).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                out.append(fr)
        cap.release()
    return out[:n_frames]


def build_calib_det(out_dir: str, n: int, size: int) -> str:
    """검출기 calib: 프레임 전체를 letterbox 640 + RGB + /255."""
    import cv2
    frames = _frames_from_clips(CALIB_SRC, n)
    npy = os.path.join(out_dir, "calib_det")
    os.makedirs(npy, exist_ok=True)
    paths = []
    for i, fr in enumerate(frames):
        lb, _, _ = letterbox(fr, size)
        x = np.ascontiguousarray(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        fp = os.path.abspath(os.path.join(npy, f"c{i:04d}.npy"))
        np.save(fp, x)
        paths.append(fp)
    lst = os.path.join(npy, "npy_files.txt")
    open(lst, "w").write("\n".join(paths) + "\n")
    print(f"[calib:det] {len(paths)}장 (평가 클립 프레임 전체) -> {lst}")
    return lst


def build_calib_cls(out_dir: str, n: int, size: int, device_ids: str) -> str:
    """분류기 calib: **사람 크롭** 분포여야 한다 → YOLO11(NPU)로 사람을 잡아 크롭."""
    import cv2
    from yolo_npu.detect import YOLONPU
    frames = _frames_from_clips(CALIB_SRC, max(n, 40) * 2)
    det = YOLONPU.load("yolo11m", "single",
                       device_ids=[int(x) for x in device_ids.split(",")], conf_thres=0.4)
    npy = os.path.join(out_dir, "calib_cls")
    os.makedirs(npy, exist_ok=True)
    paths = []
    for dets, fr in zip(det.detect_batch(frames), frames):
        H, W = fr.shape[:2]
        for x1, y1, x2, y2, conf, c in dets:
            if int(c) != 0 or len(paths) >= n:
                continue
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(W, int(x2)), min(H, int(y2))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            lb, _, _ = letterbox(fr[y1:y2, x1:x2], size)
            xa = np.ascontiguousarray(
                cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
            fp = os.path.abspath(os.path.join(npy, f"c{len(paths):04d}.npy"))
            np.save(fp, xa)
            paths.append(fp)
        if len(paths) >= n:
            break
    del det
    lst = os.path.join(npy, "npy_files.txt")
    open(lst, "w").write("\n".join(paths) + "\n")
    print(f"[calib:cls] {len(paths)}장 (YOLO11로 잡은 사람 크롭) -> {lst}")
    return lst


def build_calib_window(out_dir: str, n: int, size: int) -> str:
    """CLIP-EBC calib: 군중 클립 프레임에서 **224 윈도우**를 격자로 잘라낸다.
    ImageNet 정규화(운영 CPONNXConfig mean/std)를 그대로 적용한다."""
    import cv2
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)
    frames = _frames_from_clips(["eval/datasets/TTA_1종_군중혼잡/crowd"], max(n // 6 + 2, 8), 3)
    npy = os.path.join(out_dir, "calib_crowd")
    os.makedirs(npy, exist_ok=True)
    paths = []
    for fr in frames:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - MEAN) / STD
        H, W = rgb.shape[:2]
        for r0 in range(0, max(H - size, 0) + 1, size):
            for c0 in range(0, max(W - size, 0) + 1, size):
                if len(paths) >= n:
                    break
                w = rgb[r0:r0 + size, c0:c0 + size]
                if w.shape[:2] != (size, size):
                    continue
                fp = os.path.abspath(os.path.join(npy, f"c{len(paths):04d}.npy"))
                # ★ calib npy 는 **HWC** 로 저장한다(det/cls 와 동일). CHW 로 주면 컴파일러가
                # 이미 HWC 인 줄 알고 한 번 더 치환해 `expected input[1,224,3,224]` 로 죽는다.
                np.save(fp, np.ascontiguousarray(w))
                paths.append(fp)
    lst = os.path.join(npy, "npy_files.txt")
    open(lst, "w").write("\n".join(paths) + "\n")
    print(f"[calib:crowd] {len(paths)}개 224 윈도우 -> {lst}")
    return lst


def fix_batch(onnx_path: str, out_path: str, size: int, batch: int = 1) -> str:
    """동적 shape ONNX → **batch/H/W 고정**. MXQ 는 고정 shape 만 받는다."""
    import onnx
    from onnx.tools import update_model_dims
    m = onnx.load(onnx_path)
    gi, go = m.graph.input[0], m.graph.output[0]
    in_name, out_name = gi.name, go.name
    out_rank = len(go.type.tensor_type.shape.dim)
    m = update_model_dims.update_inputs_outputs_dims(
        m, {in_name: [batch, 3, size, size]},
        {out_name: [batch] + ["?"] * (out_rank - 1)})
    onnx.save(m, out_path)
    def shp(v):
        return [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
    m2 = onnx.load(out_path)
    print(f"[fix_batch] in {shp(m2.graph.input[0])}  out {shp(m2.graph.output[0])} -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out", default="wave_npu/cache/models")
    ap.add_argument("--schemes", default="single,global4")
    ap.add_argument("--calib-num", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--device-ids", default="1,3,4,5", help="cls calib 생성용 NPU")
    ap.add_argument("--target-device", default=None)
    ap.add_argument("--onnx", default=None, help="ONNX 를 직접 지정(HF 다운로드 건너뜀)")
    ap.add_argument("--suffix", default="", help="산출 mxq 이름 뒤에 붙일 꼬리표")
    ap.add_argument("--calib-cfg", default="pe", choices=["pe", "default", "minmax"],
                    help="pe=PE 프리셋(percentile 0.9999) / default=컴파일러 기본 / minmax")
    ap.add_argument("--optq", action="store_true", help="OPTQ 양자화 튜닝(1.2.0 이상 권장)")
    ap.add_argument("--sws", action="store_true", help="SearchWeightScale 튜닝")
    ap.add_argument("--a16", default="", help="activation 16bit 로 올릴 op 이름(쉼표)")
    ap.add_argument("--w16", default="", help="weight 16bit 로 올릴 op 이름(쉼표)")
    ap.add_argument("--calib-list", default=None,
                    help="미리 만든 npy_files.txt 재사용(컨테이너에서 NPU/영상 접근 없이 컴파일)")
    a = ap.parse_args()

    spec = MODELS[a.model]
    os.makedirs(a.out, exist_ok=True)
    onnx_path = a.onnx or os.path.join(a.out, spec["file"])
    if not os.path.exists(onnx_path):
        from huggingface_hub import hf_hub_download
        import shutil
        p = hf_hub_download(repo_id=spec["repo"], filename=spec["file"],
                            token=os.environ.get("HF_TOKEN"))
        shutil.copy2(p, onnx_path)
    print(f"[onnx] {onnx_path}  ({os.path.getsize(onnx_path) / 1e6:.1f} MB)")

    fixed = onnx_path if spec.get("prefixed") else fix_batch(
        onnx_path, onnx_path.replace(".onnx", "_b1.onnx"), spec["size"])

    if spec["kind"] == "window" and not a.calib_list:
        calib = build_calib_window(a.out, a.calib_num, spec["size"])
    elif a.calib_list:
        calib = a.calib_list
        n = sum(1 for _ in open(calib))
        print(f"[calib] 재사용 {n}장 -> {calib}")
    elif spec["kind"] == "detect":
        calib = build_calib_det(a.out, a.calib_num, spec["size"])
    else:
        calib = build_calib_cls(a.out, a.calib_num, spec["size"], a.device_ids)

    from qbcompiler import CalibrationConfig, mxq_compile
    from pe_npu.target_device import resolve_target_device
    # calib 설정은 모델마다 맞는 게 다르다 — PE 프리셋(상위 0.01% 클리핑)이 항상 옳지는 않다.
    if a.calib_cfg == "pe":
        cc = CalibrationConfig(method=1, output=1, mode=1,
                               max_percentile=CalibrationConfig.MaxPercentile(
                                   percentile=0.9999, topk_ratio=0.01))
    elif a.calib_cfg == "minmax":
        cc = CalibrationConfig(method=0, output=0, mode=1)
    else:
        cc = None
    print(f"[calib-cfg] {a.calib_cfg}")
    # ★ CLIP-EBC 머리 보정: logits = logit_scale(~100) × cos유사도 라서, L2정규화·최종
    # MatMul 의 작은 양자화 오차가 100배로 증폭된다. 실측상 bin0("사람 없음") logit 이
    # 평균 -1.55 내려가 softmax 질량이 상위 bin 으로 새고 인원이 +60~74% 과다 계수됐다.
    # 해당 op 들만 비트를 올려 막는다(PE 의 --qk16 과 같은 처방).
    a16 = [x.strip() for x in a.a16.split(",") if x.strip()]
    w16 = [x.strip() for x in a.w16.split(",") if x.strip()]
    bit_config = None
    if a16 or w16:
        from qbcompiler import BitConfig
        bit_config = BitConfig(layer_overrides=BitConfig.LayerOverrides(
            activation_16bits=sorted(a16), weight_16bits=sorted(w16)))
        print(f"[bit] activation16={a16}  weight16={w16}")

    common = dict(model=fixed, backend="onnx",
                  target_device=resolve_target_device(a.target_device),
                  device=a.device, calib_data_path=calib)
    if cc is not None:
        common["calibration_config"] = cc
    if bit_config is not None:
        common["bit_config"] = bit_config
    # 양자화 튜닝 — qbcompiler 1.1.2 에선 구현 버그로 오히려 나빠지고 1.2.0 에서 개선된다
    # (reports/performance/pe/NPU_pe_quant_tuning_compiler_version.md). 1.2 컨테이너에서 쓸 것.
    if a.optq:
        from qbcompiler import OptqConfig
        common["optq_config"] = OptqConfig(apply=True, attributes=OptqConfig.Attributes(
            actOrder=True, blockSize=128, percDamp=0.01))
    if a.sws:
        from qbcompiler import SearchWeightScaleConfig
        T = SearchWeightScaleConfig.Transformer
        common["search_weight_scale_config"] = SearchWeightScaleConfig(
            apply=True, transformer=T(query=True, key=True, value=True, out=True, ffn=True))
    if a.optq or a.sws:
        print(f"[튜닝] optq={a.optq} sws={a.sws}")
    # 검출기는 YOLO 계열이지만 출력 채널 배치가 달라 decode 를 포함하지 않는다(후처리는 호스트).
    stem = os.path.splitext(spec["file"])[0]
    for s in [x.strip() for x in a.schemes.split(",") if x.strip()]:
        save = os.path.join(a.out, f"{stem}_{s}{a.suffix}.mxq")
        t0 = time.perf_counter()
        mxq_compile(**common, inference_scheme=s, save_path=save)
        print(f"[compile:{s}] OK {time.perf_counter() - t0:.0f}s -> {save} "
              f"({os.path.getsize(save) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
