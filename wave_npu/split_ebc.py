"""CLIP-EBC ONNX 를 **마지막 Softmax 직전에서 자른다** — NPU 컴파일이 막히는 지점 회피.

qbcompiler 는 그래프를 NHWC 로 다루는데, 이 모델의 마지막 노드가
`Softmax(axis=1)`(= NCHW 채널축, 개수 bin 분류)이라
`RuntimeError: Not implemented dataformat(NHWC), axis(1) for Softmax` 로 컴파일이 실패한다.
attn 내부 Softmax 12개는 axis=-1 이라 문제가 없고, 걸리는 건 **맨 끝 1개**다.

잘라낸 꼬리는 픽셀마다 `softmax(logits) · bins` 를 더하는 게 전부라 numpy 로 두면 된다
(bin 5개짜리 가중합, 비용 무시 가능). PE 의 attn_pool hybrid 와 같은 분할 방식이다.

  NPU  : input(1,3,224,224) → ViT trunk + 디코더 → 특징맵(1,768,28,28)
  CPU  : projection(1×1) → L2정규화 → ×logit_scale → MatMul(512×5) → softmax → Σ bins

자른 뒤에도 두 가지가 더 걸린다.
  · 동적 shape 배관 → onnxsim 상수 폴딩(노드 2456 → 567).
  · 디코더 앞 2× 업샘플 `Resize(linear, half_pixel)` → `16bit bilinear resize does not support
    Aries2/aries-rb`. 1.1.2·1.2.0 둘 다 같고, 특징맵 업샘플이라 폴딩으로 없앨 수 없다.
    → **수학적으로 동일한 ConvTranspose 로 치환**한다(아래 `replace_resize`).
      가장자리 복제 패딩(14→16) → depthwise ConvTranspose(k4/s2/p1, 양선형 커널) → crop[2:30]
      = 원본 Resize 와 **최대오차 1.2e-07**(float32 반올림 수준). 여기서 자르지 않는 이유는
      뒤따르는 디코더가 768×768 3×3 conv 두 개(8.3 GMAC)라 CPU 로 넘기면 NPU 이식 의미가 없어서다.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

# 자르는 지점 = 디코더 마지막 ReLU. 여기서부터 뒤(projection → L2정규화 → MatMul → softmax)는
# CPU 가 맡는다. **이 경로를 NPU 에 두면 안 되는 이유**(실측):
#   logits = logit_scale(≈100) × 코사인유사도 라서 L2정규화·최종 MatMul 의 작은 양자화 오차가
#   100배로 증폭된다. W8A16 로 컴파일하면 bin0("사람 없음") logit 이 평균 -1.55 내려가고,
#   셀 784개에 걸쳐 softmax 질량이 상위 bin 으로 새 **인원이 +60~74% 과다 계수**된다.
#   calib 96→342장 증량은 무효(+59.7%→+73.5%), `layer_overrides` 는 이름이 안 맞아 무시됐다.
# 잘라낸 꼬리는 1×1 conv 1개가 전부라 전체 연산의 0.8%(0.3/38 GMAC) 뿐이다.
CUT = "/image_decoder/image_decoder.0/relu_1/Relu_output_0"


def replace_resize(model):
    """`Resize(linear, scale 2)` → 가장자리복제 + depthwise Conv 4갈래 + DepthToSpace (동일 연산).

    컴파일러가 받는 형태를 작은 모델로 먼저 확인했다:
      · ConvTranspose group=C   → **거부**(`input channel parsing Error for conv`)
      · ConvTranspose group=1   → 통과하지만 768×768 dense 라 2.4 GMAC·37 MB 낭비
      · Conv group=C + DepthToSpace → 통과, 비용 무시 가능  ← 이걸 쓴다
      · Resize nearest          → 거부

    ★ grouped ConvTranspose 는 **에러 없이 그래프가 그 지점에서 잘린다** — 컴파일은 성공
    로그를 찍고 mxq 도 나오지만 실제 출력이 업샘플 직전 텐서다. 그래서 `verify_mxq` 로
    산출물의 출력 shape 를 반드시 확인할 것.

    유도(half_pixel, scale 2): 출력 j 는 원좌표 x = j/2 - 0.25 에서의 선형보간이다.
    가장자리를 한 줄씩 복제해 q(L+2) 를 만들면 짝/홀 출력이 각각 q 위에서
    [0.25, 0.75] / [0.75, 0.25] 의 3-tap 커널이 되고, 네 조합(행×열)을 depthwise 로 뽑아
    DepthToSpace(CRD) 로 2×2 블록에 끼워 넣으면 원본과 일치한다(최대오차 2.4e-07).
    """
    from onnx import helper, numpy_helper

    g = model.graph
    vi = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.value_info}
    tgt = [(i, n) for i, n in enumerate(g.node) if n.op_type == "Resize"]
    done = 0
    for i, n in reversed(tgt):
        src, dst = n.input[0], n.output[0]
        shp = vi.get(src)
        if not shp or len(shp) != 4:
            continue
        C = shp[1]
        pre = f"{dst}__up"
        r0 = np.array([.25, .75, 0.], np.float32)
        r1 = np.array([0., .75, .25], np.float32)
        W = np.zeros((4 * C, 1, 3, 3), np.float32)
        for c in range(C):
            for j, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                W[c * 4 + j, 0] = np.outer(r0 if a == 0 else r1, r0 if b == 0 else r1)
        g.initializer.extend([
            numpy_helper.from_array(W, pre + "_w"),
            numpy_helper.from_array(np.array([0], np.int64), pre + "_z"),
            numpy_helper.from_array(np.array([1], np.int64), pre + "_one"),
            numpy_helper.from_array(np.array([-1], np.int64), pre + "_m1"),
            numpy_helper.from_array(np.array([1 << 30], np.int64), pre + "_big"),
            numpy_helper.from_array(np.array([2], np.int64), pre + "_ax2"),
            numpy_helper.from_array(np.array([3], np.int64), pre + "_ax3"),
        ])
        new = [
            helper.make_node("Slice", [src, pre + "_z", pre + "_one", pre + "_ax2"], [pre + "_t"]),
            helper.make_node("Slice", [src, pre + "_m1", pre + "_big", pre + "_ax2"], [pre + "_b"]),
            helper.make_node("Concat", [pre + "_t", src, pre + "_b"], [pre + "_ph"], axis=2),
            helper.make_node("Slice", [pre + "_ph", pre + "_z", pre + "_one", pre + "_ax3"], [pre + "_l"]),
            helper.make_node("Slice", [pre + "_ph", pre + "_m1", pre + "_big", pre + "_ax3"], [pre + "_r"]),
            helper.make_node("Concat", [pre + "_l", pre + "_ph", pre + "_r"], [pre + "_q"], axis=3),
            helper.make_node("Conv", [pre + "_q", pre + "_w"], [pre + "_u"],
                             group=C, kernel_shape=[3, 3], strides=[1, 1], pads=[0, 0, 0, 0]),
            helper.make_node("DepthToSpace", [pre + "_u"], [dst], blocksize=2, mode="CRD"),
        ]
        del g.node[i]
        for k, nn in enumerate(new):
            g.node.insert(i + k, nn)
        done += 1
    return model, done


def verify_mxq(mxq_path, onnx_path, tail_path, device_id=1, n=8):
    """컴파일 산출물이 **그래프 전체**를 담고 있는지 + fp32 와 얼마나 맞는지 확인.

    grouped ConvTranspose 때처럼 컴파일러가 조용히 그래프를 자르면 로그는 성공인데
    출력 shape 만 다르다 — 그래서 shape 부터 본다.
    """
    import onnx
    import onnxruntime as ort
    import qbruntime

    rng = np.random.RandomState(0)
    x = ((rng.rand(n, 3, 224, 224).astype(np.float32)
          - np.array([.485, .456, .406], np.float32).reshape(1, 3, 1, 1))
         / np.array([.229, .224, .225], np.float32).reshape(1, 3, 1, 1)).astype(np.float32)
    so = ort.SessionOptions(); so.intra_op_num_threads = 16
    ref = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    r = ref.run(None, {ref.get_inputs()[0].name: x})[0]

    acc = qbruntime.Accelerator(device_id)
    m = qbruntime.Model(mxq_path); m.launch(acc)

    outs = []
    for i in range(n):
        o = m.infer(np.ascontiguousarray(x[i].transpose(1, 2, 0)))
        outs.append(np.asarray(o[0] if isinstance(o, (list, tuple)) else o))
    m.dispose()
    lg = np.stack(outs)
    # 기준 onnx 는 **꼬리까지 포함한 원본**이라 출력이 밀도맵 (1,h,w),
    # MXQ 는 **trunk** 라 bin logits (nbins,h,w) 다 — shape 는 이 규약으로 대조한다.
    ts = ort.InferenceSession(tail_path, so, providers=["CPUExecutionProvider"])
    want = tuple(d.dim_value for d in
                 onnx.load(tail_path, load_external_data=False).graph.input[0]
                 .type.tensor_type.shape.dim)[1:]
    ok = tuple(lg.shape[1:]) == want
    print(f"[검증] MXQ 출력 {tuple(lg.shape[1:])} / 기대 {want}",
          "— 일치" if ok else "— ★불일치(그래프가 잘렸다)")
    if not ok:
        return
    d = ts.run(None, {ts.get_inputs()[0].name: lg.astype(np.float32)})[0]   # NPU + CPU 꼬리
    cos = float(d.ravel() @ r.ravel() / (np.linalg.norm(d) * np.linalg.norm(r)))
    ds, rs = d.reshape(n, -1).sum(1), r.reshape(n, -1).sum(1)
    print(f"[검증] 밀도맵 cos {cos:.4f}   윈도우 인원합 fp32 {rs.sum():.3f} / NPU {ds.sum():.3f}"
          f"  ({100 * (ds.sum() / max(rs.sum(), 1e-9) - 1):+.2f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="wave_npu/cache/models/CLIP_EBC_nwpu_rmse_onnx_b1.onnx")
    ap.add_argument("--out", default="wave_npu/cache/models/CLIP_EBC_trunk_b1.onnx")
    ap.add_argument("--tail", default="wave_npu/cache/models/CLIP_EBC_tail.onnx",
                    help="CPU 가 맡을 꼬리(projection~밀도맵) onnx")
    ap.add_argument("--no-simplify", action="store_true")
    a = ap.parse_args()

    import onnx
    from onnx import numpy_helper

    m = onnx.load(a.src)

    # 꼬리는 원본 그래프에서 그대로 떼어낸다 — 손으로 다시 짜지 않으니 수식이 어긋날 일이 없다.
    onnx.utils.extract_model(a.src, a.tail, [CUT], [m.graph.output[0].name])
    tl = onnx.load(a.tail)
    print(f"[꼬리] 노드 {len(tl.graph.node)}개 → {a.tail} "
          f"({os.path.getsize(a.tail) / 1e6:.1f} MB)  입력 {CUT}")

    onnx.utils.extract_model(a.src, a.out, ["input"], [CUT])
    t = onnx.load(a.out)
    print(f"[분할] 노드 {len(m.graph.node)} → {len(t.graph.node)}  출력 {CUT}")

    if not a.no_simplify:
        import onnxsim
        t2, ok = onnxsim.simplify(t, overwrite_input_shapes={"input": [1, 3, 224, 224]})
        rs = sum(1 for n in t2.graph.node if n.op_type == "Resize")
        print(f"[폴딩] 노드 {len(t.graph.node)} → {len(t2.graph.node)}  "
              f"Resize {sum(1 for n in t.graph.node if n.op_type == 'Resize')} → {rs}"
              f"  (검증 {'통과' if ok else '실패'})")
        if rs:
            t2 = onnx.shape_inference.infer_shapes(t2)
            t2, k = replace_resize(t2)
            print(f"  [치환] Resize {k}개 → 가장자리복제 + depthwise Conv 4갈래 + DepthToSpace")
        onnx.save(t2, a.out)
    print(f"  [저장] {a.out}  ({os.path.getsize(a.out)/1e6:.1f} MB)")

    # 꼬리를 numpy 로 붙였을 때 원본과 같은지 대조
    try:
        import onnxruntime as ort
    except ImportError:
        print("  (onnxruntime 없음 — 수치 대조 생략)")
        return
    x = np.random.RandomState(0).rand(1, 3, 224, 224).astype(np.float32)
    # 실제 전처리 분포(ImageNet 정규화)에 가깝게 — 0~1 균등은 대조 민감도가 낮다
    x = ((x - np.array([.485, .456, .406], np.float32).reshape(1, 3, 1, 1))
         / np.array([.229, .224, .225], np.float32).reshape(1, 3, 1, 1)).astype(np.float32)
    ref = ort.InferenceSession(a.src, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    feat = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    ts = ort.InferenceSession(a.tail, providers=["CPUExecutionProvider"])
    got = ts.run(None, {ts.get_inputs()[0].name: feat})[0]
    print(f"[대조] 원본 {ref.shape} 합 {ref.sum():.4f} / 분할(trunk+꼬리) {got.shape} 합 {got.sum():.4f}"
          f"  최대오차 {np.abs(ref - got).max():.3e}")


if __name__ == "__main__":
    main()
