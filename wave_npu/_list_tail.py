"""CLIP-EBC trunk 의 mblt 그래프에서 머리(헤드) 쪽 op 이름을 뽑는다 — 16bit override 대상 선정용."""
import os
import sys

from qbcompiler import mblt_compile
from qbcompiler.model_dict.serialize import load_mblt_model

onnx_path = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
mp = "/tmp/_ebc_trunk.mblt"
if not os.path.exists(mp):
    mblt_compile(model=onnx_path, mblt_save_path=mp, backend="onnx")
print(f"[mblt] {mp}  {os.path.getsize(mp)/1e6:.1f} MB")
md, _ = load_mblt_model(mp)
for sg in md.subgraphs:
    ops = list(sg.operators)
    print(f"subgraph ops={len(ops)}  — 마지막 {n}개")
    for o in ops[-n:]:
        lt = str(getattr(o, "layertype", "")).split(".")[-1]
        print(f"  {lt:22s} {getattr(o, 'name', '')}")
