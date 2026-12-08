# ft_build_archive — 운영 Qwen3-VL-2B 학습본 MXQ 의 계보

2026-12-01 정리. GPU 서버(호스트 `a6000`, RTX PRO 6000 Blackwell SE ×2)의 작업 사본
`/home/pia/seoik/AX_NPU` 에서 운영 빌드에 쓰인 것만 이 폴더로 옮겼다. 나머지(실험 mblt1~6,
calib2~10, pipe_*, mblt_try 등)는 원본 사본과 함께 삭제 대상.

## 계보 (sha256 로 확인)

```
HF PIA-SPACE/AX_NPU_VL3_2B  rev 7d4f693fc01902bb21856eb7018fe828249fa9a7 (2026-10-01 07:54 UTC 다운로드)
  └ ckpt/ft-qwen3vl-2b/                 원본 그대로 (.cache/huggingface 에 리비전 기록)
      model.safetensors  sha256 cef2e9acbfe5f0912f5a02f8bf100421e8ad61543c27767842e1522ecf622a34
  └ ckpt/ft-normalized/                 export 입력. 가중치 동일(같은 sha256),
                                         config.json 을 표준 transformers 형식으로 정규화
                                         (unsloth 표기 제거, tie_word_embeddings·rope_scaling 등)
                                         + 스톡 Qwen3-VL-2B 의 tokenizer/processor 파일 보충
  ↓ ① export_mblt.py (export 크기 224, 동적축 → 256×192 런타임 가능)
ft_build/mblt7/          vision.mblt + decoder.mblt, export-info.json(meta.checkpoint=/dv/ft-normalized)
  ↓ ② make_calib.py
ft_build/calib_final/    vision.json / decoder.json + npy 활성값
  ↓ ③ compile_mxq.py (qbcompiler 1.3.4+pia.capacity3, 벤더 레시피)
ft_build/mxq_v16/vision/model.mxq        434,963,448 B  sha256 819dd9f1ad500b57c4e809056aa90be4e7f64293f6bcd3541fe7824976c5823d  ← 운영
ft_build/mxq_final/decoder-b32/model.mxq 925,962,130 B  sha256 17215a7d8cdfb31b5c32f10ff4013e5715250547b8f1e2b4c4b6ced137357951  ← 운영
ft_build/mxq_final/vision/model.mxq      434,943,486 B  sha256 88464ffd… (운영 아님 — 아래 참고)
  ↓ ④ pack_model_dir.py (벤더 config + embed_tokens SpinR1 회전)
NPU 서버 download/vendor/model-ft2/       vision.mxq / decoder.mxq  (위 운영 sha256 과 동일)
HF PIA-SPACE/AX_NPU_VL3_2B_mxq  ft/model/  commit e789597f (2026-10-01 14:08 UTC "add ft") — 동일 sha256
실증(DTRO 24h, 2026-10-12~13)·운영 동일세팅 평가(2026-10-14)에서 사용
```

## 양자화 구성 (resolved-config.json 기준)

| | weight | activation | 기타 |
|---|---|---|---|
| vision (mxq_v16) | 전부 8bit | Q·K·V 8 / output·FFN 16, 혼합정밀 ratio16Bit 0.45 | 출력단 4개 활성 16bit, hessianQuant on, HeadOutChRotation |
| decoder-b32 (mxq_final) | Q·K·O·FFN 4 / V·router 8 (= 벤더 W4V8) | Q·K·V 8 / output·FFN 16 | hessianQuant off, SpinR1·SpinR2, batch32, global8 |

벤더 `customer-capacity-repro/build/*/resolved-config.json` 과 항목별 대조 시 차이는
캘리브 경로와 (vision) 16bit 레이어 이름뿐이다.

## 왜 vision 은 mxq_v16 인가

`mxq_final/vision` 은 벤더 config 의 `activation16Bits` 를 **벤더 그래프 레이어 이름** 그대로
썼다. 우리 export 그래프에는 그 이름이 없어 지정이 조용히 무시되고 출력단이 8bit 로 떨어진다.
`mxq_v16` 은 그 4개를 **우리 그래프 이름**(`add/reshape_49|99|149/.../conv2d`,
`model_merger_fc2_conv_channel_last`)으로 바꿔 다시 컴파일한 것이다.
(현재 `qwen3vl_recompile/compile_mxq.py` 는 출력 이름을 자동으로 읽어 교체한다.)

## 작업 경위 (추정 — 기록 없음, 파일 메타데이터로 재구성)

- GPU 서버 작업 사본은 git HEAD `c2ec617`(2026-09-24) 에서 멈춘 클론이다. 컴파일 스크립트
  (`qwen3vl_recompile/`)는 커밋되지 않은 상태로 그 위에서 작성됐다.
- 컴파일은 docker(`mblt_vlm_repro:compile`) 안에서 root 로 돌아 산출물이 root 소유다.
- build-info.json 의 GPU 가 이 서버 GPU 와 같고, NPU 서버 `model-ft2` 의 mtime 이 빌드 시각과
  같다(11:22 / 11:52) → GPU 서버에서 빌드 후 mtime 보존 복사(scp -p / rsync)로 NPU 서버에 옮기고,
  검증(④)·HF 업로드(14:07 UTC)는 NPU 서버에서 한 것으로 본다.
- 정리된 최종 스크립트(`pack_model_dir.py`, `compare_vision_mxq.py`, `dump_logits.py`)는 NPU 서버
  레포에만 있다. GPU 서버 사본의 `run_all.sh` ④단계(단순 복사)는 구버전이라 쓰면 안 된다.
- mblt1~6 / calib2~10 / mxq_var 등 실험의 의도는 기록이 없다. 실험 스크립트는
  `qwen3vl_recompile_experiments/` 에 보관.

## 세션 기록으로 확인한 경위 (2026-12-02 추가)

GPU 서버(`a6000`)의 Claude 세션 기록을 전수 조사한 결과:

- **2026-10-14 15:28** `/home/pia/seoik` 세션(`d13a04cd`): NPU 서버 `gpuadmin@10.111.30.84` 에 SSH 접속,
  push 안 된 작업이 남아 있어 **NPU 서버 AX_NPU 전체를 `seoik/NPU_서버_백업/` 으로 rsync** → 이 백업 폴더의 기원.
  같은 세션의 디스크 조사에서 `seoik/AX_NPU` 실험 빌드(`ft_build/mblt*`, `pipe_*`, `mblt_try`, 약 85G)를 정리 후보로 분류.
  (당시 "최종본 mxq_final" 로 봤으나 운영 vision 은 mxq_v16 — 위 계보가 정정본)
- **2026-09-29 ~ 10-01 컴파일 작업 자체의 대화 기록은 GPU 서버에 없다.** NPU 서버의 Claude 가 SSH 로 이 서버 docker 를
  돌린 것이라 기록은 NPU 서버 `~/.claude/projects/` 에 있었을 것이며, 2026-12 기준 그 서버는 접속 불가.
  → mblt1~6 / calib2~10 / mxq_var 실험의 의도는 **복구 불가**. 남은 근거는 이 폴더의 config·build-info·export-info 와
  `qwen3vl_recompile_experiments/` 스크립트, 그리고 `reports/NPU_qwen3vl_mblt_export.md` 다.
- 2026-12-01 정리: `seoik/AX_NPU` 에서 운영 빌드 원천만 이 폴더로 **이동**(sha256 재검증 완료), 나머지는 백업 쪽에
  동일본이 있거나 실험 중간산출물로 확인 후 삭제 대상.

## 재컴파일하려면

docker 에서 `/out` 을 이 폴더의 `ft_build/` 로 마운트하면 calib json 의 상대 경로가 그대로 맞는다.
체크포인트는 `ckpt/ft-normalized` 를 쓴다(원본 config 로는 export 가 안 될 수 있음 — 미검증).

## 미검증

- 우리 mblt + 우리 calib 로 처음부터 재실행해 같은 mxq 가 나오는지(바이트 동일은 벤더도 보장 안 함).
- HF `PIA-SPACE/AX_NPU_VL3_2B` 는 2026-12-01 현재 PIA-SPACE-LAB 토큰으로 404 — 업로드 계정으로 존재 확인 필요.
