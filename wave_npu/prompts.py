"""프롬프트 풀의 factorial 구조 파싱.

풀(16,125개)은 완전한 3축 조합이다:
  장면 seg0 (25)  ×  인원/상황 seg1 (15)  ×  이벤트 문구 seg2 (클래스별 22/8/6/6)
  (+ normal 에만 seg2 없는 2문장형 375개)

따라서 "어떤 프롬프트를 쓸까"는 16k 부분집합 탐색이 아니라 **세 축 위의 선택**으로
다루는 편이 탐색도 빠르고 과적합도 훨씬 덜하다.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass

import numpy as np


def _segs(p: str):
    return [x.strip() for x in p.strip().split(".") if x.strip()]


@dataclass
class PromptSpace:
    cls: np.ndarray        # (P,) 0..3
    scene: np.ndarray      # (P,) 장면 인덱스
    occ: np.ndarray        # (P,) 인원/상황 인덱스
    phrase: np.ndarray     # (P,) 이벤트 문구 인덱스 (클래스 내), 없으면 -1
    scenes: list
    occs: list
    phrases: dict          # {cls: [문구, ...]}
    prompts: list
    extra: np.ndarray = None    # (P,) bool — 텍스트 없이 붙인 외부 임베딩(factorial 격자 밖)

    def __post_init__(self):
        if self.extra is None:
            self.extra = np.zeros(len(self.cls), bool)

    @property
    def extra_idx(self) -> np.ndarray:
        return np.where(self.extra)[0]

    def mask(self, scenes=None, occs=None, phrases=None, extra=None) -> np.ndarray:
        """선택된 축 값들로 프롬프트 마스크. None 이면 전체 허용.

        phrases: {cls: set(idx)}
        extra  : 외부 임베딩 중 켤 것들의 **전역 인덱스** 집합. None 이면 전부 켬.
                 외부 임베딩은 factorial 격자(장면·인원·문구) 밖이라 별도 축으로 다룬다.
        """
        m = np.ones(len(self.cls), bool)
        grid = ~self.extra
        if scenes is not None:
            m &= self.extra | np.isin(self.scene, list(scenes))
        if occs is not None:
            m &= self.extra | np.isin(self.occ, list(occs))
        if phrases:
            for c, keep in phrases.items():
                sel = grid & (self.cls == c)
                m &= ~sel | np.isin(self.phrase, list(keep) + [-1])
        if extra is not None:
            keep_e = np.zeros(len(self.cls), bool)
            if len(extra):
                keep_e[list(extra)] = True
            m &= grid | keep_e
        return m


def build(csv_path: str, extra_prompts=None, extra_cls=None) -> PromptSpace:
    """CSV 의 factorial 프롬프트 + (선택) 외부 임베딩 항목을 하나의 공간으로 묶는다.

    extra_prompts/extra_cls 를 주면 그만큼 뒤에 덧붙이고 `extra` 플래그를 세운다
    (text_feats.npz 의 순서와 반드시 일치해야 한다 — CSV 먼저, 외부가 뒤).
    """
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    prompts = [r["prompt"].strip() for r in rows]
    cls = np.asarray([int(r["class"]) for r in rows], np.int32)
    n_grid = len(prompts)
    if extra_prompts:
        prompts = prompts + list(extra_prompts)
        cls = np.concatenate([cls, np.asarray(extra_cls, np.int32)])
    seg = [_segs(p) for p in prompts[:n_grid]]

    scenes = sorted({s[0] for s in seg})
    occs = sorted({s[1] for s in seg if len(s) > 1})
    ph = {}
    for c in np.unique(cls[:n_grid]):
        ph[int(c)] = sorted({s[2] for s, k in zip(seg, cls[:n_grid]) if k == c and len(s) > 2})

    si = {v: i for i, v in enumerate(scenes)}
    oi = {v: i for i, v in enumerate(occs)}
    pi = {c: {v: i for i, v in enumerate(v_)} for c, v_ in ph.items()}

    scene = np.asarray([si[s[0]] for s in seg], np.int32)
    occ = np.asarray([oi[s[1]] if len(s) > 1 else -1 for s in seg], np.int32)
    phrase = np.asarray([pi[int(c)][s[2]] if len(s) > 2 else -1
                         for s, c in zip(seg, cls[:n_grid])], np.int32)
    n_extra = len(prompts) - n_grid
    if n_extra:                                   # 외부 항목은 격자 좌표가 없다
        pad = np.full(n_extra, -1, np.int32)
        scene, occ, phrase = (np.concatenate([x, pad]) for x in (scene, occ, phrase))
    extra = np.zeros(len(prompts), bool)
    extra[n_grid:] = True
    return PromptSpace(cls, scene, occ, phrase, scenes, occs, ph, prompts, extra)
