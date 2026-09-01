"""2단 검색 — STAGE 1 장 라우팅 → STAGE 2 정밀 검색.

669페이지를 평면 검색하면 헤멘다. 원인은 3가지고 각각 대응한다.
  1) 장 간 유사 공종 충돌 ("접지"는 2·3·4·5장에 모두 있다) → 장 라우팅
  2) 한 항목의 청크가 상위 독식 (4-97-x 절연스틱 19항목)   → MMR + 항목당 상한
  3) 비검색 대상 오염 (제1장 적용기준은 '규정'이지 항목이 아님) → is_reference 제외
"""
from __future__ import annotations

import json
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np

from ..config import Profile, Settings
from .normalizer import QueryPlan, SynonymDict
from .tokenizer import ngram_tokenize


@dataclass
class Candidate:
    item: dict
    score: float
    vec_rank: int | None = None
    bm25_rank: int | None = None
    chunks: list[dict] = field(default_factory=list)
    matched_labels: list[str] = field(default_factory=list)

    @property
    def item_no(self) -> str:
        return self.item["item_no"]


@dataclass
class SearchResult:
    plan: QueryPlan
    scope_chapters: list[int]
    candidates: list[Candidate]
    stage1_top: list[tuple[str, float]] = field(default_factory=list)


class Index:
    """디스크에 저장된 색인 로더."""

    def __init__(self, settings: Settings, profile: Profile) -> None:
        self.s = settings
        self.profile = profile
        d = settings.doc_index_dir(profile.doc_id)
        self.dir = d
        if not (d / "manifest.json").exists():
            raise FileNotFoundError(f"색인이 없습니다: {d}  (먼저 색인을 실행하세요)")
        self.manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        self.items: list[dict] = [
            json.loads(l) for l in (d / "items.jsonl").read_text(encoding="utf-8").splitlines() if l
        ]
        self.chunks: list[dict] = [
            json.loads(l) for l in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l
        ]
        self.leaf_index = faiss.read_index(str(d / "leaf.faiss"))
        self.detail_index = faiss.read_index(str(d / "detail.faiss"))
        with open(d / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.by_no = {it["item_no"]: it for it in self.items}
        self.synonyms = SynonymDict(d)

    # ── 임베딩 ──────────────────────────────────────────
    def embed_query(self, text: str) -> np.ndarray:
        from openai import OpenAI

        r = OpenAI().embeddings.create(model=self.s.embedding_model, input=[text])
        v = np.array([r.data[0].embedding], dtype="float32")
        faiss.normalize_L2(v)
        return v

    # ── STAGE 1 : 장 라우팅 ─────────────────────────────
    def route(
        self, plan: QueryPlan, qvec: np.ndarray, include_reference: bool
    ) -> tuple[list[int], list[tuple[str, float]], dict[str, float]]:
        s = self.s
        k = min(s.route_top_k, len(self.items))
        sims, idxs = self.leaf_index.search(qvec, k)
        vec_hits = [(int(i), float(v)) for i, v in zip(idxs[0], sims[0]) if i >= 0]

        bm_scores = self.bm25.get_scores(ngram_tokenize(plan.bm25_text(), s.bm25_ngrams))
        bm_order = np.argsort(-bm_scores)[: s.route_bm25_k]

        # RRF 융합
        rrf: dict[int, float] = {}
        for rank, (i, _) in enumerate(vec_hits):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rank)
        for rank, i in enumerate(bm_order):
            i = int(i)
            if bm_scores[i] <= 0:
                continue
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (60 + rank)

        vec_sim = {i: v for i, v in vec_hits}
        fused = sorted(rrf.items(), key=lambda t: -t[1])
        fused = [
            (i, sc)
            for i, sc in fused
            if include_reference or not self.items[i].get("is_reference")
        ]

        votes: Counter[int] = Counter()
        for i, sc in fused[: s.route_top_k]:
            votes[self.items[i]["chapter_no"]] += sc
        total = sum(votes.values()) or 1.0

        ranked = votes.most_common()
        scope: list[int] = []
        if ranked:
            top_ch, top_sc = ranked[0]
            if top_sc / total >= s.scope_confident_ratio:
                scope = [top_ch]
            else:
                acc = 0.0
                for ch, sc in ranked:
                    scope.append(ch)
                    acc += sc / total
                    if acc >= s.scope_coverage or len(scope) >= s.scope_max_chapters:
                        break
                if top_sc / total < 0.30:
                    scope = [ch for ch, _ in ranked[: s.scope_max_chapters]]

        # LLM이 추정한 장이 있으면 그것을 1순위 권위로 쓴다.
        # 비정형 현장 용어를 표준어로 번역하는 것은 LLM이 가장 잘하고,
        # 벡터 라우팅은 항목 수가 많은 장(3장 178, 4장 198)으로 쏠리는 편향이 있다.
        if plan.hint_chapters:
            merged = list(plan.hint_chapters)
            # 벡터 라우팅 1위 장은 LLM 추정과 달라도 반드시 남긴다.
            # (LLM이 '태양광→9장 신재생'으로 좁히면 5-44 태양광발전시스템설치를 놓친다)
            for ch in scope:
                if ch not in merged:
                    merged.append(ch)
            scope = merged[: s.scope_max_chapters + 1]

        top_preview = [(self.items[i]["item_no"], round(vec_sim.get(i, 0.0), 3)) for i, _ in fused[:10]]
        return scope, top_preview, {str(k2): round(v / total, 3) for k2, v in ranked}

    # ── STAGE 2 : 정밀 검색 ─────────────────────────────
    def search(
        self,
        plan: QueryPlan,
        include_reference: bool | None = None,
        force_chapters: list[int] | None = None,
    ) -> SearchResult:
        s = self.s
        include_reference = s.include_reference if include_reference is None else include_reference

        # 항목번호를 그대로 입력한 경우는 검색할 필요가 없다
        exact = _exact_item_no(plan.raw, self.by_no)
        if exact:
            it = self.by_no[exact]
            c = Candidate(item=it, score=1.0, chunks=[], matched_labels=[])
            return SearchResult(
                plan=plan, scope_chapters=[it["chapter_no"]], candidates=[c], stage1_top=[(exact, 1.0)]
            )

        qvec = self.embed_query(plan.search_text())

        if force_chapters:
            scope, top_preview = list(force_chapters), []
        else:
            scope, top_preview, _ = self.route(plan, qvec, include_reference)

        allowed_items = {
            i
            for i, it in enumerate(self.items)
            if (not scope or it["chapter_no"] in scope)
            and (include_reference or not it.get("is_reference"))
        }
        if len(allowed_items) < 4:  # 스코프 자동 확장 (재시도 1회)
            allowed_items = {
                i
                for i, it in enumerate(self.items)
                if include_reference or not it.get("is_reference")
            }
            scope = []

        # 상세 인덱스 전수 검색 후 스코프 필터 (2천 벡터 규모라 3ms 미만)
        n = min(len(self.chunks), max(s.detail_top_k * 12, 200))
        sims, idxs = self.detail_index.search(qvec, n)

        per_item: dict[int, list[tuple[float, dict]]] = {}
        for sim, ci in zip(sims[0], idxs[0]):
            if ci < 0:
                continue
            ch = self.chunks[int(ci)]
            ii = ch["item_idx"]
            if ii not in allowed_items:
                continue
            bucket = per_item.setdefault(ii, [])
            if len(bucket) < s.max_chunks_per_item:
                bucket.append((float(sim), ch))

        # 항목 점수 = 최고 청크 유사도 (+ leaf 유사도 보정)
        leaf_sims, leaf_idxs = self.leaf_index.search(qvec, min(len(self.items), 60))
        leaf_score = {int(i): float(v) for i, v in zip(leaf_idxs[0], leaf_sims[0])}

        scored: list[Candidate] = []
        for ii, bucket in per_item.items():
            best_chunk = max(sc for sc, _ in bucket)
            it = self.items[ii]
            combined = 0.65 * best_chunk + 0.35 * leaf_score.get(ii, best_chunk)
            labs = _matched_labels(plan, it)
            if labs:
                combined += 0.08  # 질의어가 표 라벨에 직접 걸림 (후렉시블 케이스)
            scored.append(
                Candidate(
                    item=it,
                    score=round(min(combined, 1.0), 4),
                    chunks=[c for _, c in sorted(bucket, key=lambda t: -t[0])],
                    matched_labels=labs,
                )
            )
        # leaf 인덱스에만 걸린 항목도 후보에 포함 (표 라벨 매칭용)
        for ii, sc in leaf_score.items():
            if ii in per_item or ii not in allowed_items:
                continue
            if sc < 0.25:
                continue
            it = self.items[ii]
            scored.append(
                Candidate(item=it, score=round(sc, 4), chunks=[], matched_labels=_matched_labels(plan, it))
            )

        scored.sort(key=lambda c: -c.score)
        kept = _mmr(scored, s.mmr_keep, s.mmr_lambda)
        return SearchResult(plan=plan, scope_chapters=scope, candidates=kept, stage1_top=top_preview)


_ITEM_NO_RE = re.compile(r"^\s*(\d{1,2}-\d{1,3}(?:-\d{1,3})?)\s*$")


def _exact_item_no(text: str, by_no: dict[str, dict]) -> str | None:
    m = _ITEM_NO_RE.match(text or "")
    if m and m.group(1) in by_no:
        return m.group(1)
    return None


def _matched_labels(plan: QueryPlan, item: dict) -> list[str]:
    """질의 용어가 표 라벨에 직접 걸렸는지 — 후렉시블 케이스 추적용.

    정제된 search_labels 만 본다. 원본 table_labels 를 쓰면 '단위'·'배전' 같은
    범용어가 걸려 아무 항목에나 가점이 붙는다(실측 확인).
    질의어가 라벨에 포함되는 방향만 인정한다(역방향은 짧은 라벨이 다 걸린다).
    """
    terms = [plan.raw] + plan.terms + plan.synonyms
    flat_terms = [t.replace(" ", "") for t in terms if len(t.replace(" ", "")) >= 3]
    labels = item.get("search_labels") or item.get("table_labels") or []
    hits: list[str] = []
    for lab in labels:
        lf = lab.replace(" ", "")
        if len(lf) < 3:
            continue
        for t in flat_terms:
            if t in lf or (len(lf) >= 4 and lf in t):
                hits.append(lab)
                break
    return list(dict.fromkeys(hits))[:6]


def _mmr(cands: list[Candidate], keep: int, lam: float) -> list[Candidate]:
    """같은 소분류/장이 상위를 독식하지 않도록 다양화."""
    if len(cands) <= keep:
        return cands
    picked: list[Candidate] = []
    pool = list(cands)
    while pool and len(picked) < keep:
        best_i, best_v = 0, -1e9
        for i, c in enumerate(pool):
            penalty = 0.0
            for p in picked:
                if p.item["chapter_no"] == c.item["chapter_no"]:
                    penalty = max(penalty, 0.25)
                if (p.item["chapter_no"], p.item["section_no"]) == (
                    c.item["chapter_no"],
                    c.item["section_no"],
                ):
                    penalty = max(penalty, 0.60)
            v = lam * c.score - (1 - lam) * penalty
            if v > best_v:
                best_i, best_v = i, v
        picked.append(pool.pop(best_i))
    return picked
