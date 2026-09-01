"""색인 빌드 — 임베딩(캐시) + FAISS 2단(leaf/detail) + n-gram BM25."""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Callable

import faiss
import numpy as np
from openai import OpenAI

from ..config import Profile, Settings
from ..retrieve.tokenizer import ngram_tokenize
from . import heading_detector, hierarchy, note_parser, pdf_loader
from .hierarchy import LeafItem

Progress = Callable[[str, float], None]


def _noop(msg: str, frac: float) -> None:  # pragma: no cover
    pass


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.client = OpenAI()
        self.cache_dir = settings.embed_cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, text: str) -> str:
        raw = f"{self.s.embedding_model}|{self.s.embedding_dim}|{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def embed(self, texts: list[str], progress: Progress = _noop) -> np.ndarray:
        out: list[np.ndarray | None] = [None] * len(texts)
        todo: list[int] = []
        for i, t in enumerate(texts):
            f = self.cache_dir / f"{self._key(t)}.npy"
            if f.exists():
                out[i] = np.load(f)
            else:
                todo.append(i)

        bs = self.s.embed_batch_size
        for b0 in range(0, len(todo), bs):
            batch_idx = todo[b0 : b0 + bs]
            batch = [texts[i] for i in batch_idx]
            vecs = self._call(batch)
            for i, v in zip(batch_idx, vecs):
                np.save(self.cache_dir / f"{self._key(texts[i])}.npy", v)
                out[i] = v
            progress(f"임베딩 {min(b0 + bs, len(todo))}/{len(todo)}", (b0 + bs) / max(1, len(todo)))

        arr = np.vstack([o for o in out if o is not None]).astype("float32")
        faiss.normalize_L2(arr)
        return arr

    def _call(self, batch: list[str], retries: int = 3) -> list[np.ndarray]:
        last: Exception | None = None
        for attempt in range(retries):
            try:
                r = self.client.embeddings.create(model=self.s.embedding_model, input=batch)
                return [np.array(d.embedding, dtype="float32") for d in r.data]
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2**attempt)
        raise RuntimeError(f"임베딩 실패: {last}")


def build(
    pdf_path: str | Path,
    settings: Settings,
    profile: Profile,
    progress: Progress = _noop,
) -> dict:
    t0 = time.time()
    progress("PDF 로딩", 0.02)
    pages = pdf_loader.load_pages(pdf_path)

    progress("인쇄 페이지번호 매핑", 0.10)
    page_map = pdf_loader.build_page_map(pages, profile.page_offset)

    progress("헤딩 검출 (폰트 기반)", 0.15)
    cands, rejected = heading_detector.detect(pages, profile)
    headings, dup_dropped = heading_detector.dedupe(cands)
    mono_warn = heading_detector.monotonic_warnings(headings)

    progress("계층 복원 + 표 라벨 추출", 0.25)
    items = hierarchy.build_items(pages, headings, profile, page_map)

    progress("동의어 자동 추출", 0.32)
    auto_syn = note_parser.extract_synonyms(
        [s for it in items for s in it.notes],
        [it.item_title for it in items],
    )

    # ── 인덱스 A: leaf 요약 (장 라우팅용)
    progress("임베딩 (leaf)", 0.35)
    emb = Embedder(settings)
    leaf_texts = [it.embed_text() for it in items]
    leaf_vecs = emb.embed(leaf_texts, progress)

    # ── 인덱스 B: 상세 청크 (근거 추출용)
    chunks: list[dict] = []
    for i, it in enumerate(items):
        for c in hierarchy.detail_chunks(it):
            chunks.append({"item_idx": i, "item_no": it.item_no, **c})
    progress("임베딩 (상세 청크)", 0.60)
    chunk_vecs = emb.embed([c["text"] for c in chunks], progress)

    progress("FAISS 인덱스 빌드", 0.88)
    dim = leaf_vecs.shape[1]
    leaf_index = faiss.IndexFlatIP(dim)
    leaf_index.add(leaf_vecs)
    detail_index = faiss.IndexFlatIP(dim)
    detail_index.add(chunk_vecs)

    progress("BM25 빌드 (문자 n-gram)", 0.93)
    from rank_bm25 import BM25Okapi

    bm25_corpus = [
        ngram_tokenize(
            " ".join(
                [it.item_no, it.item_title, it.section_title, it.chapter]
                + it.table_labels[:30]
                + it.specs[:15]
                + it.notes[:6]
            ),
            settings.bm25_ngrams,
        )
        for it in items
    ]
    bm25 = BM25Okapi(bm25_corpus)

    progress("저장", 0.97)
    out = settings.doc_index_dir(profile.doc_id)
    faiss.write_index(leaf_index, str(out / "leaf.faiss"))
    faiss.write_index(detail_index, str(out / "detail.faiss"))
    with open(out / "items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(out / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    (out / "pagemap.json").write_text(
        json.dumps(page_map, ensure_ascii=False), encoding="utf-8"
    )
    (out / "auto_synonyms.json").write_text(
        json.dumps(auto_syn, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manifest = {
        "doc_id": profile.doc_id,
        "title": profile.title,
        "pdf_path": str(pdf_path),
        "pdf_sha256": pdf_loader.sha256_of(pdf_path),
        "pages": len(pages),
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "embedding_dim": dim,
        "leaf_count": len(items),
        "chunk_count": len(chunks),
        "auto_synonym_count": len(auto_syn),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "report": {
            "heading_candidates": len(cands),
            "heading_rejected_font_or_title": len(rejected),
            "duplicates_resolved": dup_dropped,
            "monotonic_warnings": len(mono_warn),
            "chapters": {
                str(ch): sum(1 for it in items if it.chapter_no == ch)
                for ch in sorted({it.chapter_no for it in items})
            },
            "reference_items": sum(1 for it in items if it.is_reference),
            "advisory_items": sum(1 for it in items if it.is_advisory),
            "items_without_notes": sum(1 for it in items if not it.notes),
            "items_without_labels": sum(1 for it in items if not it.table_labels),
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    progress("완료", 1.0)
    return manifest
