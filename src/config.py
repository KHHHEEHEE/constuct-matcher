"""환경변수 + 문서 프로파일 로딩. 모델명·경로·파라미터는 전부 여기서만 읽는다."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _s(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _i(key: str, default: int) -> int:
    try:
        return int(_s(key) or default)
    except ValueError:
        return default


def _f(key: str, default: float) -> float:
    try:
        return float(_s(key) or default)
    except ValueError:
        return default


def _b(key: str, default: bool) -> bool:
    v = _s(key).lower()
    return default if not v else v in ("1", "true", "yes", "y", "on")


@dataclass
class Profile:
    """문서 프로파일 (PRD §4.7)."""

    doc_id: str
    division: str
    title: str
    key_is_unique: bool
    chapters: dict[int, str]
    heading: dict
    note_markers: list[str]
    page_offset: int
    strip_spaces: bool
    exclude_chapters: list[int]
    exclude_pdf_pages: list[list[int]]
    reference_item_markers: list[str]

    @classmethod
    def load(cls, name: str) -> "Profile":
        path = ROOT / "config" / "profiles" / f"{name}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"프로파일 없음: {path}")
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            doc_id=d["doc_id"],
            division=d.get("division", ""),
            title=d.get("title", name),
            key_is_unique=bool(d.get("key_is_unique", True)),
            chapters={int(k): v for k, v in (d.get("chapters") or {}).items()},
            heading=d.get("heading") or {},
            note_markers=d.get("note_markers") or ["【해설】"],
            page_offset=int(d.get("page_offset", 0)),
            strip_spaces=bool(d.get("strip_spaces", False)),
            exclude_chapters=[int(x) for x in (d.get("exclude_chapters") or [])],
            exclude_pdf_pages=[list(x) for x in (d.get("exclude_pdf_pages") or [])],
            reference_item_markers=d.get("reference_item_markers") or ["참고품"],
        )

    def chapter_name(self, no: int) -> str:
        return self.chapters.get(no, f"제{no}장")


@dataclass
class Settings:
    # 모델
    llm_model: str = field(default_factory=lambda: _s("LLM_MODEL", "gpt-5.6-sol"))
    embedding_model: str = field(
        default_factory=lambda: _s("EMBEDDING_MODEL", "text-embedding-3-large")
    )
    embedding_dim: int = field(default_factory=lambda: _i("EMBEDDING_DIM", 3072))
    active_profile: str = field(default_factory=lambda: _s("ACTIVE_PROFILE", "elec2026"))

    # STAGE 1
    route_top_k: int = field(default_factory=lambda: _i("ROUTE_TOP_K", 40))
    route_bm25_k: int = field(default_factory=lambda: _i("ROUTE_BM25_K", 20))
    scope_coverage: float = field(default_factory=lambda: _f("SCOPE_COVERAGE", 0.85))
    scope_max_chapters: int = field(default_factory=lambda: _i("SCOPE_MAX_CHAPTERS", 3))
    scope_confident_ratio: float = field(
        default_factory=lambda: _f("SCOPE_CONFIDENT_RATIO", 0.65)
    )

    # STAGE 2
    detail_top_k: int = field(default_factory=lambda: _i("DETAIL_TOP_K", 24))
    max_chunks_per_item: int = field(default_factory=lambda: _i("MAX_CHUNKS_PER_ITEM", 2))
    mmr_keep: int = field(default_factory=lambda: _i("MMR_KEEP", 8))
    mmr_lambda: float = field(default_factory=lambda: _f("MMR_LAMBDA", 0.7))
    max_context_tokens: int = field(default_factory=lambda: _i("MAX_CONTEXT_TOKENS", 2500))
    max_tokens_per_item: int = field(default_factory=lambda: _i("MAX_TOKENS_PER_ITEM", 350))

    # BM25
    bm25_ngrams: tuple[int, ...] = field(
        default_factory=lambda: tuple(
            int(x) for x in (_s("BM25_NGRAMS", "2,3,4").split(",")) if x.strip()
        )
    )

    # 판정
    similarity_threshold: float = field(
        default_factory=lambda: _f("SIMILARITY_THRESHOLD", 0.60)
    )
    confidence_high: float = field(default_factory=lambda: _f("CONFIDENCE_HIGH", 0.78))
    llm_temperature: float = field(default_factory=lambda: _f("LLM_TEMPERATURE", 0.0))
    include_reference: bool = field(default_factory=lambda: _b("INCLUDE_REFERENCE", False))

    # 경로
    index_dir: Path = field(default_factory=lambda: ROOT / _s("INDEX_DIR", "./index").lstrip("./"))
    embed_cache_dir: Path = field(
        default_factory=lambda: ROOT / _s("EMBED_CACHE_DIR", "./embed_cache").lstrip("./")
    )
    upload_dir: Path = field(
        default_factory=lambda: ROOT / _s("UPLOAD_DIR", "./uploads").lstrip("./")
    )

    # 운영
    max_batch_rows: int = field(default_factory=lambda: _i("MAX_BATCH_ROWS", 200))
    embed_batch_size: int = field(default_factory=lambda: _i("EMBED_BATCH_SIZE", 96))
    llm_concurrency: int = field(default_factory=lambda: _i("LLM_CONCURRENCY", 4))
    log_level: str = field(default_factory=lambda: _s("LOG_LEVEL", "INFO"))

    def __post_init__(self) -> None:
        if not _s("OPENAI_API_KEY"):
            raise RuntimeError(".env 에 OPENAI_API_KEY 가 없습니다.")
        for d in (self.index_dir, self.embed_cache_dir, self.upload_dir):
            d.mkdir(parents=True, exist_ok=True)

    def profile(self) -> Profile:
        return Profile.load(self.active_profile)

    def doc_index_dir(self, doc_id: str) -> Path:
        p = self.index_dir / doc_id
        p.mkdir(parents=True, exist_ok=True)
        return p


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def smoke_test() -> dict:
    """기동 시 모델 가용성 확인 (PRD R9 / M0)."""
    from openai import OpenAI

    s = get_settings()
    client = OpenAI()
    out: dict = {}
    try:
        r = client.embeddings.create(model=s.embedding_model, input=["테스트"])
        out["embedding"] = {"ok": True, "dim": len(r.data[0].embedding)}
    except Exception as e:  # noqa: BLE001
        out["embedding"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    try:
        r = client.chat.completions.create(
            model=s.llm_model,
            messages=[{"role": "user", "content": "ok"}],
            max_completion_tokens=2000,
        )
        out["llm"] = {"ok": True, "model": s.llm_model}
    except Exception as e:  # noqa: BLE001
        out["llm"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return out
