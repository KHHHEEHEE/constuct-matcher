"""엔드투엔드 매칭 파이프라인. UI·CLI가 공통으로 쓰는 단일 진입점."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .config import Profile, Settings, get_settings
from .llm import judge as judge_mod
from .retrieve import normalizer
from .retrieve.searcher import Index, SearchResult


@dataclass
class MatchResult:
    query: str
    spec: str
    status: str
    display: str | None = None
    item_no: str | None = None
    chapter_no: int | None = None
    chapter: str | None = None
    section_title: str | None = None
    item_title: str | None = None
    table_hit: str | None = None
    spec_hit: str | None = None
    print_page: int | None = None
    pdf_page: int | None = None
    unit: str | None = None
    similarity: float | None = None
    confidence: str | None = None
    evidence: str | None = None
    reason: str | None = None
    notes: list[str] = field(default_factory=list)
    xrefs: list[dict] = field(default_factory=list)
    alternatives: list[dict] = field(default_factory=list)
    scope_chapters: list[int] = field(default_factory=list)
    expansion: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    tokens: dict = field(default_factory=dict)
    latency_ms: int | None = None
    raw_text: str = ""

    def to_row(self) -> dict:
        """엑셀/CSV 한 행."""
        return {
            "입력품목": self.query,
            "입력규격": self.spec,
            "상태": self.status,
            "대분류": f"제{self.chapter_no}장 {self.chapter}" if self.chapter_no else "",
            "소분류": self.section_title or "",
            "항목번호": self.item_no or "",
            "항목명": self.item_title or "",
            "표내위치": self.table_hit or "",
            "규격매칭": self.spec_hit or "",
            "단위": self.unit or "",
            "인쇄페이지": self.print_page or "",
            "유사도": self.similarity if self.similarity is not None else "",
            "확신도": self.confidence or "",
            "근거": (self.evidence or "")[:200],
            "판단이유": (self.reason or "")[:200],
            "대안": " | ".join(a["display"] for a in self.alternatives),
        }


class Matcher:
    def __init__(self, settings: Settings | None = None, profile: Profile | None = None) -> None:
        self.s = settings or get_settings()
        self.profile = profile or self.s.profile()
        self.index = Index(self.s, self.profile)
        self.syn = self.index.synonyms

    @property
    def manifest(self) -> dict:
        return self.index.manifest

    def match(
        self,
        item_text: str,
        spec_text: str = "",
        include_reference: bool | None = None,
        force_chapters: list[int] | None = None,
        use_llm_expansion: bool = True,
        use_llm_judge: bool = True,
    ) -> MatchResult:
        plan = normalizer.build_plan(
            item_text, spec_text, self.s, self.syn, use_llm=use_llm_expansion
        )
        res: SearchResult = self.index.search(
            plan, include_reference=include_reference, force_chapters=force_chapters
        )

        out = MatchResult(
            query=item_text,
            spec=spec_text,
            status="not_found",
            scope_chapters=res.scope_chapters,
            expansion={
                "표준어추정": plan.terms,
                "동의어": plan.synonyms,
                "규격": plan.specs,
                "작업": plan.work,
                "추정장": plan.hint_chapters,
                "출처": plan.source,
            },
        )
        if not res.candidates:
            out.reason = "검색 후보가 없습니다."
            return out

        by_no = {c.item_no: c for c in res.candidates}

        if use_llm_judge:
            verdict = judge_mod.judge(res, self.s)
        else:
            top = res.candidates[0]
            verdict = {
                "status": "matched",
                "best_item_no": top.item_no,
                "table_hit": top.matched_labels[0] if top.matched_labels else None,
                "evidence": (top.item.get("notes") or [top.item["item_title"]])[0][:200],
                "reason": "검색 점수 1순위 (LLM 판정 생략)",
                "alternatives": [c.item_no for c in res.candidates[1:3]],
                "tokens": {"prompt": 0, "completion": 0},
            }

        out.tokens = verdict.get("tokens", {})
        out.latency_ms = verdict.get("latency_ms")
        out.reason = verdict.get("reason")
        best_no = verdict.get("best_item_no")

        # ── 후처리 검증: 환각 차단 (후보 밖 번호는 거부)
        if best_no and best_no not in by_no:
            out.warnings.append(f"LLM이 후보 밖 항목({best_no})을 반환 → 거부하고 검색 1순위로 대체")
            best_no = res.candidates[0].item_no
            verdict["status"] = "matched"
            verdict["table_hit"] = None

        status = verdict.get("status") or "ambiguous"
        if status == "matched" and best_no:
            c = by_no[best_no]
            it = c.item
            sim = c.score
            out.status = "matched"
            out.item_no = it["item_no"]
            out.chapter_no = it["chapter_no"]
            out.chapter = it["chapter"]
            out.section_title = it["section_title"]
            out.item_title = it["item_title"]
            out.display = it["display"]
            out.print_page = it.get("print_page_start")
            out.pdf_page = it.get("pdf_page_start")
            out.unit = it.get("unit")
            out.similarity = round(sim, 3)
            out.evidence = verdict.get("evidence")
            out.notes = (it.get("notes") or [])[:8]
            out.raw_text = it.get("raw_text", "")

            # table_hit 실재성 검증
            th = verdict.get("table_hit")
            labels = (it.get("search_labels") or []) + (it.get("table_labels") or []) + (it.get("specs") or [])
            if th and not any(th.replace(" ", "") in l.replace(" ", "") for l in labels):
                if c.matched_labels:
                    th = c.matched_labels[0]
                else:
                    out.warnings.append(f"table_hit '{th}'가 표 라벨에 없어 제거")
                    th = None
            out.table_hit = th or (c.matched_labels[0] if c.matched_labels else None)
            out.spec_hit = verdict.get("spec_hit")

            if sim >= self.s.confidence_high:
                out.confidence = "high"
            elif sim >= self.s.similarity_threshold:
                out.confidence = "medium"
            else:
                out.confidence = "low"
                out.status = "ambiguous"
                out.warnings.append(
                    f"유사도 {sim:.2f} < 임계값 {self.s.similarity_threshold} → 확정 보류"
                )

            if it.get("is_advisory"):
                out.warnings.append("참고품 — 정식 품이 아님")
            if it.get("is_reference"):
                out.warnings.append("제1장 적용기준(규정) 항목")

            out.xrefs = [
                {"item_no": x, "title": self.index.by_no.get(x, {}).get("item_title", "")}
                for x in (it.get("xrefs") or [])[:5]
                if x in self.index.by_no
            ]
        else:
            out.status = status if status in ("ambiguous", "not_found") else "ambiguous"

        alt_nos = [a for a in (verdict.get("alternatives") or []) if a in by_no and a != best_no]
        if not alt_nos:
            alt_nos = [c.item_no for c in res.candidates if c.item_no != best_no][:2]
        out.alternatives = [
            {
                "item_no": a,
                "display": by_no[a].item["display"],
                "similarity": round(by_no[a].score, 3),
                "print_page": by_no[a].item.get("print_page_start"),
            }
            for a in alt_nos[:3]
        ]
        return out

    def match_batch(
        self,
        rows: list[tuple[str, str]],
        progress=None,
        **kw,
    ) -> list[MatchResult]:
        out: list[MatchResult] = []
        for i, (item, spec) in enumerate(rows):
            if not str(item).strip():
                continue
            out.append(self.match(str(item), str(spec or ""), **kw))
            if progress:
                progress((i + 1) / len(rows), f"{i + 1}/{len(rows)}")
        return out
