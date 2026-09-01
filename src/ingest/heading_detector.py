"""폰트 기반 헤딩 검출 (PRD §2.7).

이 PDF는 북마크가 없지만 폰트 크기가 계층과 정확히 일치한다.
  14.4pt (T3/T8) → 소분류 N-M      451건
  13.1pt (T3/T8) → 세부항목 N-M-K  363건
본문 상호참조("4-97-1 적용" 등)는 본문 서체(T4)이거나 제목이 조사로 시작하므로
서체 + 접두어 배제 + 블록 동반 검증으로 걸러낸다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .pdf_loader import Page

NUM_RE = re.compile(r"^(\d{1,2})-(\d{1,3})(?:-(\d{1,3}))?\s+(\S.*)$")
# 제목 뒤 개정 이력 꼬리표: ('25년개정), (`25년제정), ('09, '16, '26년 보완)
REV_RE = re.compile(r"[(（]\s*[`'‘’]?\d{2}[^)）]*[)）]\s*$")


@dataclass
class Heading:
    pdf_page: int
    y0: float
    level: int  # 2 = 소분류(N-M), 3 = 세부항목(N-M-K)
    chapter_no: int
    section_no: int
    sub_no: int | None
    item_no: str
    title: str
    revision: str | None
    font: str
    size: float

    @property
    def section_key(self) -> str:
        return f"{self.chapter_no}-{self.section_no}"


def _split_revision(title: str) -> tuple[str, str | None]:
    m = REV_RE.search(title)
    if not m:
        return title.strip(), None
    rev = m.group(0).strip().strip("()（）").strip()
    return title[: m.start()].strip(), rev or None


def detect(pages: list[Page], profile) -> tuple[list[Heading], list[Heading]]:
    """(채택된 헤딩, 상호참조로 배제된 후보) 반환."""
    cfg = profile.heading
    fonts = set(cfg.get("fonts") or ["T3", "T8"])
    sizes = cfg.get("sizes") or {}
    sec_size = float(sizes.get("section", 14.4))
    item_size = float(sizes.get("item", 13.1))
    tol = float(cfg.get("size_tolerance", 0.3))
    min_len = int(cfg.get("min_title_len", 3))
    bad_prefix = tuple(cfg.get("exclude_title_prefix") or [])

    kept: list[Heading] = []
    rejected: list[Heading] = []

    for pg in pages:
        for ln in pg.lines:
            m = NUM_RE.match(ln.stripped)
            if not m:
                continue
            ch, sec = int(m.group(1)), int(m.group(2))
            sub = int(m.group(3)) if m.group(3) else None
            raw_title = m.group(4).strip()
            title, rev = _split_revision(raw_title)
            no = f"{ch}-{sec}" + (f"-{sub}" if sub is not None else "")
            level = 3 if sub is not None else 2
            h = Heading(
                pdf_page=pg.pdf_page,
                y0=ln.y0,
                level=level,
                chapter_no=ch,
                section_no=sec,
                sub_no=sub,
                item_no=no,
                title=title,
                revision=rev,
                font=ln.font,
                size=ln.size,
            )
            # 1) 서체·크기 검증
            expect = item_size if level == 3 else sec_size
            font_ok = ln.font in fonts
            size_ok = abs(ln.size - expect) <= tol or abs(ln.size - sec_size) <= tol or abs(
                ln.size - item_size
            ) <= tol
            # 2) 제목 검증 — 상호참조는 "적용", "참조" 같은 조사·동사로 시작
            title_ok = len(title) >= min_len and not title.startswith(bad_prefix)
            if font_ok and size_ok and title_ok:
                kept.append(h)
            else:
                rejected.append(h)

    kept.sort(key=lambda h: (h.pdf_page, h.y0))
    return kept, rejected


def _key(h: Heading) -> tuple[int, int, int]:
    return (h.chapter_no, h.section_no, h.sub_no if h.sub_no is not None else 0)


def dedupe(headings: list[Heading]) -> tuple[list[Heading], list[dict]]:
    """같은 항목번호가 2회 이상 나오면 '문서 순서에 맞는' 하나만 남긴다.

    '첫 출현이 진짜'라는 규칙은 틀렸다. 실측 반례:
      p.411 (제4장 구간) 본문에 "5-1 전선관배관 별도계상" 상호참조가 있고,
      공백 제거 추출 때문에 그럴듯한 제목처럼 보인다. 첫 출현을 택하면
      진짜 5-1(p.474)을 잃는다.

    대신 앞뒤 헤딩과의 번호 순서 일치도로 판정한다. 진짜 헤딩은
    앞 헤딩보다 크고 뒤 헤딩보다 작다. 위 반례에서 p.411의 5-1은
    뒤에 4-84-4가 이어져 순서가 깨지므로 탈락한다.
    """
    groups: dict[str, list[int]] = {}
    for i, h in enumerate(headings):
        groups.setdefault(h.item_no, []).append(i)

    reject: set[int] = set()
    dropped: list[dict] = []
    for no, idxs in groups.items():
        if len(idxs) == 1:
            continue
        scores: list[tuple[int, int]] = []
        for i in idxs:
            h = headings[i]
            score = 0
            prev = next((headings[j] for j in range(i - 1, -1, -1) if j not in idxs), None)
            nxt = next((headings[j] for j in range(i + 1, len(headings)) if j not in idxs), None)
            if prev is None or _key(prev) < _key(h):
                score += 1
            if nxt is None or _key(nxt) > _key(h):
                score += 1
            scores.append((score, i))
        scores.sort(key=lambda t: (-t[0], t[1]))
        winner = scores[0][1]
        for score, i in scores[1:]:
            reject.add(i)
            dropped.append(
                {
                    "item_no": no,
                    "title": headings[i].title,
                    "pdf_page": headings[i].pdf_page,
                    "kept_page": headings[winner].pdf_page,
                    "order_score": score,
                    "reason": "중복 항목번호 — 문서 순서 불일치로 상호참조 판정",
                }
            )

    out = [h for i, h in enumerate(headings) if i not in reject]
    return out, dropped


def monotonic_warnings(headings: list[Heading]) -> list[dict]:
    """번호 단조성 위반 경고 (자동 삭제하지 않음 — 과잉 제거 위험. PRD R4)."""
    warns: list[dict] = []
    cur_ch = 0
    cur_sec = 0
    for h in headings:
        if h.chapter_no < cur_ch:
            warns.append({"item_no": h.item_no, "pdf_page": h.pdf_page, "reason": "장 번호 역행"})
        elif h.chapter_no > cur_ch:
            cur_ch, cur_sec = h.chapter_no, 0
        if h.section_no < cur_sec:
            warns.append({"item_no": h.item_no, "pdf_page": h.pdf_page, "reason": "절 번호 역행"})
        else:
            cur_sec = h.section_no
    return warns
