"""계층 복원 + leaf 확정.

전기부문 (단일 부문)
└─ 대분류: 제N장 (10개)
   └─ 소분류: N-M      (예: 5-1 전선관배관)
      └─ 세부:  N-M-K  (예: 5-26-3 LED 보안등기구설치)

검색 단위(leaf) = 항(N-M-K)이 있으면 항, 없으면 절(N-M).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import note_parser, table_labels
from .heading_detector import Heading
from .pdf_loader import Page

_XREF_RE = re.compile(r"(?<![\d\-])(\d{1,2}-\d{1,3}(?:-\d{1,3})?)(?![\d\-])")
_HANGUL = re.compile(r"[가-힣]")


@dataclass
class LeafItem:
    item_no: str
    doc_id: str
    division: str
    level: int
    chapter_no: int
    chapter: str
    section_no: int
    section_title: str
    item_title: str
    revision: str | None
    pdf_page_start: int
    pdf_page_end: int
    print_page_start: int
    print_page_end: int
    unit: str | None
    table_labels: list[str] = field(default_factory=list)
    specs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    xrefs: list[str] = field(default_factory=list)
    raw_text: str = ""
    is_reference: bool = False
    is_advisory: bool = False  # 참고품

    @property
    def display(self) -> str:
        return f"제{self.chapter_no}장 {self.chapter} › {self.item_no} {self.item_title}"

    def embed_text(self) -> str:
        """라우팅 인덱스용 텍스트. 짧고 '항목 정체성' 중심으로 만든다.

        길게 만들면 짧은 질의와의 코사인이 전 항목에서 균일해져 대비가 사라진다.
        긴 해설은 상세 청크(detail_chunks)에만 넣는다.
        """
        parts = [
            f"제{self.chapter_no}장 {self.chapter} › {self.item_no} {self.item_title}",
            self.item_title,  # 제목 가중 반복
        ]
        if self.level == 3 and self.section_title and self.section_title != self.item_title:
            parts.append(self.section_title)
        labels = table_labels.pick_search_labels(self.table_labels, self.specs, limit=10)
        if labels:
            parts.append("품명: " + ", ".join(labels))
        if self.notes:
            parts.append("작업: " + " ".join(n[:110] for n in self.notes[:2]))
        return "\n".join(parts)

    def search_labels(self) -> list[str]:
        """검색·매칭에 쓸 정제 라벨 (범용 직종·공정어 제거됨)."""
        return table_labels.pick_search_labels(self.table_labels, self.specs, limit=16)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["display"] = self.display
        d["search_labels"] = self.search_labels()
        return d


def _body_between(pages: dict[int, Page], start: Heading, end: Heading | None, last_page: int) -> tuple[list[str], int]:
    """헤딩 사이의 본문 라인 수집. (라인들, 종료 페이지) 반환."""
    end_page = end.pdf_page if end else last_page
    lines: list[str] = []
    for pno in range(start.pdf_page, end_page + 1):
        pg = pages.get(pno)
        if not pg:
            continue
        for ln in pg.lines:
            if pno == start.pdf_page and ln.y0 <= start.y0:
                continue
            if end and pno == end.pdf_page and ln.y0 >= end.y0:
                continue
            lines.append(ln.text)
    return lines, end_page


def build_items(
    pages: list[Page],
    headings: list[Heading],
    profile,
    page_map: dict[int, int],
) -> list[LeafItem]:
    page_by_no = {p.pdf_page: p for p in pages}
    last_page = max(page_by_no) if page_by_no else 0

    # 절 제목 사전 (세부항목이 소분류 제목을 상속받도록)
    section_titles = {h.section_key: h.title for h in headings if h.level == 2}
    has_child = {h.section_key for h in headings if h.level == 3}

    excl_ch = set(profile.exclude_chapters)
    adv_markers = tuple(profile.reference_item_markers)

    items: list[LeafItem] = []
    for i, h in enumerate(headings):
        nxt = headings[i + 1] if i + 1 < len(headings) else None
        body, end_page = _body_between(page_by_no, h, nxt, last_page)

        # 자식이 있는 절은 보통 컨테이너지만, 자기 본문(표)을 함께 갖는 경우가 있다.
        # 실측 사례: 5-46 교통신호등설치는 5-46-1~4 자식이 있으면서도
        # '차량철주/보행등주/LED 교통신호등' 표를 본문에 갖는다. 그냥 버리면
        # "교통신호등 차량철주" 질의가 영구히 실패한다. → 본문이 실하면 leaf로도 남긴다.
        if h.level == 2 and h.section_key in has_child:
            probe = table_labels.extract(body)
            own = len(table_labels.pick_search_labels(probe["labels"], probe["specs"], limit=8))
            if own < 3:
                continue

        notes, rest = note_parser.split_notes(body, profile.note_markers)
        tbl = table_labels.extract(rest if notes else body)

        xrefs = sorted(
            {
                r
                for r in _XREF_RE.findall(" ".join(body))
                if r != h.item_no and r.split("-")[0].isdigit() and int(r.split("-")[0]) <= 20
            }
        )

        title_all = f"{h.title} {h.revision or ''}"
        items.append(
            LeafItem(
                item_no=h.item_no,
                doc_id=profile.doc_id,
                division=profile.division,
                level=h.level,
                chapter_no=h.chapter_no,
                chapter=profile.chapter_name(h.chapter_no),
                section_no=h.section_no,
                section_title=section_titles.get(h.section_key, h.title),
                item_title=h.title,
                revision=h.revision,
                pdf_page_start=h.pdf_page,
                pdf_page_end=end_page,
                print_page_start=page_map.get(h.pdf_page, h.pdf_page),
                print_page_end=page_map.get(end_page, end_page),
                unit=tbl["unit"],
                table_labels=tbl["labels"],
                specs=tbl["specs"],
                notes=notes,
                xrefs=xrefs[:12],
                raw_text="\n".join(body)[:8000],
                is_reference=h.chapter_no in excl_ch,
                is_advisory=any(mk in title_all for mk in adv_markers),
            )
        )
    return items


def detail_chunks(item: LeafItem, max_chars: int = 420) -> list[dict]:
    """정밀 검색용 상세 청크. 헤더 + 해설 문장(묶음) + 라벨 묶음."""
    header = f"제{item.chapter_no}장 {item.chapter} › {item.item_no} {item.item_title}"
    chunks: list[dict] = []

    labels = table_labels.pick_search_labels(item.table_labels, item.specs, limit=24)
    if labels:
        chunks.append(
            {
                "kind": "labels",
                "text": f"{header}\n품명·규격: " + ", ".join(labels),
            }
        )

    buf: list[str] = []
    size = 0
    for s in item.notes:
        if size + len(s) > max_chars and buf:
            chunks.append({"kind": "note", "text": f"{header}\n해설: " + " ".join(buf)})
            buf, size = [], 0
        buf.append(s)
        size += len(s)
    if buf:
        chunks.append({"kind": "note", "text": f"{header}\n해설: " + " ".join(buf)})

    if not chunks:
        chunks.append({"kind": "title", "text": header})
    return chunks
