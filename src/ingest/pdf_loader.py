"""PDF 로딩 — 폰트·크기·좌표를 보존한 라인 단위 추출 + 인쇄 페이지번호 매핑.

이 문서는 PDF 북마크가 0개여서 계층을 폰트로 복원해야 한다(PRD §2.7).
따라서 평문 추출이 아니라 dict 추출이 필수다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class Line:
    text: str
    font: str
    size: float
    x0: float
    y0: float

    @property
    def stripped(self) -> str:
        return self.text.strip()


@dataclass
class Page:
    pdf_page: int  # 1-based
    lines: list[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)


def load_pages(pdf_path: str | Path) -> list[Page]:
    doc = pymupdf.open(str(pdf_path))
    pages: list[Page] = []
    for i in range(doc.page_count):
        page = doc[i]
        lines: list[Line] = []
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:  # 이미지 블록 무시
                continue
            for ln in block["lines"]:
                spans = ln.get("spans") or []
                if not spans:
                    continue
                text = "".join(sp["text"] for sp in spans)
                if not text.strip():
                    continue
                head = spans[0]
                lines.append(
                    Line(
                        text=text,
                        font=head.get("font", ""),
                        size=round(float(head.get("size", 0.0)), 1),
                        x0=float(ln["bbox"][0]),
                        y0=float(ln["bbox"][1]),
                    )
                )
        lines.sort(key=lambda l: (round(l.y0, 1), l.x0))
        pages.append(Page(pdf_page=i + 1, lines=lines))
    doc.close()
    return pages


_NUM_ONLY = re.compile(r"^\s*(\d{1,4})\s*$")


def build_page_map(pages: list[Page], page_offset: int = 0) -> dict[int, int]:
    """PDF 페이지 → 인쇄 페이지번호 매핑.

    오프셋을 하드코딩하지 않는다(PRD F-1.3). 페이지 상·하단의 숫자 단독 라인을
    실측해 쓰고, 못 찾은 페이지는 프로파일 오프셋으로 보간한다.
    """
    measured: dict[int, int] = {}
    for pg in pages:
        if not pg.lines:
            continue
        ys = [l.y0 for l in pg.lines]
        top, bottom = min(ys), max(ys)
        band = (bottom - top) * 0.12 or 1.0
        cands: list[int] = []
        for l in pg.lines:
            m = _NUM_ONLY.match(l.text)
            if not m:
                continue
            if l.y0 <= top + band or l.y0 >= bottom - band:
                cands.append(int(m.group(1)))
        # 페이지 근처 값만 채택 (표 안의 숫자가 잡히는 것을 방지)
        plausible = [c for c in cands if abs(c - (pg.pdf_page + page_offset)) <= 60]
        if plausible:
            measured[pg.pdf_page] = min(plausible, key=lambda c: abs(c - (pg.pdf_page + page_offset)))

    # 실측 오프셋의 최빈값으로 미측정 페이지 보간
    offsets = [v - k for k, v in measured.items()]
    if offsets:
        best = max(set(offsets), key=offsets.count)
    else:
        best = page_offset
    return {pg.pdf_page: measured.get(pg.pdf_page, pg.pdf_page + best) for pg in pages}


def sha256_of(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
