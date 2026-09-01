"""페이지 → 대분류(장) 매핑.

러닝헤더의 "제N장"이 가장 신뢰할 수 있는 장 신호다. 이걸로 페이지별 장을 확정한 뒤,
장이 어긋나는 헤딩 후보를 본문 상호참조로 판정해 버린다.

필요한 이유: p.411(제4장 구간)에 "5-1 전선관배관 별도계상"이라는 상호참조가 있고,
공백 제거 추출 때문에 "전선관배관별도계상"이라는 그럴듯한 제목으로 보인다.
이걸 헤딩으로 잡으면 진짜 5-1(p.474)을 잃는다.
"""
from __future__ import annotations

import re

from .pdf_loader import Page

_CH_RE = re.compile(r"제\s*(\d{1,2})\s*장")


def build(pages: list[Page]) -> dict[int, int]:
    """pdf_page → chapter_no. 러닝헤더 우선, 없으면 직전 페이지 값 유지."""
    raw: dict[int, int] = {}
    for pg in pages:
        if not pg.lines:
            continue
        ys = [l.y0 for l in pg.lines]
        top, bottom = min(ys), max(ys)
        band = (bottom - top) * 0.10 or 1.0
        votes: list[int] = []
        for l in pg.lines:
            if l.y0 > top + band and l.y0 < bottom - band:
                continue  # 러닝헤더/푸터 영역만 본다
            m = _CH_RE.search(l.text)
            if m:
                n = int(m.group(1))
                if 1 <= n <= 20:
                    votes.append(n)
        if votes:
            raw[pg.pdf_page] = max(set(votes), key=votes.count)

    # 앞으로 채우기(forward fill) → 러닝헤더가 없는 페이지 보간
    out: dict[int, int] = {}
    cur = 0
    for pg in pages:
        cur = raw.get(pg.pdf_page, cur)
        out[pg.pdf_page] = cur
    return out


def filter_by_chapter(headings: list, page_chapter: dict[int, int]) -> tuple[list, list[dict]]:
    """헤딩의 장 번호가 그 페이지의 장과 다르면 상호참조로 판정해 배제."""
    kept, dropped = [], []
    for h in headings:
        pc = page_chapter.get(h.pdf_page, 0)
        # 장 시작 페이지에서는 러닝헤더가 직전 장을 가리킬 수 있어 ±1 허용
        if pc and abs(h.chapter_no - pc) > 0 and h.chapter_no != pc + 1:
            dropped.append(
                {
                    "item_no": h.item_no,
                    "title": h.title,
                    "pdf_page": h.pdf_page,
                    "page_chapter": pc,
                    "reason": f"페이지 장({pc})과 헤딩 장({h.chapter_no}) 불일치 — 상호참조로 판정",
                }
            )
            continue
        kept.append(h)
    return kept, dropped
