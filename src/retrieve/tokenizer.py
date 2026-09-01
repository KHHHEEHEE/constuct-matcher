"""BM25용 문자 n-gram 토크나이저.

이 문서는 한글 어절 공백이 제거된 상태로 추출된다(PRD §2.5).
  "정부등공공기관에서시행하는전기공사의적정한예정가격을"
공백 토크나이저는 무력화되므로 문자 n-gram을 쓴다. 형태소 분석기보다
강건하고(오탈자·붙여쓰기에 무관) 설치 의존성도 없다.
영문 약어(MOF, UPS, VVF)와 항목번호(5-26-3)는 원형으로 보존한다.
"""
from __future__ import annotations

import re

_KEEP = re.compile(r"[^0-9A-Za-z가-힣]")
_ALPHA = re.compile(r"[A-Za-z]{2,}")
_ITEMNO = re.compile(r"\d{1,2}-\d{1,3}(?:-\d{1,3})?")


def normalize_for_ngram(text: str) -> str:
    return _KEEP.sub("", text).lower()


def ngram_tokenize(text: str, ngrams: tuple[int, ...] = (2, 3, 4)) -> list[str]:
    flat = normalize_for_ngram(text)
    toks: list[str] = []
    for n in ngrams:
        if len(flat) < n:
            continue
        toks.extend(flat[i : i + n] for i in range(len(flat) - n + 1))
    toks.extend(m.group(0).lower() for m in _ALPHA.finditer(text))
    toks.extend(m.group(0) for m in _ITEMNO.finditer(text))
    return toks
