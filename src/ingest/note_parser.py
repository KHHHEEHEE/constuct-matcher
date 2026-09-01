"""【해설】 블록 파서 + 괄호 패턴 동의어 자동 추출.

【해설】은 건설품셈의 [주]에 해당하며 완전한 서술문이다. 포함 작업·적용 조건이
다 들어있어 실무 표현과 가장 잘 매칭되는 텍스트이고, 동시에 동의어의 원천이다.
  "합성수지제가요전선관(CD관)"      → CD관 = 합성수지제가요전선관
  "무정전전원장치(UPS, CVCF)"       → UPS = 무정전전원장치
  "언더카펫케이블(전력용후래트케이블)" → 후래트케이블 = 언더카펫케이블
"""
from __future__ import annotations

import re

# ①②③… 원문자 항목 구분자
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
_SPLIT_RE = re.compile(f"[{_CIRCLED}]|(?:^|\\n)\\s*[-•]\\s*")
_PAREN_RE = re.compile(r"([가-힣A-Za-z][가-힣A-Za-z0-9]{1,20})\s*[(（]\s*([^)）]{2,40}?)\s*[)）]")
_HANGUL = re.compile(r"[가-힣]")


def split_notes(body_lines: list[str], markers: list[str]) -> tuple[list[str], list[str]]:
    """본문을 (해설 문장들, 해설 이외 라인들)으로 분리한다."""
    text = "\n".join(body_lines)
    idx = -1
    for mk in markers:
        p = text.find(mk)
        if p >= 0 and (idx < 0 or p < idx):
            idx = p
    if idx < 0:
        return [], body_lines

    head, tail = text[:idx], text[idx:]
    for mk in markers:
        tail = tail.replace(mk, "\n")

    sentences: list[str] = []
    for chunk in _SPLIT_RE.split(tail):
        if not chunk:
            continue
        s = re.sub(r"\s+", " ", chunk).strip(" \n\t·-")
        if len(s) >= 6 and _HANGUL.search(s):
            sentences.append(s)
    return sentences, head.split("\n")


def extract_synonyms(sentences: list[str], titles: list[str]) -> dict[str, list[str]]:
    """`X(Y)` 괄호 패턴에서 동의어 후보를 뽑는다.

    Y가 영문 약어면 Y→X, Y가 한글이면 양방향 후보로 등록한다.
    """
    out: dict[str, set[str]] = {}
    for s in list(sentences) + list(titles):
        for m in _PAREN_RE.finditer(s):
            base, alias_raw = m.group(1).strip(), m.group(2).strip()
            if len(base) < 2:
                continue
            for alias in re.split(r"[,、/·]", alias_raw):
                alias = alias.strip()
                if len(alias) < 2 or alias == base:
                    continue
                if re.fullmatch(r"[\d.,%~\-\s]+", alias):
                    continue
                if re.search(r"(이하|초과|미만|이상|기준|경우|포함|별도|참조)$", alias):
                    continue
                out.setdefault(base, set()).add(alias)
                if _HANGUL.search(alias) and len(alias) >= 4:
                    out.setdefault(alias, set()).add(base)
    return {k: sorted(v) for k, v in out.items() if v}
