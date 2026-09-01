"""표 라벨 추출 — 표 구조는 복원하지 않고 '라벨 텍스트'만 회수한다.

PRD P1/P2 — 이 프로젝트의 생명줄.
  "후렉시블"의 정답은 5-1 전선관배관이고, '금속제가요전선관'은 표 3열 헤더에만
  존재한다. 항목 제목("전선관배관")과 "후렉시블" 사이에는 어떤 임베딩으로도
  못 잇는 거리가 있으므로, 표의 품명·규격 라벨은 반드시 색인해야 한다.
  반면 공수 숫자 셀(0.05, 0.044)은 검색에 아무 도움이 안 되므로 버린다.
"""
from __future__ import annotations

import re

# 순수 숫자/기호 셀 — 버림
_NUMERIC_ONLY = re.compile(r"^[\s\d.,%~∼\-–—()\[\]〃″'\"/]*$")
# 규격으로 보이는 토큰 (품목+규격 검색의 핵심)
_SPEC_HINT = re.compile(
    r"(ø|φ|Ø|㎜|mm|㎝|cm|㎡|m2|kV|㎸|V\b|kW|㎾|W\b|A\b|㎟|sq|SQ|호칭|"
    r"[×xX]\s*\d|\d+\s*[×xX]|\d+\s*(?:이하|초과|미만|이상)|\d+\s*~\s*\d+|\d+\s*∼\s*\d+)"
)
_UNIT_RE = re.compile(r"[(（]\s*(?:단위\s*[:：]?\s*)?([^)）]{1,12}?)\s*당?\s*[)）]")
_HANGUL = re.compile(r"[가-힣]")
_ALNUM_WORD = re.compile(r"[A-Za-z][A-Za-z0-9./\-]{1,}")

# 범용 직종·공정·표머리 라벨 — 항목 정체성이 없다.
#
# 이걸 임베딩에 넣으면 재앙이 난다. 실측 사례: 3-44-1(고체절연개폐장치 베이 설치)의
# 라벨이 '공종/변전전공/특별인부/기기설치/시험및조정/공량소계' 뿐이어서,
# "설치"가 들어간 거의 모든 질의에서 1위로 올라오는 '만능 매칭' 항목이 됐다.
# → 검색 텍스트에서 제외한다. (raw_text 에는 남아 화면 표시·인용에 쓰인다)
_GENERIC = {
    # 직종
    "내선전공", "특별인부", "보통인부", "저압케이블전공", "고압케이블전공", "변전전공",
    "송전전공", "배전전공", "플랜트전공", "배관공", "계장공", "기계설비공", "용접공",
    "케이블전공", "통신내선공", "비계공", "형틀목공", "철공", "산업기사", "시험사",
    "고급기술자", "중급기술자", "초급기술자", "기술사", "특급기술자",
    # 표머리·공정
    "공종", "구분", "명칭", "규격", "단위", "수량", "품명", "종별", "비고", "호칭",
    "작업내용", "적용", "합계", "소계", "공량소계", "기타작업", "기기설치", "내부결선",
    "시험및조정", "해체운반및설치준비", "설치", "해체", "조립", "시험", "조정", "점검",
    "신설", "기존", "철거", "재사용철거", "일괄설치", "품명및규격", "직종",
}


def _is_generic(s: str) -> bool:
    k = re.sub(r"[\s·ㆍ,()（）]", "", s)
    if not k or k in _GENERIC:
        return True
    if k.startswith("(단위") or k.startswith("단위:"):
        return True
    if re.fullmatch(r"제\d+장.*", k):  # 러닝헤더 잔여물
        return True
    if re.fullmatch(r"(전기부문|전기공사)", k):
        return True
    return False


def _merge_vertical(lines: list[str]) -> list[str]:
    """세로쓰기로 1글자씩 쪼개진 라인을 하나로 합친다.

    p.474의 '배/관/공' → '배관공'. 3글자 이상 연속일 때만 합쳐서
    정상 텍스트를 훼손하지 않는다.
    """
    out: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        if len(buf) >= 2:
            out.append("".join(buf))
        else:
            out.extend(buf)
        buf.clear()

    for s in lines:
        t = s.strip()
        if len(t) == 1 and _HANGUL.match(t):
            buf.append(t)
        else:
            flush()
            out.append(t)
    flush()
    return [x for x in out if x]


def extract(body_lines: list[str]) -> dict:
    """본문 라인에서 표 라벨 / 규격 / 단위를 추출한다.

    Returns: {"labels": [...], "specs": [...], "unit": str|None}
    """
    merged = _merge_vertical([l for l in body_lines if l.strip()])

    unit: str | None = None
    labels: list[str] = []
    specs: list[str] = []

    for raw in merged:
        s = raw.strip().strip("|").strip()
        if not s:
            continue

        if unit is None:
            m = _UNIT_RE.search(s)
            if m and len(m.group(1)) <= 8 and not m.group(1).isdigit():
                cand = m.group(1).strip()
                if _HANGUL.search(cand) or cand.lower() in ("m", "ｍ", "km", "kg", "mm"):
                    unit = cand

        is_spec = bool(_SPEC_HINT.search(s))
        # 숫자만 있는 셀은 규격 힌트가 없으면 버린다
        if _NUMERIC_ONLY.match(s) and not is_spec:
            continue

        if is_spec and len(s) <= 40:
            specs.append(s)
            continue

        # 라벨 후보: 한글 또는 영문 단어를 포함하고 너무 길지 않은 것
        if len(s) <= 60 and (_HANGUL.search(s) or _ALNUM_WORD.search(s)):
            labels.append(s)

    return {
        "labels": _dedupe_keep_order(labels),
        "specs": _dedupe_keep_order(specs),
        "unit": unit,
    }


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        k = re.sub(r"\s+", "", x)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(x)
    return out


def pick_search_labels(labels: list[str], specs: list[str], limit: int = 12) -> list[str]:
    """임베딩에 넣을 라벨을 고른다. 품명 성격이 강한 것만 남긴다.

    범용 직종·공정어는 제외한다(_GENERIC). 남기면 '만능 매칭' 항목이 생긴다.
    """
    scored: list[tuple[float, str]] = []
    for s in labels:
        if _is_generic(s):
            continue
        # 문장형(해설 잔여물)은 라벨이 아니다
        if len(s) > 30 or re.search(r"(한다|된다|계상|적용|포함|기준)$", s.strip()):
            continue
        score = 0.0
        if _HANGUL.search(s):
            score += 1.0
        if 3 <= len(s) <= 22:
            score += 1.0
        if re.search(
            r"(관|선|케이블|등|등기구|기구|반|함|덕트|트레이|박스|볼트|애자|전주|철탑|"
            r"판|기|장치|설비|스위치|차단기|계기|변압기|모터|펌프|봉|대|주|탑|랙|커버|캡)$",
            s,
        ):
            score += 1.5  # 품명형 어미
        if re.search(r"[A-Z]{2,}", s):
            score += 0.5  # 영문 약어 (SIS, GIS, UPS…)
        scored.append((score, s))
    scored.sort(key=lambda t: -t[0])
    picked = [s for sc, s in scored if sc > 0][:limit]
    keep_specs = [s for s in specs if not _is_generic(s)][:6]
    return _dedupe_keep_order(picked + keep_specs)
