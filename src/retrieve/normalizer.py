"""쿼리 정규화 + 확장 (STAGE 0).

이 시스템의 핵심 난점은 "비정형 현장 용어"다. 사용자는 품셈 표제어를 모르고,
"후렉시블 22", "빠우 CD관", "아웃렛 박스" 같은 식으로 입력한다.

정적 동의어 사전만으로는 못 덮으므로 2단으로 확장한다.
  1) 사전 확장  — 즉시·무료, 반복 질의에 강함
  2) LLM 확장   — .env 의 LLM_MODEL(gpt-5.6-sol)이 현장 용어를 품셈 표준어로
                  '번역'하고 규격을 분리한다. 사전에 없는 신조어·오타에 강함.
LLM 확장 결과는 디스크에 캐시해 같은 표현은 다시 호출하지 않는다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from openai import OpenAI

from ..config import ROOT, Settings

_SPEC_RE = re.compile(
    r"(?:ø|φ|Ø|D)?\s*\d+(?:\.\d+)?\s*(?:sq|SQ|㎟|mm|㎜|m|ｍ|cm|㎝|kV|㎸|V|kW|㎾|W|A|C|파이|인치|\")"
    r"|\d+\s*[×xX]\s*\d+"
    r"|\d+\s*(?:종|극|상|선식|C\b)"
)
_CACHE = ROOT / "embed_cache" / "_query_expand.json"

EXPAND_SYSTEM = """너는 전기공사 견적·표준품셈 용어 전문가다.
사용자가 현장에서 쓰는 비정형 용어·약어·오탈자로 자재나 작업을 입력한다.
이것을 「2026 전기표준품셈」에 실제로 쓰이는 표준 용어로 번역하라.

규칙:
- standard_terms: 품셈 표제어에 나올 가능성이 높은 표준 명칭 (1~4개, 가능성 높은 순)
- synonyms: 검색에 도움되는 유사어·이표기·영문명 (0~6개)
- spec: 입력에 규격·치수·용량이 있으면 그대로 (없으면 빈 배열)
- work: 작업 성격 (신설/설치/교체/점검/철거/시험 중 해당되는 것, 없으면 빈 배열)
- chapters: 해당될 것 같은 장 번호 (2 송전, 3 변전, 4 배전, 5 내선, 6 계측·자동제어,
            7 전기철도, 8 항공등화, 9 신재생, 10 소방전기) 최대 3개, 확신 없으면 빈 배열
- 모르면 비워라. 추측으로 지어내지 마라.

예)
입력: "후렉시블 22"
{"standard_terms":["금속제가요전선관","가요전선관","전선관배관"],
 "synonyms":["플렉시블콘듀잇","flexible conduit","휨전선관"],
 "spec":["22"],"work":[],"chapters":[5]}

입력: "빠우 노출배관 28"
{"standard_terms":["전선관배관","후강전선관"],"synonyms":["콘듀잇","금속관"],
 "spec":["28"],"work":["설치"],"chapters":[5]}

JSON만 출력한다."""


@dataclass
class QueryPlan:
    raw: str
    spec_input: str = ""
    terms: list[str] = field(default_factory=list)      # 검색에 쓸 표준어 후보
    synonyms: list[str] = field(default_factory=list)
    specs: list[str] = field(default_factory=list)
    work: list[str] = field(default_factory=list)
    hint_chapters: list[int] = field(default_factory=list)
    source: str = "dict"                                 # dict | llm | dict+llm

    def search_text(self) -> str:
        """임베딩에 넣을 확장 질의."""
        parts = [self.raw]
        if self.spec_input:
            parts.append(self.spec_input)
        parts += self.terms + self.synonyms + self.specs + self.work
        seen: set[str] = set()
        out: list[str] = []
        for p in parts:
            p = p.strip()
            if p and p not in seen:
                seen.add(p)
                out.append(p)
        return " ".join(out)

    def bm25_text(self) -> str:
        """BM25는 공백 유무 양쪽 형태를 함께 넣는다."""
        t = self.search_text()
        return t + " " + t.replace(" ", "")


class SynonymDict:
    def __init__(self, doc_index_dir: Path | None = None) -> None:
        self.map: dict[str, list[str]] = {}
        manual = ROOT / "data" / "synonyms.yaml"
        if manual.exists():
            d = yaml.safe_load(manual.read_text(encoding="utf-8")) or {}
            for k, v in d.items():
                if k == "_auto":
                    for k2, v2 in (v or {}).items():
                        self._add(k2, v2)
                else:
                    self._add(k, v)
        if doc_index_dir:
            auto = doc_index_dir / "auto_synonyms.json"
            if auto.exists():
                for k, v in json.loads(auto.read_text(encoding="utf-8")).items():
                    self._add(k, v)

    def _add(self, key: str, vals) -> None:
        if not key or not vals:
            return
        k = key.strip()
        cur = set(self.map.get(k, []))
        cur.update(str(x).strip() for x in vals if str(x).strip())
        self.map[k] = sorted(cur)

    def expand(self, text: str, limit: int = 12) -> list[str]:
        flat = text.replace(" ", "")
        hits: list[str] = []
        for key, vals in self.map.items():
            kf = key.replace(" ", "")
            if len(kf) < 2:
                continue
            if kf in flat or any(v.replace(" ", "") in flat for v in vals):
                hits.append(key)
                hits.extend(vals)
        seen: set[str] = set()
        out: list[str] = []
        for h in hits:
            if h not in seen and h.replace(" ", "") not in flat:
                seen.add(h)
                out.append(h)
        return out[:limit]


def parse_specs(text: str) -> list[str]:
    return [m.group(0).strip() for m in _SPEC_RE.finditer(text)]


def _load_cache() -> dict:
    if _CACHE.exists():
        try:
            return json.loads(_CACHE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _save_cache(c: dict) -> None:
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    _CACHE.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")


def llm_expand(text: str, settings: Settings, use_cache: bool = True) -> dict | None:
    key = f"{settings.llm_model}|{text.strip()}"
    cache = _load_cache() if use_cache else {}
    if use_cache and key in cache:
        return cache[key]
    try:
        client = OpenAI()
        r = client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": EXPAND_SYSTEM},
                {"role": "user", "content": f"입력: {text}"},
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=4000,
        )
        data = json.loads(r.choices[0].message.content or "{}")
    except Exception:  # noqa: BLE001
        return None
    if use_cache:
        cache[key] = data
        _save_cache(cache)
    return data


def build_plan(
    item_text: str,
    spec_text: str = "",
    settings: Settings | None = None,
    syn: SynonymDict | None = None,
    use_llm: bool = True,
) -> QueryPlan:
    joined = f"{item_text} {spec_text}".strip()
    plan = QueryPlan(raw=item_text.strip(), spec_input=spec_text.strip())

    if syn:
        plan.synonyms = syn.expand(joined)
    plan.specs = parse_specs(joined)

    if use_llm and settings:
        data = llm_expand(joined, settings)
        if data:
            plan.terms = [str(x) for x in (data.get("standard_terms") or [])][:4]
            extra = [str(x) for x in (data.get("synonyms") or [])][:6]
            plan.synonyms = list(dict.fromkeys(plan.synonyms + extra))[:14]
            plan.specs = list(dict.fromkeys(plan.specs + [str(x) for x in (data.get("spec") or [])]))
            plan.work = [str(x) for x in (data.get("work") or [])][:3]
            plan.hint_chapters = [int(x) for x in (data.get("chapters") or []) if str(x).isdigit()][:3]
            plan.source = "dict+llm" if plan.synonyms else "llm"
    return plan
