"""LLM 판정 — 후보 중 선택 + 근거 인용 + 표 내 위치 지정.

LLM은 생성하지 않고 '선택'만 한다. 후보 밖 항목번호를 반환하면 후처리에서 거부한다.
"""
from __future__ import annotations

import json
import time

from openai import OpenAI

from ..config import Settings
from ..retrieve.searcher import Candidate, SearchResult

SYSTEM = """너는 「2026 전기표준품셈」 항목 매칭 전문가다.
사용자는 견적서의 품목과 규격을 현장 용어로 입력한다. 후보 중에서 가장 잘 맞는 항목을 고른다.

규칙:
1. <후보> 안의 항목만 사용한다. 후보에 없는 항목번호를 만들면 안 된다.
2. 항목번호는 이 문서 내에서 유일하므로 번호만으로 특정된다.
3. 사용자가 찾는 대상이 항목 제목이 아니라 표의 품명·규격 열에 있을 수 있다.
   그 경우 항목번호와 함께 해당 라벨을 table_hit 에 적는다.
   예) "후렉시블" → 5-1 전선관배관, table_hit="가요전선관"
4. 공법·재질·규격 조건이 다르면 이름이 비슷해도 다른 항목이다.
   후강전선관 ≠ 박강전선관, 매입 ≠ 노출, 신설 ≠ 점검 ≠ 철거.
5. evidence 는 후보 원문(제목·해설·표라벨)에서 그대로 인용한다(최대 200자).
   요약·생성 금지. 원문에 공백이 없는 형태여도 그대로 인용한다.
6. 사용자 용어는 현장 약어일 수 있다(후렉시블=가요전선관, CD관=합성수지제가요전선관,
   빠우=전선관, 아웃렛=배선기구). 다만 후보에 없으면 억지로 고르지 말고
   status="not_found" 로 답한다.
7. 어느 후보도 명확히 일치하지 않으면 status="ambiguous", best_item_no=null.
8. alternatives 는 그다음 유력 후보 최대 2개의 항목번호.
9. 반드시 아래 JSON 스키마로만 응답한다.

{"status":"matched|ambiguous|not_found",
 "best_item_no":"5-1"|null,
 "table_hit":"가요전선관"|null,
 "spec_hit":"22"|null,
 "evidence":"원문 인용",
 "reason":"선택 이유 한 문장",
 "alternatives":["5-2","5-9-1"]}"""


def _fmt_candidates(cands: list[Candidate], max_tokens_per_item: int) -> str:
    lines: list[str] = []
    for i, c in enumerate(cands, 1):
        it = c.item
        head = f"[{i}] {it['item_no']} {it['item_title']}"
        meta = f"    장: 제{it['chapter_no']}장 {it['chapter']} / 소분류: {it['section_title']}"
        if it.get("unit"):
            meta += f" / 단위: {it['unit']}"
        meta += f" / 인쇄p.{it.get('print_page_start')}"
        body: list[str] = [head, meta]
        labels = (it.get("search_labels") or it.get("table_labels") or [])[:14]
        if labels:
            body.append("    표라벨: " + ", ".join(labels))
        specs = (it.get("specs") or [])[:10]
        if specs:
            body.append("    규격: " + ", ".join(specs))
        notes = (it.get("notes") or [])[:4]
        for n in notes:
            body.append("    해설: " + n[:180])
        blob = "\n".join(body)
        # 항목당 토큰 예산 절단 (한글 ≈ 1.5자/토큰)
        limit = int(max_tokens_per_item * 1.6)
        lines.append(blob[:limit])
    return "\n".join(lines)


def judge(res: SearchResult, settings: Settings, retries: int = 1) -> dict:
    if not res.candidates:
        return {
            "status": "not_found",
            "best_item_no": None,
            "reason": "검색 후보가 없습니다.",
            "alternatives": [],
            "tokens": {"prompt": 0, "completion": 0},
        }

    plan = res.plan
    ask = f"품목: {plan.raw}"
    if plan.spec_input:
        ask += f"\n규격: {plan.spec_input}"
    if plan.terms:
        ask += f"\n(표준어 추정: {', '.join(plan.terms)})"

    user = (
        f"{ask}\n\n<후보>\n"
        + _fmt_candidates(res.candidates, settings.max_tokens_per_item)
        + "\n</후보>"
    )

    client = OpenAI()
    last_err = None
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            r = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=6000,
            )
            data = json.loads(r.choices[0].message.content or "{}")
            data["tokens"] = {
                "prompt": r.usage.prompt_tokens if r.usage else 0,
                "completion": r.usage.completion_tokens if r.usage else 0,
            }
            data["latency_ms"] = int((time.time() - t0) * 1000)
            return data
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1 + attempt)

    # 판정 실패 → 검색 1순위를 low 신뢰도로 반환
    top = res.candidates[0]
    return {
        "status": "matched",
        "best_item_no": top.item_no,
        "table_hit": top.matched_labels[0] if top.matched_labels else None,
        "evidence": (top.item.get("notes") or [top.item["item_title"]])[0][:200],
        "reason": f"LLM 판정 실패({type(last_err).__name__}) — 검색 1순위 반환",
        "alternatives": [c.item_no for c in res.candidates[1:3]],
        "degraded": True,
        "tokens": {"prompt": 0, "completion": 0},
    }
