"""조회 CLI.

  python scripts/query.py 후렉시블
  python scripts/query.py "후렉시블" "22"
  python scripts/query.py --no-llm 후렉시블
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from src.pipeline import Matcher  # noqa: E402


def show(r) -> None:
    icon = {"matched": "✅", "ambiguous": "🟡", "not_found": "❌"}.get(r.status, "?")
    print(f"\n{icon} [{r.status}] 입력: {r.query}" + (f" / 규격: {r.spec}" if r.spec else ""))
    ex = r.expansion
    print(f"   확장({ex.get('출처')}): 표준어={ex.get('표준어추정')} 동의어={ex.get('동의어')[:5]}")
    print(f"   규격={ex.get('규격')} 추정장={ex.get('추정장')} → 스코프={r.scope_chapters}")
    if r.status == "matched" or r.item_no:
        print(f"\n   ┌ 대분류 : 제{r.chapter_no}장 {r.chapter}")
        print(f"   │ 소분류 : {r.section_title}")
        print(f"   │ 항목번호: {r.item_no}  {r.item_title}")
        if r.table_hit:
            print(f"   │ 표내위치: {r.table_hit}" + (f"  (규격 {r.spec_hit})" if r.spec_hit else ""))
        print(f"   │ 페이지 : 인쇄 p.{r.print_page} (PDF p.{r.pdf_page})   단위: {r.unit}")
        print(f"   └ 유사도: {r.similarity}  확신도: {r.confidence}")
        if r.evidence:
            print(f"   근거: {r.evidence[:160]}")
        if r.reason:
            print(f"   이유: {r.reason[:160]}")
    if r.alternatives:
        print("   대안:")
        for a in r.alternatives:
            print(f"      - {a['display']}  ({a['similarity']}, 인쇄p.{a['print_page']})")
    if r.xrefs:
        print("   관련: " + ", ".join(f"{x['item_no']} {x['title']}" for x in r.xrefs))
    if r.warnings:
        print("   ⚠ " + " / ".join(r.warnings))
    print(f"   토큰: {r.tokens}  지연: {r.latency_ms}ms")


def main() -> None:
    args = [a for a in sys.argv[1:]]
    use_llm = True
    if "--no-llm" in args:
        use_llm = False
        args.remove("--no-llm")
    if not args:
        print("사용법: python scripts/query.py <품목> [규격]")
        raise SystemExit(1)
    item = args[0]
    spec = args[1] if len(args) > 1 else ""
    m = Matcher()
    print(f"색인: {m.manifest['title']} | leaf {m.manifest['leaf_count']} | {m.manifest['built_at']}")
    show(m.match(item, spec, use_llm_expansion=use_llm, use_llm_judge=use_llm))


if __name__ == "__main__":
    main()
