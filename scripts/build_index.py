"""색인 빌드 CLI.

  python scripts/build_index.py "C:/path/to/2026_전기표준품셈.pdf"
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

from src.config import get_settings  # noqa: E402
from src.ingest import indexer  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        print("사용법: python scripts/build_index.py <PDF경로> [프로파일명]")
        raise SystemExit(1)
    pdf = sys.argv[1]
    s = get_settings()
    if len(sys.argv) > 2:
        s.active_profile = sys.argv[2]
    profile = s.profile()

    print(f"문서: {profile.title}  ({profile.doc_id})")
    print(f"모델: LLM={s.llm_model} / EMB={s.embedding_model}")
    print(f"PDF : {pdf}\n")

    def progress(msg: str, frac: float) -> None:
        bar = "█" * int(frac * 30)
        print(f"\r[{bar:<30}] {frac*100:5.1f}%  {msg:<40}", end="", flush=True)

    m = indexer.build(pdf, s, profile, progress)
    print("\n\n=== 색인 검증 리포트 ===")
    r = m["report"]
    print(f"페이지                 : {m['pages']}")
    print(f"검색단위(leaf)         : {m['leaf_count']}")
    print(f"상세 청크              : {m['chunk_count']}")
    print(f"헤딩 후보              : {r['heading_candidates']} (폰트·제목 배제 {r['heading_rejected_font_or_title']})")
    print(f"중복 해소              : {len(r['duplicates_resolved'])}건")
    for d in r["duplicates_resolved"]:
        print(f"   - {d['item_no']} p.{d['pdf_page']} → 채택 p.{d['kept_page']} ({d['title'][:24]})")
    print(f"단조성 경고            : {r['monotonic_warnings']}")
    print(f"제1장(is_reference)    : {r['reference_items']} / 참고품 {r['advisory_items']}")
    print(f"해설 없는 항목         : {r['items_without_notes']}")
    print(f"표라벨 없는 항목       : {r['items_without_labels']}")
    print(f"자동 추출 동의어       : {m['auto_synonym_count']}쌍")
    print("\n장별 검색단위:")
    for ch, n in sorted(r["chapters"].items(), key=lambda t: int(t[0])):
        print(f"   제{ch}장 {profile.chapter_name(int(ch)):<28} {n}")
    print(f"\n소요: {m['elapsed_sec']}초 → {s.doc_index_dir(profile.doc_id)}")


if __name__ == "__main__":
    main()
