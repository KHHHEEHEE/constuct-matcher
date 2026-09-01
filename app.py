"""전기공사 표준품셈 항목 매칭 — Streamlit UI.

  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import export  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.pipeline import Matcher  # noqa: E402

st.set_page_config(page_title="전기품셈 항목 찾기", page_icon="⚡", layout="wide")

# 메인 화면 입력 예시 — 비정형 현장 용어가 통하는지 바로 보여주는 것이 목적
EXAMPLES = [
    ("후렉시블", "22", "현장 약어 → 5-1 전선관배관 (표 열: 가요전선관)"),
    ("CD관 배관", "", "약어 → 합성수지제가요전선관"),
    ("LED 보안등", "50W", "품목+규격 → 5-26-3"),
    ("교통신호등 차량철주", "φ200×8m", "표 안의 품명으로 찾기"),
    ("아웃렛 박스", "", "현장 용어 → 풀박스/시스템박스"),
    ("서지보호기", "", "약어(SPD)도 인식"),
    ("케이블트레이 내진버팀대", "", "긴 품명"),
    ("접지봉", "3본연결", "규격이 표 안에 있는 경우"),
    ("자가발전기 설치", "", "표제어 직접 일치"),
    ("5-26-3", "", "항목번호 직접 조회"),
]

CONF_COLOR = {"high": "#1a7f37", "medium": "#9a6700", "low": "#b35900"}
STATUS_BADGE = {
    "matched": ("✅", "#1a7f37", "매칭"),
    "ambiguous": ("🟡", "#9a6700", "확정 보류"),
    "not_found": ("❌", "#b42318", "품셈에 없음"),
}


@st.cache_resource(show_spinner="색인 로딩…")
def load_matcher():
    return Matcher()


def _html(*parts: str) -> str:
    """Streamlit markdown 은 4칸 이상 들여쓰기를 코드블록으로 해석한다.
    HTML 을 한 줄로 합쳐서 넘긴다."""
    return "".join(p.strip() for p in parts)


def render_result(r, key_prefix: str = "") -> None:
    icon, color, label = STATUS_BADGE.get(r.status, ("?", "#666", r.status))

    if r.item_no:
        extras = []
        if r.table_hit:
            extras.append(f"표 내 위치: <b>{r.table_hit}</b>")
        if r.spec_hit:
            extras.append(f"규격: <b>{r.spec_hit}</b>")
        if r.unit:
            extras.append(f"단위: {r.unit}")
        st.markdown(
            _html(
                f'<div style="border:1px solid #ddd;border-left:5px solid {color};',
                'border-radius:8px;padding:14px 18px;margin:6px 0;background:#fafafa">',
                f'<div style="font-size:13px;color:#666">{icon} {label} · 유사도 <b>{r.similarity}</b> · ',
                f'<span style="color:{CONF_COLOR.get(r.confidence, "#666")}">확신도 {r.confidence}</span></div>',
                f'<div style="font-size:13px;color:#444;margin-top:6px">대분류 <b>제{r.chapter_no}장 ',
                f'{r.chapter}</b> &nbsp;›&nbsp; 소분류 <b>{r.section_title}</b></div>',
                '<div style="font-size:26px;font-weight:700;margin:6px 0 2px 0">',
                f'{r.item_no} &nbsp; {r.item_title}</div>',
                f'<div style="font-size:14px;color:#333">{" &nbsp;·&nbsp; ".join(extras)}</div>',
                f'<div style="font-size:13px;color:#666;margin-top:6px">📖 인쇄 p.<b>{r.print_page}</b>',
                f' (PDF p.{r.pdf_page})</div></div>',
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            _html(
                f'<div style="border:1px solid #ddd;border-left:5px solid {color};',
                'border-radius:8px;padding:14px 18px;background:#fafafa">',
                f'<div style="font-size:18px;font-weight:600">{icon} {label}</div>',
                f'<div style="font-size:13px;color:#555;margin-top:4px">{r.reason or ""}</div></div>',
            ),
            unsafe_allow_html=True,
        )

    for w in r.warnings:
        st.warning(w, icon="⚠️")

    if r.evidence:
        st.markdown(f"**근거 (원문 인용)** — {r.evidence}")
    if r.reason and r.item_no:
        st.caption(f"판단: {r.reason}")

    c1, c2 = st.columns([1, 1])
    with c1:
        if r.alternatives:
            st.markdown("**다른 후보**")
            for a in r.alternatives:
                st.markdown(
                    f"- `{a['item_no']}` {a['display'].split('› ')[-1]}"
                    f" <span style='color:#888'>({a['similarity']} · 인쇄 p.{a['print_page']})</span>",
                    unsafe_allow_html=True,
                )
    with c2:
        if r.xrefs:
            st.markdown("**같이 봐야 하는 항목** (원문 상호참조)")
            for x in r.xrefs:
                st.markdown(f"- `{x['item_no']}` {x['title']}")

    with st.expander("용어 확장 내역 (비정형 용어 → 품셈 표준어)"):
        ex = r.expansion
        st.write(
            {
                "표준어 추정": ex.get("표준어추정"),
                "동의어": ex.get("동의어"),
                "규격 파싱": ex.get("규격"),
                "작업 성격": ex.get("작업"),
                "추정 장": ex.get("추정장"),
                "확장 출처": ex.get("출처"),
                "검색 스코프(장)": r.scope_chapters,
            }
        )
    if r.notes:
        with st.expander("【해설】 전문"):
            for i, n in enumerate(r.notes, 1):
                st.markdown(f"{i}. {n}")
    if r.raw_text:
        with st.expander("품셈 원문 (표 포함 · 추출 원본)"):
            st.text(r.raw_text[:4000])
    st.caption(f"토큰 {r.tokens} · 지연 {r.latency_ms}ms")


# ─────────────────────────── 사이드바
st.sidebar.title("⚡ 전기품셈 매칭")
try:
    matcher = load_matcher()
    mf = matcher.manifest
    st.sidebar.success(f"**{mf['title']}**")
    st.sidebar.caption(
        f"검색단위 {mf['leaf_count']}개 · 상세청크 {mf['chunk_count']}개\n\n"
        f"색인 {mf['built_at']}"
    )
    with st.sidebar.expander("색인 상세"):
        rep = mf["report"]
        st.write(
            {
                "페이지": mf["pages"],
                "장별 검색단위": rep["chapters"],
                "자동추출 동의어": mf["auto_synonym_count"],
                "중복 해소": len(rep["duplicates_resolved"]),
                "LLM": mf["llm_model"],
                "임베딩": mf["embedding_model"],
            }
        )
except FileNotFoundError as e:
    st.sidebar.error(str(e))
    st.error(
        "색인이 없습니다. 터미널에서 먼저 색인을 만들어 주세요:\n\n"
        "```\npython scripts/build_index.py uploads/elec2026.pdf\n```"
    )
    st.stop()

s = get_settings()
prof = matcher.profile

st.sidebar.divider()
st.sidebar.subheader("검색 옵션")
ch_names = {n: f"제{n}장 {prof.chapter_name(n)}" for n in sorted(prof.chapters)}
picked = st.sidebar.multiselect(
    "대분류(장) 한정",
    options=list(ch_names),
    format_func=lambda n: ch_names[n],
    help="비우면 자동 라우팅",
)
use_llm_expansion = st.sidebar.toggle(
    "LLM 용어 확장", value=True, help=f"{s.llm_model} 이 현장 용어를 품셈 표준어로 번역"
)
use_llm_judge = st.sidebar.toggle("LLM 판정", value=True)
include_ref = st.sidebar.toggle(
    "제1장 적용기준 포함", value=False, help="할증률·손료 등 '규정' 항목까지 검색"
)

# ─────────────────────────── 본문
st.title("전기공사 표준품셈 항목 찾기")
st.caption(
    "현장에서 쓰는 대로 입력하세요. 품셈 표제어를 몰라도 됩니다. "
    "**대분류 → 소분류 → 항목번호**로 찾아드립니다."
)

tab1, tab2, tab3 = st.tabs(["🔍 검색 (타이핑)", "📗 엑셀 업로드", "📋 여러 줄 붙여넣기"])

# ── 탭 1 : 타이핑
with tab1:
    if "q_item" not in st.session_state:
        st.session_state.q_item = ""
        st.session_state.q_spec = ""

    st.markdown("**입력 예시** — 눌러보세요")
    cols = st.columns(5)
    for i, (ex_item, ex_spec, desc) in enumerate(EXAMPLES):
        with cols[i % 5]:
            lbl = ex_item + (f"  {ex_spec}" if ex_spec else "")
            if st.button(lbl, key=f"ex{i}", help=desc, use_container_width=True):
                st.session_state.q_item = ex_item
                st.session_state.q_spec = ex_spec
                st.session_state.run = True

    c1, c2, c3 = st.columns([3, 2, 1])
    with c1:
        item = st.text_input("품목", key="q_item", placeholder="예: 후렉시블 / CD관 / 아웃렛 박스")
    with c2:
        spec = st.text_input("규격 (선택)", key="q_spec", placeholder="예: 22 / 50W / φ200×8m")
    with c3:
        st.write("")
        go = st.button("찾기", type="primary", use_container_width=True)

    if go or st.session_state.get("run"):
        st.session_state.run = False
        if not item.strip():
            st.info("품목을 입력하세요.")
        else:
            with st.spinner("품셈에서 찾는 중…"):
                r = matcher.match(
                    item,
                    spec,
                    include_reference=include_ref,
                    force_chapters=picked or None,
                    use_llm_expansion=use_llm_expansion,
                    use_llm_judge=use_llm_judge,
                )
            render_result(r)

# ── 탭 2 : 엑셀 업로드
with tab2:
    st.markdown(
        "견적서 엑셀을 올리면 **품목·규격 열을 자동으로 찾아** 행마다 매칭하고, "
        "결과 열을 붙여 다시 내려줍니다."
    )
    up = st.file_uploader("엑셀(.xlsx/.xls) 또는 CSV", type=["xlsx", "xls", "csv"])
    if up:
        try:
            df = export.read_upload(up)
        except Exception as e:  # noqa: BLE001
            st.error(f"파일을 읽을 수 없습니다: {e}")
            df = None
        if df is not None and len(df):
            st.caption(f"{len(df)}행 · {len(df.columns)}열")
            st.dataframe(df.head(8), use_container_width=True, height=240)

            gi, gs = export.guess_columns(df)
            c1, c2, c3 = st.columns([2, 2, 1])
            with c1:
                item_col = st.selectbox(
                    "품목 열", list(df.columns), index=list(df.columns).index(gi) if gi in df.columns else 0
                )
            with c2:
                opts = ["(없음)"] + list(df.columns)
                spec_col = st.selectbox(
                    "규격 열", opts, index=opts.index(gs) if gs in opts else 0
                )
            with c3:
                st.write("")
                limit = st.number_input(
                    "최대 행", 1, s.max_batch_rows, min(len(df), s.max_batch_rows)
                )

            if st.button("일괄 매칭 실행", type="primary"):
                rows = []
                sub = df.head(int(limit))
                for _, row in sub.iterrows():
                    it = str(row[item_col]).strip()
                    sp = str(row[spec_col]).strip() if spec_col != "(없음)" else ""
                    rows.append((it, sp))
                bar = st.progress(0.0, text="시작…")
                results = matcher.match_batch(
                    rows,
                    progress=lambda f, t: bar.progress(min(f, 1.0), text=f"매칭 {t}"),
                    include_reference=include_ref,
                    force_chapters=picked or None,
                    use_llm_expansion=use_llm_expansion,
                    use_llm_judge=use_llm_judge,
                )
                bar.empty()
                res_df = export.results_to_df(results)
                merged = pd.concat(
                    [sub.reset_index(drop=True), res_df.drop(columns=["입력품목", "입력규격"])],
                    axis=1,
                )
                n_ok = sum(1 for r in results if r.status == "matched")
                st.success(
                    f"{len(results)}건 처리 · 매칭 {n_ok} · 보류 "
                    f"{sum(1 for r in results if r.status=='ambiguous')} · 없음 "
                    f"{sum(1 for r in results if r.status=='not_found')}"
                )
                st.dataframe(merged, use_container_width=True, height=420)
                c1, c2 = st.columns(2)
                c1.download_button(
                    "📥 엑셀 다운로드",
                    export.to_xlsx_bytes(merged),
                    file_name="품셈매칭결과.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
                c2.download_button(
                    "📥 CSV 다운로드",
                    export.to_csv_bytes(merged),
                    file_name="품셈매칭결과.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

# ── 탭 3 : 여러 줄 붙여넣기
with tab3:
    st.markdown("한 줄에 한 품목. 규격은 탭 또는 쉼표로 구분하면 규격으로 인식합니다.")
    txt = st.text_area(
        "견적 항목",
        height=200,
        placeholder="후렉시블\t22\nLED 보안등, 50W\n케이블트레이 내진버팀대\n아웃렛 박스",
    )
    if st.button("일괄 매칭", type="primary", key="batch_text"):
        lines = [l.strip() for l in txt.splitlines() if l.strip()][: s.max_batch_rows]
        if not lines:
            st.info("항목을 입력하세요.")
        else:
            rows = []
            for l in lines:
                parts = [p.strip() for p in l.replace("\t", ",").split(",")]
                rows.append((parts[0], parts[1] if len(parts) > 1 else ""))
            bar = st.progress(0.0, text="시작…")
            results = matcher.match_batch(
                rows,
                progress=lambda f, t: bar.progress(min(f, 1.0), text=f"매칭 {t}"),
                include_reference=include_ref,
                force_chapters=picked or None,
                use_llm_expansion=use_llm_expansion,
                use_llm_judge=use_llm_judge,
            )
            bar.empty()
            res_df = export.results_to_df(results)
            st.dataframe(res_df, use_container_width=True, height=420)
            c1, c2 = st.columns(2)
            c1.download_button(
                "📥 엑셀 다운로드",
                export.to_xlsx_bytes(res_df),
                file_name="품셈매칭결과.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
            c2.download_button(
                "📥 CSV 다운로드",
                export.to_csv_bytes(res_df),
                file_name="품셈매칭결과.csv",
                mime="text/csv",
                use_container_width=True,
            )
            with st.expander("건별 상세 보기"):
                for r in results:
                    st.markdown(f"---\n**입력: {r.query}** {('/ ' + r.spec) if r.spec else ''}")
                    render_result(r)
