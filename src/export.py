"""결과 내보내기 (CSV / XLSX) + 엑셀 업로드 파싱."""
from __future__ import annotations

import io

import pandas as pd


def results_to_df(results: list) -> pd.DataFrame:
    return pd.DataFrame([r.to_row() for r in results])


def to_xlsx_bytes(df: pd.DataFrame, sheet_name: str = "매칭결과") -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name=sheet_name)
        ws = xw.sheets[sheet_name]
        widths = {
            "입력품목": 22, "입력규격": 12, "상태": 10, "대분류": 22, "소분류": 20,
            "항목번호": 10, "항목명": 30, "표내위치": 18, "규격매칭": 12, "단위": 8,
            "인쇄페이지": 10, "유사도": 8, "확신도": 8, "근거": 40, "판단이유": 40, "대안": 40,
        }
        for i, col in enumerate(df.columns, start=1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = widths.get(col, 16)
    return buf.getvalue()


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def read_upload(file, sheet_name=0) -> pd.DataFrame:
    """업로드된 엑셀/CSV를 DataFrame으로. 헤더가 없으면 첫 행을 데이터로 취급."""
    name = getattr(file, "name", "").lower()
    if name.endswith(".csv"):
        try:
            return pd.read_csv(file, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, dtype=str, keep_default_na=False, encoding="cp949")
    return pd.read_excel(file, sheet_name=sheet_name, dtype=str).fillna("")


def guess_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    """품목 열 / 규격 열 자동 추정."""
    item_kw = ["품목", "품명", "명칭", "공종", "자재", "내역", "항목", "공사명", "item", "name"]
    spec_kw = ["규격", "사양", "치수", "호칭", "size", "spec"]
    item_col = spec_col = None
    for c in df.columns:
        cl = str(c).lower()
        if item_col is None and any(k in cl for k in item_kw):
            item_col = c
        if spec_col is None and any(k in cl for k in spec_kw):
            spec_col = c
    if item_col is None:
        # 가장 텍스트가 긴 열을 품목 열로 추정
        best, best_len = None, -1
        for c in df.columns:
            avg = df[c].astype(str).str.len().mean()
            if avg > best_len:
                best, best_len = c, avg
        item_col = best
    return item_col, spec_col
