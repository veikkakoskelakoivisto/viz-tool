import io
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def get_excel_sheet_names(raw_bytes: bytes, file_name: str) -> List[str]:
    """Return sheet names for an uploaded .xlsx workbook."""
    if not file_name.lower().endswith(".xlsx"):
        return []
    with pd.ExcelFile(io.BytesIO(raw_bytes), engine="openpyxl") as workbook:
        return list(workbook.sheet_names)


@st.cache_data(show_spinner=False)
def load_dataframe(
    raw_bytes: bytes,
    file_name: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """Load a .csv or .xlsx file from raw bytes, strip column whitespace, and return a DataFrame."""
    lower_name = file_name.lower()
    buffer = io.BytesIO(raw_bytes)

    if lower_name.endswith(".csv"):
        df = pd.read_csv(buffer, sep=None, engine="python")
    elif lower_name.endswith(".xlsx"):
        target_sheet = sheet_name if sheet_name is not None else 0
        df = pd.read_excel(buffer, sheet_name=target_sheet, engine="openpyxl")
    else:
        raise ValueError(f"Unsupported file format: {file_name}. Please upload a .csv or .xlsx file.")

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def extract_stats_summary(
    df: pd.DataFrame,
    x_col: str,
    y_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract basic min/max/mean/correlation metrics as a dict for future AI integration."""
    summary: Dict[str, Any] = {
        "row_count": int(len(df)),
        "x_col": x_col,
        "y_col": y_col,
    }

    x_numeric = pd.to_numeric(df[x_col], errors="coerce").dropna()
    if not x_numeric.empty:
        summary["x_stats"] = {
            "min": float(x_numeric.min()),
            "max": float(x_numeric.max()),
            "mean": float(x_numeric.mean()),
        }

    if y_col is not None and y_col in df.columns:
        y_numeric = pd.to_numeric(df[y_col], errors="coerce").dropna()
        if not y_numeric.empty:
            summary["y_stats"] = {
                "min": float(y_numeric.min()),
                "max": float(y_numeric.max()),
                "mean": float(y_numeric.mean()),
            }

        paired = pd.DataFrame(
            {
                "x": pd.to_numeric(df[x_col], errors="coerce"),
                "y": pd.to_numeric(df[y_col], errors="coerce"),
            }
        ).dropna()
        if len(paired) >= 2 and paired["x"].nunique() > 1 and paired["y"].nunique() > 1:
            summary["correlation"] = float(paired["x"].corr(paired["y"]))
        else:
            summary["correlation"] = None

    return summary
