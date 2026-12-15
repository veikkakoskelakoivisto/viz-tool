import io
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

CHART_TYPES = ("Line", "Bar", "Scatter", "Histogram")


def load_data(uploaded_file) -> pd.DataFrame:
    """Load an uploaded CSV or Excel file into a pandas DataFrame."""
    file_name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    buffer = io.BytesIO(raw_bytes)

    if file_name.endswith(".csv"):
        return pd.read_csv(buffer)
    if file_name.endswith(".xlsx"):
        return pd.read_excel(buffer, engine="openpyxl")
    if file_name.endswith(".xls"):
        return pd.read_excel(buffer)

    raise ValueError(f"Unsupported file format: {uploaded_file.name}")


def build_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: Optional[str],
    title: str,
    x_label: str,
    y_label: str,
    bins: int = 20,
) -> plt.Figure:
    """Create and return a Matplotlib figure for the requested chart configuration."""
    fig, ax = plt.subplots(figsize=(9, 5))

    if chart_type == "Histogram":
        series = pd.to_numeric(df[x_col], errors="coerce").dropna()
        if series.empty:
            plt.close(fig)
            raise ValueError(f"Column '{x_col}' does not contain numeric values for a histogram.")
        ax.hist(series, bins=bins, edgecolor="black", alpha=0.8)
    else:
        if y_col is None:
            plt.close(fig)
            raise ValueError(f"A Y column is required for {chart_type} charts.")

        plot_df = df[[x_col, y_col]].dropna()
        if plot_df.empty:
            plt.close(fig)
            raise ValueError(f"No non-empty rows found for '{x_col}' and '{y_col}'.")

        x_vals = plot_df[x_col]
        y_vals = pd.to_numeric(plot_df[y_col], errors="coerce")
        if y_vals.isna().all():
            plt.close(fig)
            raise ValueError(f"Y column '{y_col}' must contain numeric values for a {chart_type} chart.")

        valid_mask = y_vals.notna()
        x_vals = x_vals[valid_mask]
        y_vals = y_vals[valid_mask]

        if chart_type == "Line":
            ax.plot(x_vals, y_vals, marker="o", linewidth=2)
        elif chart_type == "Bar":
            ax.bar(x_vals.astype(str), y_vals)
            if len(x_vals) > 6:
                ax.tick_params(axis="x", rotation=45)
        elif chart_type == "Scatter":
            ax.scatter(x_vals, y_vals, alpha=0.8)

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def main() -> None:
    """Run the Streamlit data visualization prototype."""
    st.set_page_config(page_title="Data Visualization Prototype", layout="wide")
    st.title("Data Visualization Prototype")
    st.write("Upload a CSV or Excel file to configure and render a Matplotlib chart.")

    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
    )

    if uploaded_file is None:
        st.info("Upload a `.csv`, `.xlsx`, or `.xls` file to get started.")
        return

    try:
        df = load_data(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
        return

    if df.empty or len(df.columns) == 0:
        st.warning("The uploaded file contains no data or columns.")
        return

    with st.expander("Preview Data", expanded=False):
        st.dataframe(df.head(50), use_container_width=True)

    columns = list(df.columns)

    st.sidebar.header("Chart Settings")
    chart_type = st.sidebar.selectbox("Chart Type", CHART_TYPES)

    x_col = st.sidebar.selectbox("X Column", columns, index=0)

    y_col: Optional[str] = None
    bins = 20
    if chart_type == "Histogram":
        bins = st.sidebar.slider("Bins", min_value=5, max_value=100, value=20)
        default_title = f"Distribution of {x_col}"
        default_y_label = "Frequency"
    else:
        default_y_index = 1 if len(columns) > 1 else 0
        y_col = st.sidebar.selectbox("Y Column", columns, index=default_y_index)
        default_title = f"{chart_type} Chart: {y_col} vs {x_col}"
        default_y_label = str(y_col)

    st.sidebar.subheader("Labels")
    chart_title = st.sidebar.text_input("Chart Title", value=default_title)
    x_label = st.sidebar.text_input("X-Axis Label", value=str(x_col))
    y_label = st.sidebar.text_input("Y-Axis Label", value=default_y_label)

    try:
        fig = build_chart(
            df=df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            title=chart_title,
            x_label=x_label,
            y_label=y_label,
            bins=bins,
        )
        st.pyplot(fig)
        plt.close(fig)
    except ValueError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
