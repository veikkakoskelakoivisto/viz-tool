from typing import Optional

import matplotlib.pyplot as plt
import streamlit as st

from core.data_loader import (
    extract_stats_summary,
    get_excel_sheet_names,
    load_dataframe,
)
from core.plot_engine import (
    CHART_TYPES,
    PlotConfig,
    build_figure,
    figure_to_png_bytes,
)


def main() -> None:
    """Run the modular Streamlit data visualization application."""
    st.set_page_config(page_title="Data Visualization Tool", layout="wide")
    st.title("Data Visualization Tool")
    st.write("Upload a `.csv` or `.xlsx` file to configure, render, and export a Matplotlib chart.")

    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx"],
    )

    if uploaded_file is None:
        st.info("Upload a `.csv` or `.xlsx` file to get started.")
        return

    raw_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name

    selected_sheet: Optional[str] = None
    if file_name.lower().endswith(".xlsx"):
        try:
            sheet_names = get_excel_sheet_names(raw_bytes, file_name)
        except Exception as exc:
            st.error(f"Could not inspect Excel workbook: {exc}")
            return

        if len(sheet_names) > 1:
            selected_sheet = st.sidebar.selectbox("Excel Sheet", sheet_names, index=0)
        elif sheet_names:
            selected_sheet = sheet_names[0]

    try:
        df = load_dataframe(raw_bytes, file_name, sheet_name=selected_sheet)
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
        return

    if df.empty or len(df.columns) == 0:
        st.warning("The uploaded file contains no data or columns.")
        return

    with st.expander("Preview Data", expanded=False):
        st.dataframe(df.head(50), use_container_width=True)

    all_columns = list(df.columns)
    numeric_columns = list(df.select_dtypes(include="number").columns)

    st.sidebar.header("Chart Settings")
    chart_type = st.sidebar.selectbox("Chart Type", CHART_TYPES)
    x_col = st.sidebar.selectbox("X Column", all_columns, index=0)

    y_col: Optional[str] = None
    bins = 20
    if chart_type == "Histogram":
        bins = st.sidebar.slider("Bins", min_value=5, max_value=100, value=20)
        default_title = f"Distribution of {x_col}"
        default_y_label = "Frequency"
    else:
        if not numeric_columns:
            st.warning(
                f"No numeric columns found for {chart_type} Y-axis. "
                "Please upload a dataset with at least one numeric column."
            )
            return
        y_col = st.sidebar.selectbox("Y Column (Numeric)", numeric_columns, index=0)
        default_title = f"{chart_type} Chart: {y_col} vs {x_col}"
        default_y_label = str(y_col)

    st.sidebar.subheader("Labels")
    chart_title = st.sidebar.text_input("Chart Title", value=default_title)
    x_label = st.sidebar.text_input("X-Axis Label", value=str(x_col))
    y_label = st.sidebar.text_input("Y-Axis Label", value=default_y_label)

    config = PlotConfig(
        chart_type=chart_type,
        x_col=x_col,
        y_col=y_col,
        title=chart_title,
        x_label=x_label,
        y_label=y_label,
        bins=bins,
    )

    try:
        fig = build_figure(df, config)
        png_bytes = figure_to_png_bytes(fig)
        st.pyplot(fig)
        plt.close(fig)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.download_button(
        label="Download Chart (PNG)",
        data=png_bytes,
        file_name="chart.png",
        mime="image/png",
    )

    stats_summary = extract_stats_summary(df, x_col=x_col, y_col=y_col)
    # Future AI integration hook:
    # interpreter = GraphInterpreter()
    # insights = interpreter.interpret(stats_summary=stats_summary, png_bytes=png_bytes)
    # st.markdown(insights)
    _ = stats_summary


if __name__ == "__main__":
    main()
