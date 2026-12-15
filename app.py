from typing import Optional

import streamlit as st

from core.data_loader import (
    extract_stats_summary,
    get_excel_sheet_names,
    load_dataframe,
)
from core.plot_engine import (
    CHART_TYPES,
    LEGEND_POSITIONS,
    PLOTLY_THEMES,
    PlotConfig,
    build_figure,
    figure_to_png_bytes,
)

EXPORT_SIZE_PRESETS = {
    "16:9 Widescreen (1200×675)": (1200, 675),
    "4:3 Standard (1000×750)": (1000, 750),
    "1:1 Square (900×900)": (900, 900),
}


def main() -> None:
    """Run the modular Streamlit data visualization application."""
    st.set_page_config(page_title="Data Visualization Tool", layout="wide")
    st.title("Data Visualization Tool")
    st.write("Upload a `.csv` or `.xlsx` file to configure, render, and export an interactive Plotly chart.")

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
    theme = st.sidebar.selectbox("Theme", PLOTLY_THEMES, index=0)
    legend_position = st.sidebar.selectbox("Legend Position", LEGEND_POSITIONS, index=0)
    x_col = st.sidebar.selectbox("X Column", all_columns, index=0)

    y_col: Optional[str] = None
    y2_col: Optional[str] = None
    color_col: Optional[str] = None
    show_trendline = False
    show_r2 = False
    show_equation = False
    bins = 20
    primary_color = "#3b82f6"
    trendline_color = "#ef4444"
    marker_size = 8

    if chart_type == "Histogram":
        bins = st.sidebar.slider("Bins", min_value=5, max_value=100, value=20)
        primary_color = st.sidebar.color_picker("Data Color", value=primary_color)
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

        color_options = ["None"] + all_columns
        selected_color = st.sidebar.selectbox("Color / Group By (Optional)", color_options, index=0)
        color_col = None if selected_color == "None" else selected_color

        if color_col is None:
            primary_color = st.sidebar.color_picker("Data Color", value=primary_color)

        if chart_type in ("Line", "Bar") and color_col is None:
            secondary_options = ["None"] + [col for col in numeric_columns if col != y_col]
            selected_y2 = st.sidebar.selectbox("Secondary Y-Axis (Optional)", secondary_options, index=0)
            y2_col = None if selected_y2 == "None" else selected_y2
        elif chart_type == "Scatter":
            show_trendline = st.sidebar.checkbox("Show Trendline", value=False)
            if show_trendline:
                show_r2 = st.sidebar.checkbox("Show R²", value=False)
                show_equation = st.sidebar.checkbox("Show Equation", value=False)
                trendline_color = st.sidebar.color_picker("Trendline Color", value=trendline_color)

        if chart_type in ("Line", "Scatter"):
            marker_size = st.sidebar.slider("Point Size / Line Width", min_value=2, max_value=20, value=8)

        default_title = f"{chart_type} Chart: {y_col} vs {x_col}"
        default_y_label = str(y_col)

    st.sidebar.subheader("Axes & Scale")
    log_x = st.sidebar.checkbox("Log X-Axis", value=False)
    log_y = st.sidebar.checkbox("Log Y-Axis", value=False)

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
        y2_col=y2_col,
        color_col=color_col,
        show_trendline=show_trendline,
        show_r2=show_r2,
        show_equation=show_equation,
        theme=theme,
        legend_position=legend_position,
        primary_color=primary_color,
        trendline_color=trendline_color,
        marker_size=marker_size,
        log_x=log_x,
        log_y=log_y,
    )

    try:
        fig = build_figure(df, config)
        st.plotly_chart(fig, use_container_width=True, theme=None)
    except ValueError as exc:
        st.error(str(exc))
        return

    export_preset = st.selectbox(
        "Export Size",
        list(EXPORT_SIZE_PRESETS.keys()),
        index=0,
    )
    export_width, export_height = EXPORT_SIZE_PRESETS[export_preset]
    png_bytes = figure_to_png_bytes(fig, width=export_width, height=export_height)
    html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")

    col_png, col_html = st.columns(2)
    with col_png:
        st.download_button(
            label="Download Chart (PNG)",
            data=png_bytes,
            file_name="chart.png",
            mime="image/png",
        )
    with col_html:
        st.download_button(
            label="Download Interactive (HTML)",
            data=html_bytes,
            file_name="chart.html",
            mime="text/html",
        )

    stats_summary = extract_stats_summary(df, x_col=x_col, y_col=y_col)
    # Future AI integration hook:
    # interpreter = GraphInterpreter()
    # insights = interpreter.interpret(stats_summary=stats_summary, png_bytes=png_bytes)
    # st.markdown(insights)
    _ = stats_summary


if __name__ == "__main__":
    main()
