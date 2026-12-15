from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CHART_TYPES = ("Line", "Bar", "Scatter", "Histogram")
PLOTLY_THEMES = (
    "plotly_white",
    "plotly_dark",
    "ggplot2",
    "seaborn",
    "simple_white",
)
LEGEND_POSITIONS = (
    "Top (Horizontal)",
    "Bottom (Horizontal)",
    "Right",
    "Inside Top-Left",
    "Hidden",
)

SECONDARY_COLOR = "#ff7f0e"


@dataclass
class PlotConfig:
    """Configuration for generating a Plotly chart."""

    chart_type: str
    x_col: str
    y_col: str | None
    title: str
    x_label: str
    y_label: str
    bins: int = 20
    y2_col: str | None = None
    color_col: str | None = None
    show_trendline: bool = False
    show_r2: bool = False
    show_equation: bool = False
    theme: str = "plotly_white"
    legend_position: str = "Top (Horizontal)"
    primary_color: str = "#3b82f6"
    trendline_color: str = "#ef4444"
    marker_size: int = 8
    log_x: bool = False
    log_y: bool = False


def _apply_legend_and_axes(
    fig: go.Figure,
    config: PlotConfig,
    is_subplot: bool = False,
) -> None:
    """Apply legend positioning and optional logarithmic axis scaling."""
    legend_map = {
        "Top (Horizontal)": {
            "showlegend": True,
            "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        },
        "Bottom (Horizontal)": {
            "showlegend": True,
            "legend": {"orientation": "h", "yanchor": "top", "y": -0.2, "xanchor": "left", "x": 0},
        },
        "Right": {
            "showlegend": True,
            "legend": {"orientation": "v", "yanchor": "top", "y": 1, "xanchor": "left", "x": 1.02},
        },
        "Inside Top-Left": {
            "showlegend": True,
            "legend": {
                "x": 0.02,
                "y": 0.98,
                "xanchor": "left",
                "yanchor": "top",
                "bgcolor": "rgba(0,0,0,0.4)",
            },
        },
        "Hidden": {
            "showlegend": False,
        },
    }

    legend_kwargs = legend_map.get(config.legend_position, legend_map["Top (Horizontal)"])
    fig.update_layout(**legend_kwargs)

    if config.log_x:
        fig.update_xaxes(type="log")
    if config.log_y:
        if is_subplot:
            fig.update_yaxes(type="log", secondary_y=False)
        else:
            fig.update_yaxes(type="log")


def _add_scatter_trendline(
    fig: go.Figure,
    x_series: pd.Series,
    y_series: pd.Series,
    trendline_color: str,
    show_r2: bool = False,
    show_equation: bool = False,
) -> None:
    """Compute a linear regression fit and optional R^2 / equation, then overlay the trendline."""
    trend_df = pd.DataFrame(
        {
            "x": pd.to_numeric(x_series, errors="coerce"),
            "y": pd.to_numeric(y_series, errors="coerce"),
        }
    ).dropna()

    if len(trend_df) < 2:
        raise ValueError("At least two numeric data points are required to compute a trendline.")

    x_arr = trend_df["x"].to_numpy(dtype=float)
    y_arr = trend_df["y"].to_numpy(dtype=float)

    if np.all(x_arr == x_arr[0]) or np.all(y_arr == y_arr[0]):
        raise ValueError("Trendline requires variance in both X and Y numeric values.")

    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    r2 = float(np.corrcoef(x_arr, y_arr)[0, 1] ** 2)

    x_line = np.array([x_arr.min(), x_arr.max()], dtype=float)
    y_line = slope * x_line + intercept

    label_parts: list[str] = []
    if show_equation:
        sign = "+" if intercept >= 0 else "-"
        label_parts.append(f"y = {slope:.2f}x {sign} {abs(intercept):.2f}")
    if show_r2:
        label_parts.append(f"R² = {r2:.3f}")

    trace_name = f"Trendline ({', '.join(label_parts)})" if label_parts else "Trendline"

    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=trace_name,
            line={"color": trendline_color, "width": 2, "dash": "dash"},
        )
    )


def build_figure(df: pd.DataFrame, config: PlotConfig) -> go.Figure:
    """Build and return a Plotly Figure for the requested chart configuration."""
    if config.chart_type == "Histogram":
        series = pd.to_numeric(df[config.x_col], errors="coerce").dropna()
        if series.empty:
            raise ValueError(
                f"Column '{config.x_col}' does not contain numeric values for a histogram."
            )
        fig = go.Figure(
            data=[
                go.Histogram(
                    x=series,
                    nbinsx=config.bins,
                    name=config.x_col,
                    marker={"color": config.primary_color, "line": {"color": "white", "width": 1}},
                )
            ]
        )
        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            template=config.theme,
        )
        _apply_legend_and_axes(fig, config, is_subplot=False)
        return fig

    if config.y_col is None:
        raise ValueError(f"A Y column is required for {config.chart_type} charts.")

    use_color_grouping = (
        config.chart_type in ("Line", "Bar", "Scatter") and config.color_col is not None
    )
    has_secondary = (
        config.chart_type in ("Line", "Bar")
        and config.y2_col is not None
        and not use_color_grouping
    )

    selected_cols = [config.x_col, config.y_col]
    if has_secondary and config.y2_col is not None:
        selected_cols.append(config.y2_col)
    if use_color_grouping and config.color_col is not None and config.color_col not in selected_cols:
        selected_cols.append(config.color_col)

    plot_df = df[selected_cols].copy()
    plot_df[config.y_col] = pd.to_numeric(plot_df[config.y_col], errors="coerce")
    if has_secondary and config.y2_col is not None:
        plot_df[config.y2_col] = pd.to_numeric(plot_df[config.y2_col], errors="coerce")

    plot_df = plot_df.dropna(subset=[config.x_col, config.y_col])
    if plot_df.empty:
        raise ValueError(
            f"No valid numeric rows found for '{config.x_col}' and '{config.y_col}'."
        )

    x_vals = plot_df[config.x_col]
    y_vals = plot_df[config.y_col]
    line_width = max(1, config.marker_size // 2)

    if config.chart_type in ("Line", "Bar"):
        fig = make_subplots(specs=[[{"secondary_y": True}]])

        if use_color_grouping and config.color_col is not None:
            group_keys = plot_df[config.color_col].fillna("N/A").astype(str)
            for group_name, grp in plot_df.groupby(group_keys, sort=False):
                if config.chart_type == "Line":
                    fig.add_trace(
                        go.Scatter(
                            x=grp[config.x_col],
                            y=grp[config.y_col],
                            mode="lines+markers",
                            name=str(group_name),
                            line={"width": line_width},
                            marker={"size": config.marker_size},
                        ),
                        secondary_y=False,
                    )
                else:
                    fig.add_trace(
                        go.Bar(
                            x=grp[config.x_col].astype(str),
                            y=grp[config.y_col],
                            name=str(group_name),
                        ),
                        secondary_y=False,
                    )
            if config.chart_type == "Bar":
                fig.update_layout(barmode="group")
        elif config.chart_type == "Line":
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    name=str(config.y_col),
                    line={"color": config.primary_color, "width": line_width},
                    marker={"color": config.primary_color, "size": config.marker_size},
                ),
                secondary_y=False,
            )
            if has_secondary and config.y2_col is not None:
                y2_df = plot_df[[config.x_col, config.y2_col]].dropna()
                fig.add_trace(
                    go.Scatter(
                        x=y2_df[config.x_col],
                        y=y2_df[config.y2_col],
                        mode="lines+markers",
                        name=str(config.y2_col),
                        line={"color": SECONDARY_COLOR, "width": line_width},
                        marker={"color": SECONDARY_COLOR, "size": config.marker_size},
                    ),
                    secondary_y=True,
                )
        else:
            fig.add_trace(
                go.Bar(
                    x=x_vals.astype(str),
                    y=y_vals,
                    name=str(config.y_col),
                    marker_color=config.primary_color,
                    offsetgroup=0,
                ),
                secondary_y=False,
            )
            if has_secondary and config.y2_col is not None:
                y2_df = plot_df[[config.x_col, config.y2_col]].dropna()
                fig.add_trace(
                    go.Bar(
                        x=y2_df[config.x_col].astype(str),
                        y=y2_df[config.y2_col],
                        name=str(config.y2_col),
                        marker_color=SECONDARY_COLOR,
                        offsetgroup=1,
                    ),
                    secondary_y=True,
                )
                fig.update_layout(barmode="group")

        fig.update_yaxes(title_text=config.y_label, secondary_y=False)
        if has_secondary and config.y2_col is not None:
            fig.update_yaxes(title_text=str(config.y2_col), secondary_y=True)

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            template=config.theme,
        )
        _apply_legend_and_axes(fig, config, is_subplot=True)
    elif config.chart_type == "Scatter":
        fig = go.Figure()
        if use_color_grouping and config.color_col is not None:
            group_keys = plot_df[config.color_col].fillna("N/A").astype(str)
            for group_name, grp in plot_df.groupby(group_keys, sort=False):
                fig.add_trace(
                    go.Scatter(
                        x=grp[config.x_col],
                        y=grp[config.y_col],
                        mode="markers",
                        name=str(group_name),
                        marker={"size": config.marker_size, "opacity": 0.8},
                    )
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers",
                    name=str(config.y_col),
                    marker={"color": config.primary_color, "size": config.marker_size, "opacity": 0.8},
                )
            )

        if config.show_trendline:
            _add_scatter_trendline(
                fig,
                x_vals,
                y_vals,
                trendline_color=config.trendline_color,
                show_r2=config.show_r2,
                show_equation=config.show_equation,
            )

        fig.update_layout(
            title=config.title,
            xaxis_title=config.x_label,
            yaxis_title=config.y_label,
            template=config.theme,
        )
        _apply_legend_and_axes(fig, config, is_subplot=False)
    else:
        raise ValueError(f"Unsupported chart type: {config.chart_type}")

    if pd.api.types.is_datetime64_any_dtype(x_vals) or (
        not pd.api.types.is_numeric_dtype(x_vals) and len(x_vals) > 6
    ):
        fig.update_xaxes(tickangle=-45)

    return fig


def figure_to_png_bytes(
    fig: go.Figure,
    width: int = 1200,
    height: int = 675,
) -> bytes:
    """Serialize a Plotly Figure to high-resolution PNG bytes."""
    return fig.to_image(format="png", width=width, height=height, scale=2)
