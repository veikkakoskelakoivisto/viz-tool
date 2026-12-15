import io
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd

CHART_TYPES = ("Line", "Bar", "Scatter", "Histogram")


@dataclass
class PlotConfig:
    """Configuration for generating a Matplotlib chart."""

    chart_type: str
    x_col: str
    y_col: Optional[str]
    title: str
    x_label: str
    y_label: str
    bins: int = 20


def build_figure(df: pd.DataFrame, config: PlotConfig) -> plt.Figure:
    """Build and return a Matplotlib Figure using the object-oriented API."""
    fig, ax = plt.subplots(figsize=(9, 5))

    try:
        if config.chart_type == "Histogram":
            series = pd.to_numeric(df[config.x_col], errors="coerce").dropna()
            if series.empty:
                raise ValueError(
                    f"Column '{config.x_col}' does not contain numeric values for a histogram."
                )
            ax.hist(series, bins=config.bins, edgecolor="black", alpha=0.8)
        else:
            if config.y_col is None:
                raise ValueError(f"A Y column is required for {config.chart_type} charts.")

            plot_df = df[[config.x_col, config.y_col]].dropna()
            if plot_df.empty:
                raise ValueError(
                    f"No non-empty rows found for '{config.x_col}' and '{config.y_col}'."
                )

            x_vals = plot_df[config.x_col]
            y_vals = pd.to_numeric(plot_df[config.y_col], errors="coerce")
            valid_mask = y_vals.notna()
            x_vals = x_vals[valid_mask]
            y_vals = y_vals[valid_mask]

            if y_vals.empty:
                raise ValueError(
                    f"Y column '{config.y_col}' must contain numeric values for a {config.chart_type} chart."
                )

            if config.chart_type == "Line":
                ax.plot(x_vals, y_vals, marker="o", linewidth=2)
            elif config.chart_type == "Bar":
                ax.bar(x_vals.astype(str), y_vals)
            elif config.chart_type == "Scatter":
                ax.scatter(x_vals, y_vals, alpha=0.8)
            else:
                raise ValueError(f"Unsupported chart type: {config.chart_type}")

            if pd.api.types.is_datetime64_any_dtype(x_vals) or (
                not pd.api.types.is_numeric_dtype(x_vals) and len(x_vals) > 6
            ):
                ax.tick_params(axis="x", rotation=45)

        ax.set_title(config.title)
        ax.set_xlabel(config.x_label)
        ax.set_ylabel(config.y_label)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        raise


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    """Serialize a Matplotlib Figure to PNG bytes."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()
