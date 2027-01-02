"""IBCS-notation chart primitives built on Plotly.

Every function returns a plain plotly.graph_objects.Figure - no Streamlit
dependency here, so these work in Jupyter, Dash, or a plain script too.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .theme import DEFAULT_THEME, IBCSTheme


def grouped_column(
    ac,
    py,
    labels,
    *,
    show_py: bool = True,
    higher_is_better: bool = True,
    reference: str = "PY",
    theme: IBCSTheme = DEFAULT_THEME,
    height: int = 320,
) -> go.Figure:
    """AC/PY grouped columns with a variance-% pin chart underneath.

    ac, py: sequences of values, same length as labels.
    show_py: when False, only AC is drawn and the variance pin is omitted -
        use this when there is no valid comparison period.
    higher_is_better: False for costs, churn, defects...: increases are drawn red.
    reference: what `py` holds: "PY" previous period, "PL" plan/budget (outlined) or
        "FC" forecast (hatched).

    Where PY is zero, negative or missing a percentage is undefined: the pin reads "n/a".
    """
    ac = np.asarray(ac, dtype=float)
    py = np.asarray(py, dtype=float)

    var_pct = np.full(len(ac), np.nan)
    if show_py:
        np.divide((ac - py) * 100, py, out=var_pct, where=py > 0)

    fig = make_subplots(
        rows=2, cols=1, row_heights=[0.72, 0.28],
        shared_xaxes=True, vertical_spacing=0.04,
    )
    if show_py:
        fig.add_trace(go.Bar(
            x=list(labels), y=py, name=reference, marker=theme.reference_marker(reference),
            width=0.7,
        ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=list(labels), y=ac, name="AC", marker_color=theme.ac,
        width=0.42 if show_py else 0.6,
    ), row=1, col=1)

    if show_py:
        up, down = theme.variance_colors(higher_is_better)
        colors = [up if v > 0 else down if v < 0 else theme.var_pos for v in var_pct]
        fig.add_trace(go.Bar(
            x=list(labels), y=var_pct, name=f"Delta vs {reference} %",
            marker_color=colors, width=0.12,
        ), row=2, col=1)
        fig.add_hline(y=0, line_width=0.5, line_color=theme.border, row=2, col=1)
        for label, v in zip(labels, var_pct):
            if np.isnan(v):
                fig.add_annotation(x=label, y=0, text="n/a", showarrow=False, yshift=7,
                                   font=dict(size=10, color=theme.text_secondary), row=2, col=1)

    fig.update_layout(
        **theme.plotly_layout(), height=height, barmode="overlay",
        yaxis=dict(gridcolor=theme.border, zeroline=True,
                   zerolinecolor=theme.border, zerolinewidth=0.5),
        yaxis2=dict(gridcolor=theme.border, showgrid=False, zeroline=True,
                    zerolinecolor=theme.border, zerolinewidth=0.5,
                    tickformat="+.0f", ticksuffix="%"),
    )
    return fig


def horizontal_bar(
    labels,
    ac,
    py=None,
    *,
    show_py: bool = True,
    reference: str = "PY",
    theme: IBCSTheme = DEFAULT_THEME,
    height: int | None = None,
) -> go.Figure:
    """AC overlapping PY horizontal bars, sorted by AC descending.

    IBCS discourages pie charts for composition - a sorted bar reads
    magnitude and rank in one shot, which a pie cannot do reliably.
    reference: what `py` holds: "PY", "PL" (plan/budget) or "FC" (forecast).
    """
    labels = list(labels)
    ac = list(ac)
    py = list(py) if py is not None else [0] * len(labels)

    # missing values last, not first
    idx = np.argsort(np.nan_to_num(np.asarray(ac, dtype=float), nan=-np.inf))[::-1]
    labels = [labels[i] for i in idx]
    ac = [ac[i] for i in idx]
    py = [py[i] for i in idx]
    h = height or max(280, len(labels) * 38)

    fig = go.Figure()
    if show_py:
        fig.add_trace(go.Bar(
            y=labels, x=py, name=reference, marker=theme.reference_marker(reference),
            orientation="h", width=0.62,
        ))
    fig.add_trace(go.Bar(
        y=labels, x=ac, name="AC", marker_color=theme.ac,
        orientation="h", width=0.38 if show_py else 0.6,
    ))
    fig.update_layout(
        **theme.plotly_layout(), height=h, barmode="overlay",
        xaxis=dict(gridcolor=theme.border),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _signed(v: float) -> str:
    return f"{v:+,.0f}" if float(v).is_integer() else f"{v:+,.1f}"


def variance_waterfall(
    labels,
    ac,
    py,
    *,
    higher_is_better: bool = True,
    theme: IBCSTheme = DEFAULT_THEME,
    height: int = 300,
    total_label: str = "Net Delta",
    show_total: bool = True,
) -> go.Figure:
    """Waterfall of AC-PY variance per category, with a total bar.

    higher_is_better: False for costs, churn, defects...: increases are drawn red.
    show_total: False for averages, prices and rates, whose variances do not add up: each one is
        then drawn from zero, without a total.

    Where AC or PY is missing the variance reads "n/a", and the total leaves it out.
    """
    up, down = theme.variance_colors(higher_is_better)
    variances = [np.nan if a is None or p is None else float(a) - float(p)
                 for a, p in zip(ac, py)]
    if not show_total:
        return _variance_bars(list(labels), variances, up, down, theme, height)
    missing = [bool(np.isnan(v)) for v in variances]
    variances = [0.0 if gone else v for v, gone in zip(variances, missing)]
    x_labels = list(labels) + [total_label]
    y_vals = variances + [sum(variances)]

    fig = go.Figure(go.Waterfall(
        x=x_labels, y=y_vals,
        measure=["relative"] * len(variances) + ["total"],
        connector=dict(line=dict(color=theme.border, width=0.5, dash="dot")),
        increasing=dict(marker_color=up),
        decreasing=dict(marker_color=down),
        totals=dict(marker_color=theme.ac),
        text=["n/a" if gone else _signed(v) for v, gone in zip(variances, missing)]
        + [_signed(sum(variances))],
        textposition="outside", textfont=dict(size=11),
    ))
    layout = theme.plotly_layout()
    layout.update(
        height=height, showlegend=False,
        yaxis=dict(gridcolor=theme.border, zeroline=True, zerolinecolor=theme.border),
    )
    fig.update_layout(**layout)
    return fig


def _variance_bars(labels, variances, up, down, theme: IBCSTheme, height: int) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=labels, y=variances, name="Delta", width=0.6,
        marker_color=[down if v < 0 else up for v in variances],
        text=["" if np.isnan(v) else _signed_short(v) for v in variances],
        textposition="outside", textfont=dict(size=11), cliponaxis=False,
    ))
    for label, v in zip(labels, variances):
        if np.isnan(v):
            fig.add_annotation(x=label, y=0, text="n/a", showarrow=False, yshift=7,
                               font=dict(size=10, color=theme.text_secondary))
    layout = theme.plotly_layout()
    layout.update(
        height=height, showlegend=False,
        # all categories stay on the axis, also those without a value
        xaxis=dict(type="category", categoryorder="array", categoryarray=labels),
        yaxis=dict(gridcolor=theme.border, zeroline=True, zerolinecolor=theme.border),
    )
    fig.update_layout(**layout)
    return fig


def _signed_short(v: float) -> str:
    """Averages and rates can be small: keep three significant digits below 10."""
    return f"{v:+.3g}" if abs(v) < 10 else _signed(v)


def small_multiples(
    series: dict[str, tuple[list, list]],
    *,
    theme: IBCSTheme = DEFAULT_THEME,
    cols: int = 2,
    height: int = 310,
) -> go.Figure:
    """Trend small multiples sharing one y-scale.

    series: {panel_title: (x_labels, y_values)}. IBCS's CHECK rule requires
    comparable small multiples to share a scale - otherwise similar-looking
    lines can hide very different magnitudes. This enforces that. The scale
    always includes zero and extends below it when there are negative values.
    """
    titles = list(series.keys())
    rows = -(-len(titles) // cols)  # ceil division
    padded_titles = titles + [""] * (rows * cols - len(titles))
    fig = make_subplots(
        rows=rows, cols=cols, shared_yaxes=True,
        subplot_titles=padded_titles,
        vertical_spacing=0.18, horizontal_spacing=0.08,
    )

    min_val = max_val = 0.0
    for i, title in enumerate(titles):
        xl, yl = series[title]
        finite = [v for v in yl if v is not None and np.isfinite(v)]
        min_val, max_val = min([min_val, *finite]), max([max_val, *finite])
        r, c = divmod(i, cols)
        fig.add_trace(go.Scatter(
            x=list(xl), y=list(yl), mode="lines",
            line=dict(color=theme.ac, width=2.5),
            name=title, showlegend=False,
        ), row=r + 1, col=c + 1)

    y_axis_keys = ["yaxis"] + [f"yaxis{i}" for i in range(2, rows * cols + 1)]
    for key in y_axis_keys:
        fig.update_layout(**{key: dict(
            range=[min_val * 1.15 if min_val < 0 else 0, max_val * 1.15],
            gridcolor=theme.border, gridwidth=0.5,
            **(dict(zeroline=True, zerolinecolor=theme.text_secondary) if min_val < 0 else {}),
        )})
    fig.update_layout(**theme.plotly_layout(), height=height)
    for ann in fig.layout.annotations:
        ann.font.size = 11
    return fig


def forecast_line(
    labels,
    ac,
    ahead,
    values,
    low,
    high,
    *,
    theme: IBCSTheme = DEFAULT_THEME,
    height: int = 320,
) -> go.Figure:
    """Actuals as a solid line, then the forecast dashed inside its range.

    labels, ac: the history. ahead, values, low, high: the forecast periods.
    """
    labels, ac, ahead = list(labels), list(ac), list(ahead)
    # start at the last actual so the line and the band have no gap
    x = labels[-1:] + ahead
    v, lo, hi = (ac[-1:] + list(s) for s in (values, low, high))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(180,178,169,0.35)", name="Range"))
    fig.add_trace(go.Scatter(x=x, y=v, mode="lines", name="FC",
                             line=dict(color=theme.ac, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=labels, y=ac, mode="lines", name="AC",
                             line=dict(color=theme.ac, width=2.5)))
    fig.update_layout(
        **theme.plotly_layout(), height=height,
        # the band is drawn first, and would otherwise put the future at the left
        xaxis=dict(type="category", nticks=12, categoryorder="array",
                   categoryarray=labels + ahead),
        yaxis=dict(gridcolor=theme.border, rangemode="tozero"),
    )
    return fig


def outlook_column(
    labels,
    ac,
    fc,
    reference_values=None,
    *,
    reference: str = "PL",
    higher_is_better: bool = True,
    theme: IBCSTheme = DEFAULT_THEME,
    height: int = 320,
) -> go.Figure:
    """A full year: actual columns so far, hatched forecast for the rest, against plan or PY.

    ac, fc: one value per label, None where the other one applies.
    """
    def num(v):
        return np.array([np.nan if x is None else x for x in v], dtype=float)

    ac, fc = num(ac), num(fc)
    show = reference_values is not None
    ref = num(reference_values) if show else np.full(len(ac), np.nan)
    fig = grouped_column(np.where(np.isnan(ac), fc, ac), ref, labels, show_py=show,
                         higher_is_better=higher_is_better, reference=reference, theme=theme,
                         height=height)
    bars = next(t for t in fig.data if t.name == "AC")
    bars.y = ac
    fig.add_trace(go.Bar(x=list(labels), y=fc, name="FC", width=bars.width,
                         marker=theme.reference_marker("FC")), row=1, col=1)
    return fig


def line_comparison(
    labels,
    ac,
    py=None,
    *,
    ac_name: str = "AC",
    py_name: str = "PY",
    theme: IBCSTheme = DEFAULT_THEME,
    height: int = 300,
) -> go.Figure:
    """AC line (dark, solid) against an optional PY/reference line (light).

    Used for trends, year-to-date and rolling averages: same encoding as the
    columns, so AC and PY never change meaning between chart types.
    """
    fig = go.Figure()
    if py is not None:
        fig.add_trace(go.Scatter(
            x=list(labels), y=list(py), mode="lines", name=py_name,
            line=dict(color=theme.py, width=2),
        ))
    fig.add_trace(go.Scatter(
        x=list(labels), y=list(ac), mode="lines", name=ac_name,
        line=dict(color=theme.ac, width=2.5),
    ))
    fig.update_layout(
        **theme.plotly_layout(), height=height,
        yaxis=dict(gridcolor=theme.border, rangemode="tozero"),
    )
    return fig
