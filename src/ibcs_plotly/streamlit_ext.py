"""Optional Streamlit components: KPI cards, the AC/PY/variance legend, and
the base CSS. Import this module only if streamlit is installed
(`pip install ibcs-plotly[streamlit]`).
"""

from __future__ import annotations

import html
import inspect

import numpy as np

from .theme import DEFAULT_THEME, REFERENCES, IBCSTheme


def base_css(theme: IBCSTheme = DEFAULT_THEME) -> str:
    return f"""
<style>
  .stApp {{ background-color: {theme.bg_page}; }}
  /* the page is light even if the viewer's browser is in dark mode, so the text must be dark */
  [data-testid="stHeader"] {{ background: transparent; }}
  [data-testid="stHeader"] button, [data-testid="stHeader"] span {{ color: {theme.text_primary}; }}
  [data-testid="stMain"] :is(h1, h2, h3, h4, h5, h6),
  [data-testid="stMain"] :is(p, li, td, th, label):not(button:not([role="tab"]) *) {{
    color: {theme.text_primary};
  }}
  [data-testid="stMain"] [role="tab"][aria-selected="true"] p {{ color: {theme.var_neg}; }}
  [data-testid="stMain"] [data-testid="stCaptionContainer"] :is(p, li) {{
    color: {theme.text_secondary};
  }}
  [data-testid="stPlotlyChart"] svg text {{ fill: {theme.text_primary} !important; }}
  [data-testid="stMain"] [data-testid="stExpander"] details {{
    background: {theme.bg_card}; border: 0.5px solid {theme.border};
  }}
  [data-testid="stMain"] [data-testid="stExpander"] summary {{
    background: transparent; color: {theme.text_primary};
  }}
  [data-testid="stMain"] [data-testid="stCheckbox"] label > div:first-of-type {{
    outline: 1px solid {theme.text_secondary};
  }}
  .ibcs-kpi-card {{
    background: {theme.bg_card}; border: 0.5px solid {theme.border};
    border-radius: 10px; padding: 1rem 1.25rem;
  }}
  .ibcs-kpi-label {{
    font-size: 11px; font-weight: 500; letter-spacing: .06em;
    text-transform: uppercase; color: {theme.text_secondary}; margin-bottom: 4px;
  }}
  .ibcs-kpi-value {{
    font-size: 28px; font-weight: 600; color: {theme.text_primary}; line-height: 1.1;
  }}
  .ibcs-kpi-delta-pos {{ font-size: 12px; color: {theme.var_pos}; font-weight: 500; }}
  .ibcs-kpi-delta-neg {{ font-size: 12px; color: {theme.var_neg}; font-weight: 500; }}
  .ibcs-kpi-delta-na  {{ font-size: 12px; color: {theme.text_secondary}; font-style: italic; }}
  .ibcs-pill {{ display:inline-flex;align-items:center;gap:5px;font-size:11px;
                color:{theme.text_secondary};margin-right:12px; }}
  .ibcs-swatch {{ width:14px;height:14px;border-radius:2px;
                  display:inline-block;flex-shrink:0; }}
</style>
"""


def inject_theme_css(theme: IBCSTheme = DEFAULT_THEME) -> None:
    import streamlit as st

    st.markdown(base_css(theme), unsafe_allow_html=True)


def full_width(widget) -> dict:
    """Arguments that stretch an element: st.plotly_chart(fig, **full_width(st.plotly_chart)).

    Streamlit replaced use_container_width with width="stretch"; this picks the one it knows.
    """
    width = inspect.signature(widget).parameters.get("width")
    new = width is not None and isinstance(width.default, str)
    return {"width": "stretch"} if new else {"use_container_width": True}


def kpi_card(
    label: str,
    value: str,
    delta_pct: float | None = None,
    *,
    suffix: str = "",
    na_reason: str = "N/A",
    higher_is_better: bool = True,
    reference: str = "PY",
) -> str:
    """Returns an HTML snippet - pass to st.markdown(..., unsafe_allow_html=True).

    label, value, suffix and na_reason are HTML-escaped, so data-derived text is safe.
    higher_is_better: False for costs, churn, defects...: an increase is shown in red.
    reference: what delta_pct compares with: "PY", "PL" (plan/budget) or "FC" (forecast).
    """
    label, value, suffix, na_reason, reference = (
        html.escape(str(s)) for s in (label, value, suffix, na_reason, reference)
    )
    if delta_pct is None:
        delta_html = f'<div class="ibcs-kpi-delta-na">{na_reason}</div>'
    elif np.isfinite(delta_pct):
        good = delta_pct >= 0 if higher_is_better else delta_pct <= 0
        cls = "ibcs-kpi-delta-pos" if good else "ibcs-kpi-delta-neg"
        arrow = "↑" if delta_pct >= 0 else "↓"
        delta_html = f'<div class="{cls}">{arrow} {abs(delta_pct):.1f}% vs {reference}</div>'
    else:
        delta_html = f'<div class="ibcs-kpi-delta-na">No {reference} data</div>'
    return f"""
    <div class="ibcs-kpi-card">
      <div class="ibcs-kpi-label">{label}</div>
      <div class="ibcs-kpi-value">{value}{suffix}</div>
      {delta_html}
    </div>"""


def legend_html(theme: IBCSTheme = DEFAULT_THEME, *, show_py: bool = True,
                higher_is_better: bool = True, reference: str = "PY") -> str:
    up, down = theme.variance_colors(higher_is_better)
    py_opacity = "" if show_py else ' style="opacity:.4;"'
    py_note = f"{reference} &mdash; {REFERENCES[reference] if show_py else 'n/a'}"
    swatch = {  # same notation as the bars
        "PY": f"background:{theme.py};",
        "PL": f"background:{theme.bg_card};border:1.5px solid {theme.ac};",
        "FC": f"border:1.5px solid {theme.ac};background:repeating-linear-gradient(135deg,"
              f"{theme.ac} 0 1px,{theme.bg_card} 1px 4px);",
    }[reference]
    return f"""
    <div style="display:flex;flex-wrap:wrap;gap:0;margin-bottom:14px;">
      <span class="ibcs-pill">
        <span class="ibcs-swatch" style="background:{theme.ac};"></span>AC &mdash; Actual
      </span>
      <span class="ibcs-pill"{py_opacity}>
        <span class="ibcs-swatch" style="{swatch}"></span>{py_note}
      </span>
      <span class="ibcs-pill">
        <span class="ibcs-swatch" style="background:{up};"></span>+Delta Variance
      </span>
      <span class="ibcs-pill">
        <span class="ibcs-swatch" style="background:{down};"></span>-Delta Variance
      </span>
    </div>"""
