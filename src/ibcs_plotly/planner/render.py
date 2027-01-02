"""Execute a ChartSpec from the planner against a DataFrame."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from ..charts import (
    forecast_line,
    grouped_column,
    horizontal_bar,
    line_comparison,
    outlook_column,
    small_multiples,
    variance_waterfall,
)
from ..compare import compare_periods
from ..theme import DEFAULT_THEME, REFERENCES, IBCSTheme
from .plan import ChartSpec
from .profile import SpecError, coerce_types, core_date_bounds, with_time_parts
from .scenario import PERIOD_PART, actual_rows, closing_rows, comparison_frames

ALLOWED_AGGS = ("sum", "mean", "median", "min", "max", "count", "nunique", "closing")
ADDITIVE_AGGS = ("sum", "count", "closing")  # parts add up to the total
ALLOWED_CALCS = ("trend", "ytd", "rolling")
MAX_TOP_N = 200
MAX_WINDOW = 36
MAX_HORIZON = 90
MAX_EXCLUDE = 500


def _validate(p: dict) -> None:
    """Specs may come from an AI: reject anything outside the supported vocabulary."""
    if p.get("agg", "sum") not in ALLOWED_AGGS:
        raise SpecError(f"agg must be one of {ALLOWED_AGGS}")
    if "calc" in p and p["calc"] not in ALLOWED_CALCS:
        raise SpecError(f"calc must be one of {ALLOWED_CALCS}")
    if not 1 <= int(p.get("top_n", 30)) <= MAX_TOP_N:
        raise SpecError(f"top_n must be between 1 and {MAX_TOP_N}")
    if not 1 <= int(p.get("window", 3)) <= MAX_WINDOW:
        raise SpecError(f"window must be between 1 and {MAX_WINDOW}")
    if p.get("horizon") is not None and not 1 <= int(p["horizon"]) <= MAX_HORIZON:
        raise SpecError(f"horizon must be between 1 and {MAX_HORIZON}")
    if p.get("grain", "month") not in ("day", "month"):
        raise SpecError("grain must be 'day' or 'month'")
    if not isinstance(p.get("higher_is_better", True), bool):
        raise SpecError("higher_is_better must be true or false")
    if p.get("reference", "PY") not in REFERENCES:
        raise SpecError(f"reference must be one of {list(REFERENCES)}")
    keys = p.get("match_on", [])
    if not isinstance(keys, list) or len(keys) > 10 or not all(isinstance(k, str) for k in keys):
        raise SpecError("match_on must be a list of at most 10 column names")
    excl = p.get("exclude", [])
    if not isinstance(excl, list) or len(excl) > MAX_EXCLUDE or \
            not all(isinstance(v, str) for v in excl):
        raise SpecError(f"exclude must be a list of at most {MAX_EXCLUDE} strings")


def _prepare(df: pd.DataFrame, p: dict, coerced: bool) -> pd.DataFrame:
    """Typed frame holding only the columns the spec uses: a chart needs 2-4 of them."""
    names = [str(c) for c in df.columns]
    if len(set(names)) != len(names):
        raise SpecError("duplicate column names: rename them before planning")
    need = {p.get(k) for k in ("measure", "category", "panel", "time_col", "period_col",
                                "scenario_col", "reference_measure", "forecast_measure")}
    need |= set(p.get("match_on", []))
    need |= {n.rsplit("__ibcs_", 1)[0] for n in need if isinstance(n, str) and "__ibcs_" in n}
    df = df.loc[:, [n in need for n in names]]
    df = df if coerced else coerce_types(df)
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df = with_time_parts(df, c)
    return df


def _resolve(df: pd.DataFrame, col: str, current, previous):
    vals = sorted(df[col].dropna().unique())
    if current in (None, "latest"):
        current = vals[-1]
    if current not in vals:
        raise SpecError("no rows for the requested current period")
    if previous in (None, "previous"):
        previous = vals[vals.index(current) - 1] if vals.index(current) > 0 else None
    return current, previous


def _like_for_like(df: pd.DataFrame, period_col: str, cur, df_py: pd.DataFrame,
                   levels: bool = False) -> pd.DataFrame:
    """Cut PY to the dates AC covers, so a part-year AC is not compared with a full-year PY."""
    if not period_col.endswith("__ibcs_year") or df_py.empty:
        return df_py
    tcol = period_col[: -len("__ibcs_year")]
    last = df.loc[df[period_col] == cur, tcol].max()
    if pd.isna(last):
        return df_py
    month = df_py[tcol].dt.month
    if levels and df_py[tcol].dt.normalize().nunique() == month.nunique():
        return df_py[month <= last.month]  # one snapshot a month: on the 30th or the 31st
    md = month * 100 + df_py[tcol].dt.day
    return df_py[md <= last.month * 100 + last.day]


_MONTH_ORDER = {m.lower(): i for i, m in enumerate(
    "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def _chronological(index: pd.Index) -> pd.Index:
    """Month-name categories (Jan, February...) sort by calendar, not alphabet."""
    keys = [_MONTH_ORDER.get(str(v).strip().lower()[:3]) for v in index]
    if index.size and all(k is not None for k in keys):
        return pd.Index([v for _, v in sorted(zip(keys, index))])
    return index


def _grouped(df, by, measure: str, how: str) -> pd.Series:
    """Aggregate `measure` by `by`; measure "*" counts rows. "closing" expects closing_rows."""
    how = "sum" if how == "closing" else how
    g = df.groupby(by)
    return g.size() if measure == "*" else g[measure].agg(how)


def _agg(df: pd.DataFrame, cat: str, measure: str, how: str) -> pd.Series:
    return _grouped(df, cat, measure, how)


def _bucketed(df: pd.DataFrame, tcol: str, grain: str | None) -> tuple[pd.DataFrame, str]:
    """(rows within the bulk of the dates, with a `_t` bucket per day or month; the grain).

    The grain defaults to day for spans up to 120 days. Stray dates far from the bulk and
    incomplete edge days are dropped, so one panel's axis is not stretched by a few rows.
    """
    lo, hi = core_date_bounds(df[tcol].dropna())
    core = df[(df[tcol] >= lo) & (df[tcol] <= hi)]
    grain = grain or ("day" if (core[tcol].max() - core[tcol].min()).days <= 120 else "month")
    if grain == "month":
        return core.assign(_t=core[tcol].dt.to_period("M")), "month"
    core = core.assign(_t=core[tcol].dt.normalize())
    rows = core.groupby("_t").size()
    full = (rows >= 0.1 * rows.median()).to_numpy().nonzero()[0]
    if len(full):
        core = core[core["_t"].between(rows.index[full[0]], rows.index[full[-1]])]
    return core, "day"


def _bucket_labels(index: pd.Index, grain: str) -> list[str]:
    return list(index.strftime("%Y-%m" if grain == "month" else "%Y-%m-%d"))


def _time_series(df: pd.DataFrame, p: dict, theme: IBCSTheme) -> go.Figure:
    m, how, tcol, calc = p["measure"], p.get("agg", "sum"), p["time_col"], p["calc"]
    if calc == "ytd" and how == "closing":
        raise SpecError("a closing level does not add up over the year: use calc 'trend'")
    lo, hi = core_date_bounds(df[tcol].dropna())
    core = df[(df[tcol] >= lo) & (df[tcol] <= hi)]
    grain = p.get("grain") or (
        "day" if (core[tcol].max() - core[tcol].min()).days <= 120 else "month")
    if grain == "day":
        # short span: one point per day, ignoring stray dates far from the bulk
        core = core.assign(_d=core[tcol].dt.normalize())
        daily = _grouped(core, "_d", m, how)
        # drop incomplete edge days (a handful of rows spilling over midnight)
        rows = core.groupby("_d").size().reindex(daily.index)
        full = (rows >= 0.1 * rows.median()).to_numpy().nonzero()[0]
        if len(full):
            daily = daily.iloc[full[0]: full[-1] + 1]
        labels = [str(i.date()) for i in daily.index]
        if calc == "rolling":
            window = p.get("window", 7)
            return line_comparison(labels, daily.rolling(window).mean().values, daily.values,
                                   ac_name=f"{window}-day rolling", py_name="Daily", theme=theme)
        series = daily.groupby(daily.index.year).cumsum() if calc == "ytd" else daily
        return line_comparison(labels, series.values, ac_name="AC", theme=theme)

    d = df.assign(_ym=df[tcol].dt.to_period("M"), _y=df[tcol].dt.year, _m=df[tcol].dt.month)
    d = closing_rows(d, p, "_ym")
    monthly = _grouped(d, "_ym", m, how)
    if calc == "rolling":
        window = p.get("window", 3)
        return line_comparison(
            monthly.index.astype(str), monthly.rolling(window).mean().values, monthly.values,
            ac_name=f"{window}-month rolling", py_name="Monthly", theme=theme)

    by = _grouped(d, ["_y", "_m"], m, how).unstack(0).reindex(range(1, 13))
    by = by.dropna(how="all")
    if calc == "ytd":
        by = by.cumsum()
    years = list(by.columns)
    cur, prev = (years[-1], years[-2]) if len(years) > 1 else (years[-1], None)
    if p.get("period_col", "").endswith("__ibcs_year") or p.get("current") not in (None, "latest"):
        c = p.get("current")
        if c in years:
            cur = c
            prev = p.get("previous") if p.get("previous") in years else None
    labels = [f"{i:02d}" for i in by.index]
    return line_comparison(
        labels, by[cur].values, by[prev].values if prev is not None else None,
        ac_name=str(cur), py_name=str(prev), theme=theme)


def _periods(df: pd.DataFrame, p: dict):
    """(AC rows, comparison rows, previous period) for a prepared frame."""
    if "reference" in p:
        return *comparison_frames(df, p), None
    if not p.get("period_col"):
        return df, df.iloc[0:0], None
    cur, prev = _resolve(df, p["period_col"], p.get("current"), p.get("previous"))
    df_ac, df_py, prev = compare_periods(df, p["period_col"], cur, prev)
    if p.get("like_for_like", True):
        df_py = _like_for_like(df, p["period_col"], cur, df_py, p.get("agg") == "closing")
    return df_ac, df_py, prev


def _without(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    drop = set(p.get("exclude", []))
    for col in (p.get("category"), p.get("panel")):
        if drop and col in df.columns:
            df = df[~df[col].astype(str).isin(drop)]
    return df


def time_part(category: str) -> str | None:
    """The category if it is a month or similar: levels then close once in each of them."""
    return category if "__ibcs_" in category or PERIOD_PART.match(category) else None


def comparison(df: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """The rows a comparison chart is built from, and the reference's name ("PL", "2025")."""
    df = _without(_prepare(df, p, coerced=True), p)
    if "reference" not in p and "scenario" in p:
        df = actual_rows(df, p)
    ac, ref, prev = _periods(df, p)
    return ac, ref, str(p.get("reference", prev))


def render_spec(
    df: pd.DataFrame, spec: ChartSpec | dict, theme: IBCSTheme = DEFAULT_THEME,
    *, coerced: bool = False,
) -> go.Figure:
    """coerced: `df` is already the output of `coerce_types`; skip converting it again."""
    if isinstance(spec, dict):
        spec = ChartSpec(**spec)
    p = spec.params
    _validate(p)
    df = _prepare(df, p, coerced)
    measure, how = p.get("measure"), p.get("agg", "sum")
    df = _without(df, p)
    compares = "reference" in p  # AC against plan, forecast or a PY scenario
    if compares and spec.kind in ("small_multiples", "time_series", "forecast"):
        raise SpecError(f"{spec.kind} does not support 'reference'")
    if spec.kind == "outlook":
        from .insights import outlook_data  # insights builds on this module

        o = outlook_data(df, p, simulate=False)
        return outlook_column(o.labels, o.ac, o.fc, o.reference_values,
                              reference=o.reference or "PL",
                              higher_is_better=p.get("higher_is_better", True), theme=theme)
    if not compares and ("scenario" in p or "scenario_col" in p):
        df = actual_rows(df, p)

    if spec.kind == "small_multiples":
        d, grain = _bucketed(df, p["time_col"], p.get("grain"))
        d = closing_rows(d, p, "_t")
        panels = {}
        for k, g in d.groupby(p["panel"]):
            s = _grouped(g, "_t", measure, how)
            panels[str(k)] = (_bucket_labels(s.index, grain), list(s.values))
        return small_multiples(panels, theme=theme)

    if spec.kind == "forecast":
        from .insights import forecast_points  # insights builds on this module

        hist, ahead, fc = forecast_points(df, p)
        return forecast_line([str(i) for i in hist.values.index], hist.values.values,
                             ahead, fc.values, fc.low, fc.high, theme=theme)

    if spec.kind == "time_series":
        return _time_series(df, p, theme)

    cat, hib = p["category"], p.get("higher_is_better", True)
    df_ac, df_py, _ = _periods(df, p)
    df_ac, df_py = (closing_rows(x, p, time_part(cat)) for x in (df_ac, df_py))

    ac = _agg(df_ac, cat, measure, how)
    py = _agg(df_py, cat, measure, how) if len(df_py) else pd.Series(dtype=float)
    idx = _chronological(ac.index.union(py.index) if len(py) else ac.index)
    ac, py = ac.reindex(idx), py.reindex(idx)
    if how in ADDITIVE_AGGS or how == "nunique":
        ac, py = ac.fillna(0), py.fillna(0)  # no rows is a total of 0, but not an average of 0
    has_py = len(df_py) > 0
    ref = p.get("reference", "PY")

    if spec.kind == "grouped_column":
        return grouped_column(ac.values, py.values, [str(i) for i in idx],
                              show_py=has_py, higher_is_better=hib, reference=ref, theme=theme)

    order = ac.sort_values(ascending=False).index
    if spec.kind == "variance_waterfall":
        if not has_py:
            raise SpecError("variance_waterfall needs a comparison period with data")
        order = (ac - py).abs().sort_values(ascending=False).index
    rest = order[p.get("top_n", 30):]
    order = order[: p.get("top_n", 30)]
    other = float((ac - py).reindex(rest).sum())
    ac, py = ac.reindex(order), py.reindex(order)

    if spec.kind == "horizontal_bar":
        return horizontal_bar([str(i) for i in order], list(ac.values),
                              list(py.values) if has_py else None, show_py=has_py,
                              reference=ref, theme=theme)
    if spec.kind == "variance_waterfall":
        labels, a, b = [str(i) for i in order], list(ac.values), list(py.values)
        adds_up = how in ADDITIVE_AGGS
        if adds_up and len(rest):  # the total must cover the categories that are not drawn
            labels, a, b = [*labels, f"Other ({len(rest)})"], [*a, other], [*b, 0.0]
        return variance_waterfall(labels, a, b, higher_is_better=hib, theme=theme,
                                  show_total=adds_up)
    raise SpecError(f"unknown chart kind {spec.kind!r}")
