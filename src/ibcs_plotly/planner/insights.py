"""Plain-language findings about a dataset, backed by the tests in `ibcs_plotly.stats`.

Works on the measure and actual rows the plan chose. Findings contain values, so they need the
STATS tier, where figures resting on fewer than `min_group` rows are withheld.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import stats
from .exposure import MIN_GROUP, Tier, _clip
from .plan import Plan, build_plan
from .profile import DatasetProfile, coerce_types, core_date_bounds, profile_dataframe
from .scenario import PERIOD_PART, actual_rows, closing_rows, labels_for, reference_rows

MIN_MONTHS = 24
MIN_DAYS = 42
TREND_CONFIDENCE = 0.99  # business series drift; 95% would call too many of them trends
MAX_ITEMS = 5
CAVEATS = [
    "Findings describe patterns in the data, not causes.",
    "An unusual period is worth checking, not proof of an error.",
    "Forecasts assume the future behaves like the past; known events are not included.",
]


@dataclass
class Periods:
    """One value per complete month or day, without gaps."""

    values: pd.Series  # indexed by Period
    rows: pd.Series  # source rows behind each value
    grain: str  # "month" | "day"
    season: int
    notes: list[str] = field(default_factory=list)
    per_day: bool = False  # totals of daily data: a leap day adds to February


def _aggregate(df, key, measure, agg):
    agg = "sum" if agg == "closing" else agg  # the caller kept only the closing rows
    if measure != "*" and np.isinf(df[measure].to_numpy(dtype=float, na_value=np.nan)).any():
        df = df.assign(**{measure: df[measure].replace([np.inf, -np.inf], np.nan)})
    g = df.groupby(key)
    return (g.size() if measure == "*" else g[measure].agg(agg)).astype(float), g.size()


def period_series(df: pd.DataFrame, time_col: str, measure: str, agg: str,
                  months_only: bool = False) -> Periods:
    """Monthly values if there are two years of them, else daily. Raises NotEnoughData.

    months_only: monthly values however few there are.
    """
    df = df[df[time_col].notna()]
    if df.empty:
        raise stats.NotEnoughData("no dated rows")
    lo, hi = core_date_bounds(df[time_col])
    df = df[df[time_col].between(lo, hi)]
    first, last = df[time_col].min(), df[time_col].max()
    days = df[time_col].dt.normalize()

    key = df[time_col].dt.to_period("M")
    at = {"agg": agg, "time_col": time_col, "measure": measure}
    at_close = closing_rows(df, at, key)
    values, rows = _aggregate(at_close, at_close[time_col].dt.to_period("M"), measure, agg)
    is_daily = days.nunique() > 2 * len(values)
    if is_daily:  # daily data: a month cut short is not a low month
        if last.day < last.days_in_month - 3:
            values, rows = values.iloc[:-1], rows.iloc[:-1]
        if first.day > 4:
            values, rows = values.iloc[1:], rows.iloc[1:]
    if months_only and values.empty:
        raise stats.NotEnoughData("no complete month")
    if len(values) >= MIN_MONTHS or months_only:
        gaps = len(pd.period_range(values.index[0], values.index[-1], freq="M")) - len(values)
        if gaps or values.isna().any():
            raise stats.NotEnoughData(
                f"{gaps + int(values.isna().sum())} months inside the range have no data")
        return Periods(values, rows, "month", 12, per_day=is_daily and agg in ("sum", "count"))

    values, rows = _aggregate(df, days.dt.to_period("D"), measure, agg)
    full = (rows >= 0.1 * rows.median()).to_numpy().nonzero()[0]
    values, rows = (s.iloc[full[0]: full[-1] + 1] for s in (values, rows))
    if len(values) < MIN_DAYS:
        raise stats.NotEnoughData(
            f"needs {MIN_MONTHS} complete months or {MIN_DAYS} days; found "
            f"{key.nunique()} months and {len(values)} days")
    span = pd.period_range(values.index[0], values.index[-1], freq="D")
    share = pd.Series(values.index.weekday).value_counts() / pd.Series(span.weekday).value_counts()
    open_days = sorted(share[share >= 0.5].index)  # closed at weekends is a pattern, not a gap
    if not open_days:
        raise stats.NotEnoughData("most days have no data")
    span = span[span.weekday.isin(open_days)]
    values, rows = values.reindex(span), rows.reindex(span, fill_value=0)
    missing = int(values.isna().sum())
    notes = []
    if missing > 0.05 * len(values):
        raise stats.NotEnoughData(f"{missing} of {len(values)} days have no data")
    if missing:
        values = values.fillna(values.groupby(values.index.weekday).transform("median"))
        notes.append(f"{missing} missing days were filled with the median of that weekday")
    return Periods(values, rows, "day", len(open_days), notes)


def _n(v: float) -> str:
    """Readable number: 1,234,567 / 123.4 / 0.0123."""
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.1f}" if abs(v) >= 10 else f"{v:.3g}"


def _r(v: float) -> float:
    return float(f"{float(v):.6g}")


def _trend(p: Periods, label: str) -> dict:
    t = stats.trend(p.values, p.season, TREND_CONFIDENCE)
    values = {k: (_r(v) if isinstance(v, float) else v) for k, v in t.to_dict().items()}
    if t.direction == "none":
        text = f"{label} has no clear trend over {t.n} {p.grain}s: movement is within normal noise."
    else:
        text = (f"{label} is trending {t.direction} by about {_n(abs(t.slope))} per {p.grain} "
                f"(99% range {_n(t.low)} to {_n(t.high)}), over {t.n} {p.grain}s.")
    return {"kind": "trend", "text": text, "values": values}


def _anomalies(p: Periods, label: str, min_rows: int) -> list[dict]:
    if p.grain == "month" and len(p.values) < 3 * p.season:
        raise stats.NotEnoughData("needs 36 complete months to tell a seasonal peak from an "
                                  "unusual month")
    length = p.values.index.days_in_month / 30.4 if p.per_day else np.ones(len(p.values))
    out, withheld = [], 0
    for a in sorted(stats.anomalies(p.values / length, p.season), key=lambda a: -abs(a.score)):
        a.value, a.expected = a.value * length[a.index], a.expected * length[a.index]
        if p.rows.iloc[a.index] < min_rows:
            withheld += 1
            continue
        when = str(p.values.index[a.index])
        side = "above" if a.value > a.expected else "below"
        out.append({"kind": "unusual_period", "text":
                    f"{when}: {label} was {_n(a.value)}, {side} the {_n(a.expected)} its usual "
                    "pattern suggests.",
                    "values": {"period": when, "value": _r(a.value), "expected": _r(a.expected),
                               "score": _r(a.score)}})
    if withheld and not out:
        raise stats.NotEnoughData(f"{withheld} found, each resting on fewer than {min_rows} rows, "
                                  "which this tier withholds")
    return out[:MAX_ITEMS]


def enough_to_forecast(p: Periods) -> bool:
    """A yearly pattern needs a little over two years to be tested on the past."""
    return len(p.values) >= 2 * p.season + 4


def labels_ahead(p: Periods, n: int) -> list[str]:
    """Names of the next n periods; for days, only those the business is open."""
    start = p.values.index[-1] + 1
    if p.grain == "month":
        return [str(w) for w in pd.period_range(start, periods=n, freq="M")]
    ahead = pd.period_range(start, periods=7 * n, freq="D")
    return [str(w) for w in ahead[ahead.weekday.isin(set(p.values.index.weekday))][:n]]


def horizon_for(p: Periods) -> int:
    return 6 if p.grain == "month" else 2 * p.season


def _forecast(p: Periods, label: str, min_rows: int) -> dict:
    if not enough_to_forecast(p):
        raise stats.NotEnoughData(f"needs {2 * p.season + 4} complete {p.grain}s to test a "
                                  f"seasonal pattern, found {len(p.values)}")
    if p.rows.iloc[-p.season:].min() < min_rows:  # a forecast can repeat recent values exactly
        raise stats.NotEnoughData(f"recent {p.grain}s rest on fewer than {min_rows} rows each, "
                                  "which this tier withholds")
    f = stats.forecast(p.values, horizon_for(p), p.season)
    ahead = labels_ahead(p, len(f.values))
    rows = [{"period": w, "value": _r(v), "low": _r(a), "high": _r(b)}
            for w, v, a, b in zip(ahead, f.values, f.low, f.high)]
    gain = f"{1 - f.typical_error / f.naive_error:.0%} closer than" \
        if f.naive_error and f.typical_error < f.naive_error else "no better than"
    return {"kind": "forecast", "text":
            f"{label} is expected at {_n(f.values[0])} in {rows[0]['period']} (80% range "
            f"{_n(f.low[0])} to {_n(f.high[0])}). Replaying the past, the method was off by "
            f"{_n(f.typical_error)} on average, {gain} repeating earlier values.",
            "values": {"method": f.method, "typical_error": _r(f.typical_error),
                       "naive_error": _r(f.naive_error), "periods": rows}}


@dataclass
class Outlook:
    year: int
    labels: list[str]
    ac: list[float | None]
    fc: list[float | None]
    reference: str | None  # "PL", "PY" or None
    reference_values: list[float] | None
    source: str  # where the forecast months come from
    done: int  # months with actuals
    periods: Periods
    notes: list[str]
    total: stats.TotalForecast | None  # None without enough history for a range

    @property
    def expected(self) -> float:
        return float(sum(v for v in self.ac + self.fc if v is not None))

    @property
    def target(self) -> float | None:
        return None if self.reference_values is None else float(sum(self.reference_values))


def _monthly(df: pd.DataFrame, p: dict, year: int) -> pd.Series:
    """Totals of one calendar year by month, only for the months present."""
    d = df[df[p["time_col"]].dt.year == year]
    return _aggregate(d, d[p["time_col"]].dt.month, p["measure"], p["agg"])[0]


def outlook_data(df: pd.DataFrame, p: dict, simulate: bool = True) -> Outlook:
    """The latest calendar year: actual months, a forecast for the rest, and the plan or PY.

    Uses the data's own forecast where it covers every remaining month, else a statistical one.
    """
    if p.get("agg", "sum") not in ("sum", "count"):
        raise stats.NotEnoughData("averages and levels do not add up to a full-year total")
    p = {"agg": "sum", **p}
    if p.get("exclude"):
        df = df[~df[p["category"]].astype(str).isin(set(p["exclude"]))]
    ac_rows = actual_rows(df, p) if "scenario" in p else df
    s = period_series(ac_rows, p["time_col"], p["measure"], p["agg"], months_only=True)
    last = s.values.index[-1]
    year, done = last.year, last.month
    if done == 12:
        raise stats.NotEnoughData(f"{year} is complete: there is nothing left to forecast")
    now = s.values[s.values.index.year == year]
    if len(now) != done:
        raise stats.NotEnoughData(f"{year} does not start in January")
    left, notes = list(range(done + 1, 13)), []

    fc, source = None, "a statistical forecast"
    col, fm = p.get("scenario_col"), p.get("forecast_measure")
    if fm or (fm is not None and col and labels_for(df[col], "FC")):
        rows = reference_rows(df, {**p, "reference": "FC", "reference_measure": fm,
                                   "reference_scenario": "FC"})
        own = _monthly(rows, p, year)
        if set(left) <= set(own.index):
            fc, source = own[left].tolist(), "the forecast in the data"
        else:
            notes.append("the forecast in the data does not cover every remaining month")
    enough = enough_to_forecast(s)
    if fc is None:
        if not enough:
            raise stats.NotEnoughData(
                f"needs {2 * s.season + 4} complete months to forecast the rest of the year, "
                f"found {len(s.values)}")
        fc = stats.forecast(s.values, len(left), s.season).values

    ref, ref_values = None, None
    if p.get("reference") == "PL":
        plan = _monthly(reference_rows(df, p), p, year)
        if len(plan) == 12:
            ref, ref_values = "PL", plan.tolist()
        else:
            notes.append(f"the plan covers {len(plan)} of 12 months, so it is not the target")
    if ref is None:
        before = s.values[s.values.index.year == year - 1]
        if len(before) == 12:
            ref, ref_values = "PY", before.tolist()
    total = None
    if simulate and enough:
        total = stats.forecast_total(
            s.values, len(left), s.season, already=float(now.sum()),
            target=None if ref_values is None else float(sum(ref_values)))
    names = [pd.Period(year=year, month=i, freq="M").strftime("%b") for i in range(1, 13)]
    return Outlook(year, names, now.tolist() + [None] * len(left), [None] * done + list(fc),
                   ref, ref_values, source, done, s, notes, total)


def _percent(p: float) -> str:
    return "over 99%" if p > 0.99 else "under 1%" if p < 0.01 else f"{p:.0%}"


def _outlook(df, params: dict, label: str, min_rows: int) -> dict:
    o = outlook_data(df, params)
    if o.periods.rows.iloc[-o.periods.season:].min() < min_rows:
        raise stats.NotEnoughData(f"recent months rest on fewer than {min_rows} rows each, "
                                  "which this tier withholds")
    so_far = sum(v for v in o.ac if v is not None)
    text = (f"{label} is heading for {_n(o.expected)} in {o.year}: {_n(so_far)} in the first "
            f"{o.done} months, plus {o.source}.")
    values = {"year": o.year, "months_done": o.done, "so_far": _r(so_far),
              "expected": _r(o.expected), "source": o.source, "notes": o.notes}
    if o.total:
        text += f" From past swings, the total should land between {_n(o.total.low)} and " \
                f"{_n(o.total.high)} (80% range)."
        values.update(low=_r(o.total.low), high=_r(o.total.high), method=o.total.method)
    if o.target is not None:
        name = "the plan" if o.reference == "PL" else f"{o.year - 1}"
        gap = o.expected - o.target
        text += f" That is {_n(abs(gap))} {'above' if gap >= 0 else 'below'} {name} " \
                f"({_n(o.target)})."
        values.update(reference=o.reference, target=_r(o.target), gap=_r(gap))
        if o.total:
            up = params.get("higher_is_better", True)
            chance = o.total.chance if up else 1 - o.total.chance
            goal = "reaching" if up else "staying within"
            text += f" Chance of {goal} {name}, judged from past swings: {_percent(chance)}."
            values.update(chance=round(min(max(chance, 0.01), 0.99), 2), chance_of=goal)
    for note in o.notes:
        text += f" Note: {note}."
    return {"kind": "outlook", "text": text, "values": values}


_ENTITY_NAME = re.compile(
    r"customer|client|account|supplier|vendor|product|stock_?code|sku|item|store|country|agency|"
    r"department|employee|contractor", re.I)


def _typical(rows: pd.DataFrame, m: str, label: str, min_rows: int) -> dict:
    x = rows[m].replace([np.inf, -np.inf], np.nan).dropna()
    if len(x) < 10 * min_rows:  # the outer tenth is shown, so it must hold min_rows too
        raise stats.NotEnoughData(f"needs {max(20, 10 * min_rows)} rows, found {len(x)}")
    d = stats.distribution(x)
    share = d.top_1pct_share if len(x) // 100 >= min_rows else None
    text = (f"Typical {label} per row: {_n(d.median)} (median); 80% lie between "
            f"{_n(d.low)} and {_n(d.high)}.")
    if d.skewed:
        text += f" The average, {_n(d.mean)}, is pulled {'up' if d.mean > d.median else 'down'} " \
                "by a few extreme rows."
    if share is not None and share > 0.05:
        text += f" The largest 1% of rows hold {share:.0%} of the total."
    return {"kind": "typical_value", "text": text, "values": {
        **{k: _r(getattr(d, k)) for k in ("median", "mean", "low", "high")}, "n": d.n,
        "skewed": d.skewed, "top_1pct_share": None if share is None else round(share, 3)}}


def _concentration(rows: pd.DataFrame, profile: DatasetProfile, m: str, label: str,
                   dims: list[str], min_rows: int) -> dict:
    named = [c.name for c in profile.columns if c.role in ("dimension", "id") and not c.pii
             and _ENTITY_NAME.search(c.name) and 10 <= c.n_unique <= 0.5 * profile.n_rows]
    options = named or [d for d in dims if profile.get(d).n_unique >= 10
                        and not PERIOD_PART.match(d)]
    if not options:
        raise stats.NotEnoughData("no customer, product or similar column with 10 or more groups")
    by = options[0]
    totals, counts = _aggregate(rows, by, m, "sum")
    c = stats.concentration(totals)
    top = counts[totals.sort_values(ascending=False).index[:-(-c.n // 10)]]
    if top.sum() < min_rows:
        raise stats.NotEnoughData(f"the largest groups hold fewer than {min_rows} rows")
    return {"kind": "concentration", "text":
            f"The largest 10% of {by} bring {c.top_10pct_share:.0%} of {label}; "
            f"{c.count_for_80pct:,} of {c.n:,} make up 80%.",
            "values": {"by": by, "groups": c.n, "top_10pct_share": round(c.top_10pct_share, 3),
                       "count_for_80pct": c.count_for_80pct}}


_YES = {"true", "yes", "y", "1", "1.0"}
_NO = {"false", "no", "n", "0", "0.0"}


def _rates(df: pd.DataFrame, profile: DatasetProfile, min_rows: int) -> list[dict]:
    """Yes/no columns as a share with its range, and the groups that clearly differ."""
    out, seen = [], []
    df = df.reset_index(drop=True)  # joined files repeat their row labels
    for c in profile.columns:
        if c.pii or c.n_unique != 2 or c.role not in ("boolean", "dimension", "measure"):
            continue
        labels = df[c.name].astype("string").str.strip().str.lower()
        if not set(labels.dropna().unique()) <= _YES | _NO:
            continue
        yes = labels.dropna().isin(_YES)
        k, n = int(yes.sum()), len(yes)
        if min(k, n - k) < max(min_rows, 1) or any(yes.equals(s) for s in seen):
            continue  # too few of one answer, or the same facts under another name
        seen.append(yes)
        r = stats.rate(k, n)
        item = {"kind": "rate", "text": f"{c.name} is yes in {r.rate:.1%} of {n:,} rows "
                f"(95% range {r.low:.1%} to {r.high:.1%}).",
                "values": {"column": c.name, "rate": _r(r.rate), "low": _r(r.low),
                           "high": _r(r.high), "n": n, "groups": []}}
        options = {}
        for d in profile.by_role("dimension"):
            if d.name == c.name or not 2 <= d.n_unique <= 30:
                continue
            g = yes.groupby(df.loc[yes.index, d.name]).agg(["sum", "size"])
            # both answers need enough rows, or a group's answer would be known for certain
            g = g[(g["sum"] >= min_rows) & (g["size"] - g["sum"] >= min_rows)]
            if len(g):
                options[d.name] = g
        # many groups are looked at, so each must clear a higher bar (Bonferroni)
        level = 1 - 0.05 / max(sum(len(g) for g in options.values()), 1)
        by, widest = None, 0.0
        for d, g in options.items():
            groups = []
            for name, (k_g, n_g) in g.iterrows():
                q = stats.rate(int(k_g), int(n_g), level)
                if q.low > r.rate or q.high < r.rate:
                    groups.append({"name": _clip(str(name)), "rate": _r(q.rate), "low": _r(q.low),
                                   "high": _r(q.high), "n": q.n})
            # how much knowing the group changes the picture, weighted by size
            gap = float((g["size"] * (g["sum"] / g["size"] - r.rate).abs()).sum() / n)
            if "code" in d.lower() or pd.api.types.is_numeric_dtype(df[d]):
                gap *= 0.8  # a readable name that says nearly as much is more useful
            if groups and gap > widest:
                by, widest, item["values"]["groups"] = d, gap, groups
        if by:
            far = sorted(item["values"]["groups"], key=lambda x: -abs(x["rate"] - r.rate))
            item["values"].update(by=by, groups=far[:MAX_ITEMS])
            if far:
                item["text"] += f" By {by}, clearly different: " + ", ".join(
                    f"{x['name']} {x['rate']:.1%}" for x in far[:3]) + "."
        out.append(item)
    if not out:
        raise stats.NotEnoughData("no yes/no column with enough rows of each answer")
    return out[:MAX_ITEMS]


def _drivers(df, params: dict, label: str, min_rows: int) -> dict:
    from .render import comparison

    if params["agg"] not in ("sum", "count", "closing"):
        raise stats.NotEnoughData("averages do not add up, so a total change has no drivers")
    ac, ref, name = comparison(df, params)
    cat, m = params["category"], params["measure"]
    months = ""
    t = params.get("period_col", "").removesuffix("__ibcs_year")
    if ("reference" not in params and len(ref) and t in ac.columns
            and pd.api.types.is_datetime64_any_dtype(ac[t])):
        # a month missing on one side would look like a change
        both = set(ac[t].dt.month) & set(ref[t].dt.month)
        if both != set(ac[t].dt.month) | set(ref[t].dt.month):
            ac, ref = ac[ac[t].dt.month.isin(both)], ref[ref[t].dt.month.isin(both)]
            months = f", over the {len(both)} months both have"
    if params["agg"] == "closing" and len(ac) and len(ref):
        ac, ref = closing_rows(ac, params), closing_rows(ref, params)
        t = params.get("time_col") or t
        months = f", at the end of {ac[t].max():%Y-%m}"
    (a, na), (b, nb) = (_aggregate(x, cat, m, params["agg"]) for x in (ac, ref))
    table = stats.drivers(a, b)
    counts = pd.DataFrame({"a": na, "b": nb}).reindex(table.index).fillna(0)
    small = ((counts > 0) & (counts < min_rows)).any(axis=1)
    shown = list(table.index[~small & (table["delta"] != 0)][:MAX_ITEMS])
    # as in expose(): what is left out must not be recoverable by subtracting from the total
    left = [c for c in table.index if c not in shown]
    while shown and small.any() and ((counts.loc[left].sum() > 0)
                                     & (counts.loc[left].sum() < min_rows)).any():
        left.append(shown.pop())
    if not shown:
        raise stats.NotEnoughData(f"no group with at least {min_rows} rows changed")
    total, before = float(table["delta"].sum()), float(table["reference"].sum())
    pct = f" ({total / before:+.1%})" if before > 0 else ""
    rows = [{"name": _clip(str(c)), "delta": _r(table.at[c, "delta"]),
             "share_of_movement": round(float(table.at[c, "share_of_movement"]), 3)}
            for c in shown]
    sign = "+" if total >= 0 else "-"
    top = ", ".join(f"{r['name']} ({'+' if r['delta'] >= 0 else '-'}{_n(abs(r['delta']))})"
                    for r in rows[:3])
    return {"kind": "drivers", "text":
            f"{label} against {name}{months}: {sign}{_n(abs(total))}{pct}. "
            f"Biggest movements by {cat}: {top}.",
            "values": {"reference": name, "category": cat, "total_delta": _r(total),
                       "groups": rows, "groups_not_shown": len(left)}}


def _consistency(df, params: dict, label: str) -> dict:
    from .render import comparison

    ac, ref, name = comparison(df, params)
    ac, ref = (closing_rows(x, params, params["category"]) for x in (ac, ref))
    a, b = (_aggregate(x, params["category"], params["measure"], params["agg"])[0].dropna()
            for x in (ac, ref))
    both = a.index.intersection(b.index)
    c = stats.consistent_change(a[both], b[both])
    side = "above" if c.mean_delta > 0 else "below"
    n_side = c.better if c.mean_delta > 0 else c.n - c.better
    text = f"{label} was {side} {name} in {n_side} of {c.n} months: " + (
        "a consistent gap." if c.consistent else
        "the overall gap could come from a few months rather than a general shift.")
    return {"kind": "consistency", "text": text,
            "values": {"reference": name, "months": c.n, "months_" + side: n_side,
                       "p_value": _r(c.p_value), "consistent": c.consistent}}


def insights(
    df: pd.DataFrame,
    tier: Tier | str = Tier.STATS,
    goal: str | None = None,
    *,
    pii_columns: tuple[str, ...] = (),
    min_group: int = MIN_GROUP,
    profile: DatasetProfile | None = None,
    plan: Plan | None = None,
    coerced: bool = False,
) -> dict:
    """Trend, unusual periods, forecast, and what drove the change against PY, plan or forecast.

    Returns {"findings": [{kind, text, values}], "skipped": [{kind, reason}], ...}. A question
    the data cannot answer is listed under "skipped" with the reason, never guessed.
    """
    tier = Tier.parse(tier)
    if tier < Tier.STATS:
        raise ValueError("insights contain values: they need the STATS tier or higher")
    df = df if coerced else coerce_types(df)
    profile = profile or profile_dataframe(df, pii_columns, coerced=True)
    plan = plan or build_plan(df, tier, goal, profile=profile, coerced=True)
    min_rows = min_group if tier == Tier.STATS else 1  # SAMPLE and FULL show rows anyway
    findings: list[dict] = []
    skipped: list[dict] = []

    def attempt(kind: str, fn, *args) -> None:
        try:
            got = fn(*args)
            findings.extend(got if isinstance(got, list) else [got])
        except stats.NotEnoughData as e:
            skipped.append({"kind": kind, "reason": str(e)})

    first = plan.charts[0].params if plan.charts else {}
    measure, agg = first.get("measure"), first.get("agg")
    label = "Row count" if measure == "*" else str(measure)
    out = {"tier": tier.name, "measure": "rows" if measure == "*" else measure,
           "aggregation": agg, "findings": findings, "skipped": skipped, "caveats": CAVEATS}
    if not plan.charts:
        skipped.append({"kind": "all", "reason": "no measure to analyse"})
        return out

    actual = actual_rows(df, first) if "scenario" in first else df
    dims = list(dict.fromkeys(
        c.params["category"] for c in plan.charts
        if c.kind in ("horizontal_bar", "variance_waterfall") and "category" in c.params))
    look = next((c.params for c in plan.charts if c.kind == "outlook"), None)
    if look:
        attempt("outlook", _outlook, df, look, label, min_rows)
    if measure != "*":
        attempt("typical_value", _typical, actual, measure, label, min_rows)
        if agg in ("sum", "closing"):
            attempt("concentration", _concentration, closing_rows(actual, first), profile,
                    measure, label, dims, min_rows)
    attempt("rate", _rates, actual, profile, min_rows)

    timed = next((c.params for c in plan.charts if c.kind == "time_series"), None)
    if timed is None:
        skipped.append({"kind": "trend, unusual_period, forecast", "reason": "no date column"})
    else:
        try:
            rows = actual_rows(df, timed) if "scenario" in timed else df
            p = period_series(rows, timed["time_col"], measure, agg)
        except stats.NotEnoughData as e:
            skipped.append({"kind": "trend, unusual_period, forecast", "reason": str(e)})
        else:
            out["period"] = {"grain": p.grain, "n": len(p.values), "first": str(p.values.index[0]),
                             "last": str(p.values.index[-1]), "notes": p.notes}
            attempt("trend", _trend, p, label)
            attempt("unusual_period", _anomalies, p, label, min_rows)
            attempt("forecast", _forecast, p, label, min_rows)
    for c in plan.charts:
        if c.status != "ready" and any("quarterly" in i for i in c.issues):
            continue
        if c.kind == "variance_waterfall":
            attempt("drivers", _drivers, df, c.params, label, min_rows)
        elif c.kind == "grouped_column" and c.params["category"].endswith("__ibcs_month"):
            attempt("consistency", _consistency, df, c.params, label)
    return out


def forecast_points(df: pd.DataFrame, params: dict) -> tuple[Periods, list[str], stats.Forecast]:
    """(history, labels ahead, forecast) for a "forecast" chart spec."""
    p = period_series(df, params["time_col"], params["measure"], params.get("agg", "sum"))
    h = int(params.get("horizon") or horizon_for(p))
    return p, labels_ahead(p, h), stats.forecast(np.asarray(p.values), h, p.season)
