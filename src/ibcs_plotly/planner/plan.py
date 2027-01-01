"""Turn a dataset profile into a development plan: what is calculable, what to chart.

The plan is plain JSON-serialisable data. It is meant to be handed to a
developer (or an AI agent) who then builds the chart; `render.render_spec`
can also execute any `ready` chart spec directly.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import pandas as pd

from ..stats import NotEnoughData
from .exposure import Tier
from .profile import (
    ColumnProfile,
    DatasetProfile,
    aggregate_labels,
    coerce_types,
    core_date_bounds,
    level_by_name,
    profile_dataframe,
    unique_labels,
)
from .scenario import (
    PERIOD_PART,
    VERSION_NAME,
    actual_rows,
    comparison_frames,
    find_scenario_column,
    find_scenario_measures,
    labels_for,
    period_keys,
    regular_snapshots,
    version_column,
)

MAX_BAR_CATEGORIES = 30
MAX_PANELS = 12
DAILY_MAX_DAYS = 120  # shorter spans are charted per day; a monthly line would be 1-4 points
DAILY_ROLLING_WINDOW = 7
ROLLING_WINDOW = 3


@dataclass
class Calculation:
    id: str
    name: str
    formula: str
    inputs: list[str]
    feasible: bool
    note: str = ""


CHART_KINDS = ("grouped_column", "horizontal_bar", "variance_waterfall", "small_multiples",
               "time_series", "forecast", "outlook")


@dataclass
class ChartSpec:
    kind: str  # one of CHART_KINDS
    title: str = ""
    params: dict = field(default_factory=dict)
    rationale: str = ""
    status: str = "ready"  # ready | needs_work
    issues: list[str] = field(default_factory=list)


@dataclass
class Plan:
    tier: str
    summary: dict
    calculations: list[Calculation]
    charts: list[ChartSpec]
    warnings: list[str]
    next_steps: list[str]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = ["# Visualization plan", ""]
        s = self.summary
        lines += [f"{s['n_rows']} rows, exposure tier **{self.tier}**.", ""]
        lines += ["## Columns", "", "| column | role | dtype |", "|---|---|---|"]
        lines += [f"| {c['name']} | {c['role']} | {c['dtype']} |" for c in s["columns"]]
        lines += ["", "## Calculations", ""]
        for c in self.calculations:
            mark = "yes" if c.feasible else "no"
            note = f" - {c.note}" if c.note else ""
            lines.append(f"- **{c.name}** ({mark}): `{c.formula}`{note}")
        lines += ["", "## Charts", ""]
        for ch in self.charts:
            lines.append(f"- **{ch.title}** [{ch.kind}, {ch.status}] - {ch.rationale}")
            for i in ch.issues:
                lines.append(f"  - issue: {i}")
        if self.warnings:
            lines += ["", "## Warnings", ""] + [f"- {w}" for w in self.warnings]
        lines += ["", "## Next steps", ""] + [f"{i}. {s}" for i, s in enumerate(self.next_steps, 1)]
        return "\n".join(lines)


def _pick_measure(profile: DatasetProfile, goal: str | None):
    measures = profile.by_role("measure")
    measures = [m for m in measures if m.n_unique] or measures  # an empty column measures nothing
    if goal:
        for m in measures:
            if m.name.lower() in goal.lower():
                return m
    return measures[0] if measures else None


def _dim_rank(d, n_rows: int) -> tuple:
    """Best chart dimension first: ~2-30 readable categories, ID-like text last."""
    n = d.n_unique
    if n > 0.3 * max(n_rows, 1):
        return (3, n)  # looks like a key (invoice, case number)
    if _CODE_LABEL_NAME.search(d.name):
        return (2.5, n)  # iso_code, symbol_code: readable names beat codes
    if n < 2:
        return (2, n)
    if PERIOD_PART.match(d.name) or VERSION_NAME.search(d.name):
        return (1.5, n)  # months and plan years are the time axis, not what drives a result
    if n <= MAX_BAR_CATEGORIES:
        return (0, abs(n - 8))  # closest to a comfortable 8 bars
    return (1, n)


def _time_grain(col: pd.Series) -> tuple[str, int, int]:
    """(grain, span_days, n_months) from the central 98% of dates, so stray dates don't count."""
    lo, hi = core_date_bounds(col)
    core = col[(col >= lo) & (col <= hi)]
    span = max(int((core.max() - core.min()).days), 0)
    grain = "day" if span <= DAILY_MAX_DAYS else "month"
    return grain, span, int(core.dt.to_period("M").nunique())


_CODE_LABEL_NAME = re.compile(r"(iso|code|abbr|abbrev|short_?name)", re.I)


_COST_WORDS = {
    "cost", "costs", "cogs", "opex", "expense", "expenses", "expenditure", "spend", "spending",
    "churn", "attrition", "complaint", "complaints", "defect", "defects", "error", "errors",
    "delay", "delays", "downtime", "outage", "outages", "incident", "incidents", "refund",
    "refunds", "loss", "losses", "waste", "scrap", "debt", "overdue", "absence", "absenteeism",
    "cancellation", "cancellations", "emission", "emissions", "deaths"}
_GOOD_WORDS = {  # "cost_savings", "return_on_ad_spend", "losses_prevented": higher is better
    "saving", "savings", "saved", "avoided", "prevented", "recovered", "reduction", "reduced",
    "profit", "margin", "return", "roi", "roas"}


def _named_like_cost(name: str) -> bool:
    """True when the measure's name says an increase is bad news."""
    words = {w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)}
    return bool(words & _COST_WORDS) and not words & _GOOD_WORDS


def _note_key(note: str) -> str:
    return re.sub(r"[\d.]+% missing", "N% missing", note)


_SECONDARY_TIME = re.compile(
    r"(updated|modified|closed|resolved|due|dropoff|drop_off|end|expire|deleted|processed)", re.I)


def _time_cols(profile: DatasetProfile) -> list:
    """Event-date columns first; 'updated/closed/due' style timestamps last (and never used)."""
    cols = [c for c in profile.by_role("time") if c.n_unique]  # an empty one dates nothing
    primary = [c for c in cols if not _SECONDARY_TIME.search(c.name)]
    return primary or cols


MIN_PERIOD_SHARE = 0.10  # a period holding <10% of the biggest period's rows is stray data
MIN_LIKE_FOR_LIKE = 0.05  # PY rows inside AC's date window, relative to AC rows


def _eligible(counts: pd.Series, notes: list[str], col: str) -> list:
    """Periods with enough rows to compare; drop stray dates (e.g. 3 rows from 2002)."""
    keep = sorted(counts[counts >= MIN_PERIOD_SHARE * counts.max()].index)
    dropped = sorted(set(counts.index) - set(keep))
    if dropped:
        notes.append(f"'{col}': periods {[_py(v) for v in dropped][:5]} hold under "
                     f"{MIN_PERIOD_SHARE:.0%} of the rows of the largest period and were ignored.")
    return keep


def _pick_period(profile: DatasetProfile, df: pd.DataFrame, notes: list[str]):
    """Return (period_col, category_col, n_periods, latest, previous) or None."""
    times = _time_cols(profile)[:1]  # only the primary event date defines periods
    for p in profile.by_role("period"):
        if times:
            both = df[[p.name, times[0].name]].dropna()
            # the same years as the dates: use the dates, which can cut PY to a part-year AC
            if len(both) and (both[p.name] == both[times[0].name].dt.year).mean() > 0.95:
                continue
        years = _eligible(df[p.name].dropna().value_counts(), notes, p.name)
        if len(years) >= 2:
            return p.name, None, len(years), years[-1], years[-2]
    for t in times:
        col = df[t.name].dropna()
        if col.empty:
            continue
        years = _eligible(col.dt.year.value_counts(), notes, t.name)
        if len(years) < 2:
            continue
        cur = years[-1]
        last = col[col.dt.year == cur].max()
        n_cur = int((col.dt.year == cur).sum())
        md = col.dt.month * 100 + col.dt.day
        for prev in reversed(years[:-1]):
            n_prev = int(((col.dt.year == prev) & (md <= last.month * 100 + last.day)).sum())
            if n_prev >= MIN_LIKE_FOR_LIKE * n_cur:
                return (f"{t.name}__ibcs_year", f"{t.name}__ibcs_month", len(years),
                        _py(cur), _py(prev))
        notes.append(f"'{t.name}': no earlier year has data for the same dates as {_py(cur)}; "
                     "comparison charts skipped.")
    return None


_REFERENCE_NAME = {"PL": "plan/budget", "FC": "forecast", "PY": "previous year"}


def _scenario_charts(df, profile, m, ml, agg, dims, params, refs, polarity, excludes, reveal,
                     warnings) -> list[ChartSpec]:
    """AC against plan, forecast (or a PY scenario): by period, and the drivers by dimension.

    params: how to find the actuals; refs: {symbol: extra params that find the reference}.
    """
    t = params.get("time_col")
    keys = period_keys(profile, t)
    years = [c.name for c in profile.by_role("period")]
    pcol = f"{t}__ibcs_year" if t else (years[0] if years else None)
    part = next((k for k in keys if k != t and k not in years), None)
    cat = f"{t}__ibcs_month" if t else part
    drivers = [d for d in dims if d.name not in keys]
    out = []
    for sym, extra in refs.items():
        base = {**params, "measure": m, "agg": agg, "reference": sym, **extra, **polarity,
                **({"match_on": keys} if keys else {}),
                **({"period_col": pcol, "current": "latest"} if pcol else {})}
        probe = df if not t else df.assign(**{pcol: df[t].dt.year})
        try:
            ac, ref = comparison_frames(probe, base)
        except ValueError:
            warnings.append(f"No period has both actuals and {_REFERENCE_NAME[sym]} values: "
                            f"AC vs {sym} charts skipped.")
            continue
        issues = []
        if t and reveal:
            everything = actual_rows(probe, base)
            everything = everything[everything[pcol] == ac[pcol].iloc[0]]
            months, used = (x[t].dt.to_period("M") for x in (everything, ac))
            if used.nunique() < 0.5 * months.nunique():
                issues.append(f"{_REFERENCE_NAME[sym]} exists for {used.nunique()} of "
                              f"{months.nunique()} months: if it is quarterly or yearly, spread it "
                              "over the months first")
            last = ac[t].max()
            daily = ac[t].dt.normalize().nunique() > 2 * used.nunique()
            if daily and last.day < last.days_in_month - 3 \
                    and ref[t].dt.normalize().nunique() <= 2 * used.nunique():
                warnings.append(
                    f"Actuals stop on {last.date()}, but the {_REFERENCE_NAME[sym]} covers that "
                    f"whole month: the last month of AC vs {sym} is not like-for-like.")
        status = "needs_work" if issues else "ready"
        fair = f"Only periods with both actuals and {_REFERENCE_NAME[sym]} are compared."
        if cat or drivers:
            by = cat or drivers[0].name
            out.append(ChartSpec(
                "grouped_column", f"{ml}: AC vs {sym} by {by.split('__ibcs_')[-1]}",
                {**base, "category": by, **({"exclude": excludes[by]} if by in excludes else {})},
                fair, status, list(issues)))
        if drivers:
            d = drivers[0].name
            out.append(ChartSpec(
                "variance_waterfall", f"{ml} variance AC-{sym} by {d}",
                {**base, "category": d, "top_n": MAX_BAR_CATEGORIES,
                 **({"exclude": excludes[d]} if d in excludes else {})},
                f"Shows what drives the gap to {_REFERENCE_NAME[sym]}. {fair}",
                status, list(issues)))
    return out


def build_plan(
    df: pd.DataFrame,
    tier: Tier | str = Tier.SCHEMA,
    goal: str | None = None,
    *,
    profile: DatasetProfile | None = None,
    pii_columns: tuple[str, ...] = (),
    coerced: bool = False,
) -> Plan:
    """coerced: `df` is already the output of `coerce_types`; skip converting it again."""
    tier = Tier.parse(tier)
    df = df if coerced else coerce_types(df)
    profile = profile or profile_dataframe(df, pii_columns, coerced=True)
    measure = _pick_measure(profile, goal)
    dims = [d for d in profile.by_role("dimension") if not d.pii]
    warnings: list[str] = []
    calcs: list[Calculation] = []
    charts: list[ChartSpec] = []

    grouped_notes: dict[str, list] = {}
    reveal = tier >= Tier.STATS  # value-derived detail (counts, ranges, %) needs STATS
    for c in profile.columns:
        if c.pii:
            warnings.append(
                f"'{c.name}' looks like PII: masked in SAMPLE/FULL, excluded from charts.")
        if reveal:
            for note in c.notes:
                grouped_notes.setdefault(_note_key(note), []).append(c)
    for note, cols in grouped_notes.items():
        if len(cols) <= 3:
            warnings += [f"'{c.name}': {n}" for c in cols for n in c.notes
                         if _note_key(n) == note]
        elif note.startswith("N% missing"):
            worst = sorted(cols, key=lambda c: -c.null_pct)[:5]
            warnings.append(f"{len(cols)} columns are over 20% missing, e.g. "
                            + ", ".join(f"'{c.name}' ({c.null_pct:g}%)" for c in worst) + ".")
        else:
            warnings.append(f"{len(cols)} columns: {note} (e.g. "
                            + ", ".join(f"'{c.name}'" for c in cols[:4]) + ").")
    agg_dims: dict[str, list[str]] = {}
    if reveal:
        warnings += profile.notes
        for d in dims:
            labels = aggregate_labels(df[d.name])
            if labels:
                agg_dims[d.name] = labels
                warnings.append(
                    f"'{d.name}' mixes totals/regions ({labels[:3]}) with detail rows: charts "
                    "exclude them so totals are not double counted.")
        for d in dims:
            if 1 < d.n_unique <= 500:
                raw = unique_labels(df[d.name])
                norm = raw.str.strip().str.casefold().nunique()
                if norm < raw.nunique():
                    warnings.append(
                        f"'{d.name}': {raw.nunique()} labels collapse to {norm} after trimming "
                        "and ignoring case; clean them before charting.")

    dims = sorted(dims, key=lambda d: _dim_rank(d, profile.n_rows))
    if measure is None and (dims or _time_cols(profile)):
        warnings.append(
            "No numeric measure found: charting row counts (events per category/period).")
        measure = ColumnProfile(name="*", dtype="rows", role="measure", n_unique=0, null_pct=0.0)
    if measure is None:
        warnings.append("No numeric measure found: nothing to chart as a business metric.")
        return _finish(profile, tier, calcs, charts, warnings)

    time_cols = _time_cols(profile)
    scenario_col = find_scenario_column(profile, df)
    refs: dict[str, dict] = {}
    actuals: dict = {}  # params that keep plan and forecast values out of every chart
    if scenario_col:
        dims = [d for d in dims if d.name != scenario_col]
        actuals = {"scenario_col": scenario_col, "scenario": "AC"}
        refs = {s: {} for s in ("PL", "FC", "PY") if labels_for(df[scenario_col], s)}
        warnings.append(f"'{scenario_col}' separates actuals from plan or forecast rows: charts "
                        "use the actual rows, and compare the others with them.")
        if not refs:
            warnings.append(f"The plan or forecast label in '{scenario_col}' is not a standard one "
                            "(several versions?): to compare, set reference to PL or FC and "
                            "reference_scenario to the label.")
    elif measure.name != "*":
        actual, found = find_scenario_measures(profile, measure.name)
        if found:
            measure = profile.get(actual)
            actuals = {"scenario": "AC"}
            refs = {s: {"reference_measure": c} for s, c in found.items()}
            warnings.append(f"'{actual}' is read as actuals, compared with "
                            + ", ".join(f"'{c}' ({s})" for s, c in found.items()) + ".")
    if actuals and time_cols:
        actuals["time_col"] = time_cols[0].name
    everything = df
    for sym in list(refs):
        v = version_column(profile, df, {**actuals, **refs[sym], "measure": measure.name,
                                         "reference": sym})
        if v:
            del refs[sym]
            warnings.append(f"'{v}' holds several versions of the {_REFERENCE_NAME[sym]} for the "
                            f"same period: keep one version to compare AC with {sym}.")
    if actuals:
        df = actual_rows(df, {**actuals, "measure": measure.name})
        if df.empty:
            warnings.append("No actual values yet: nothing to compare with the plan or forecast.")
            df, actuals, refs = everything, {}, {}

    time_cols = [c for c in time_cols if df[c.name].notna().any()]  # the actual rows may lack them
    m = measure.name
    ml = "rows" if m == "*" else m
    # Ratios/rates must be averaged, never summed. The name is public; a value-based
    # guess (0..1 range, "%" text) counts as data and is only applied from STATS up.
    is_ratio = measure.ratio == "name" or (measure.ratio is not None and reveal)
    agg = "count" if m == "*" else ("mean" if is_ratio else "sum")
    if agg == "sum" and level_by_name(m):
        groups = [d.name for d in dims[:1]] + [
            c.name for c in profile.by_role("id") if c.n_unique <= 0.5 * profile.n_rows]
        if not time_cols:
            if any(PERIOD_PART.match(d.name) for d in dims):
                agg = "mean"
                warnings.append(
                    f"'{ml}' is a level (like headcount or a balance), which must not be added up "
                    "over months. Without a date column charts average it per row: add a date for "
                    "closing values.")
        elif reveal and not regular_snapshots(df, {"time_col": time_cols[0].name, "measure": m},
                                              groups):
            agg = "mean"
            warnings.append(
                f"'{ml}' is a level (like headcount or a balance), but not every group reports on "
                "the same dates, so there is no common closing date: charts average it per row.")
        else:
            agg = "closing"
            warnings.append(
                f"'{ml}' is a level (like headcount or a balance): it is added up across groups "
                "but not over time. Each period shows its last date. If it is a flow, set agg to "
                "sum in the chart spec.")
    level = {"time_col": time_cols[0].name} if agg == "closing" else {}
    adds_up = not is_ratio and not (level or agg == "mean")  # over time
    if is_ratio and reveal:
        warnings.append(
            f"'{ml}' looks like a ratio, price or reading: charts average it. If it "
            "adds up, set agg to sum in the chart spec. For a weighted rate, compute "
            "numerator / denominator per group instead.")
    polarity: dict = {}  # added to the specs of charts that color variance
    if _named_like_cost(m):
        if reveal and measure.mean is not None and measure.mean < 0:
            warnings.append(
                f"'{ml}' is named like a cost but is mostly negative: read as costs booked with a "
                "minus sign, so an increase stays green. Otherwise set higher_is_better to false.")
        else:
            polarity = {"higher_is_better": False}
            warnings.append(
                f"'{ml}' is named like a cost: increases are red and decreases green. "
                "If more is good, set higher_is_better to true in the chart spec.")
    period_notes: list[str] = []
    period = _pick_period(profile, df, period_notes)
    if reveal:
        warnings += period_notes
    cur, prev = ("latest", "previous") if not reveal or period is None else (
        _py(period[3]), _py(period[4]))

    calcs.append(Calculation("total", f"{agg.title()} {ml}", f"{agg}({ml})", [m], True))
    has_neg = measure.has_negatives and reveal  # sign is a value: only report from STATS up
    if is_ratio:
        calcs.append(Calculation("share", f"Share of total {ml}", "n/a", [m], False,
                                 "shares of a ratio are meaningless; compare averages instead"))
    elif has_neg:
        calcs.append(Calculation("share", f"Share of total {ml}", f"{ml} / sum({ml})", [m], False,
                                 "negatives make shares misleading; use ranking instead"))
    elif dims:
        calcs.append(Calculation("share", f"Share of total {ml}", f"sum({ml}) by dim / sum({ml})",
                                 [m, dims[0].name], True,
                                 "" if reveal else "verify values are non-negative"))
        calcs.append(Calculation("rank", f"Rank by {ml}", f"sort({agg}({ml}) by dim, desc)",
                                 [m, dims[0].name], True))

    if period:
        pcol = period[0]
        calcs += [
            Calculation("delta", f"Variance {ml} AC-PY", f"{agg}({ml})[AC] - {agg}({ml})[PY]",
                        [m, pcol], True),
            Calculation("delta_pct", f"Variance % {ml}", "(AC - PY) / PY * 100", [m, pcol], True,
                        "undefined where PY is zero or negative; shown as n/a"),
        ]
    else:
        calcs.append(Calculation("delta", f"Variance {ml} AC-PY", "needs two periods", [m], False,
                                 "no year/date column with at least 2 distinct years"))

    if time_cols:
        t = time_cols[0].name
        grain, span, n_months = _time_grain(df[t].dropna())
        grain = grain if reveal else "month"  # span is a value: SCHEMA plans stay generic
        unit, win = ("day", DAILY_ROLLING_WINDOW) if grain == "day" else ("month", ROLLING_WINDOW)
        enough = (span >= 2 * win) if grain == "day" else n_months >= win
        enough = enough or not reveal
        calcs += [
            Calculation("trend", f"{ml} by {unit}", f"{agg}({ml}) grouped by {unit}({t})",
                        [m, t], True),
            Calculation("rolling", f"{win}-{unit} rolling {ml}",
                        f"rolling_mean({unit}ly {agg}({ml}), window={win})", [m, t],
                        enough,
                        "" if enough else f"only {n_months} months / {span} days of data"
                        if reveal else "needs enough history; verify at STATS"),
            Calculation("ytd", f"{ml} year-to-date", "cumsum within year", [m, t], adds_up,
                        "" if adds_up else f"cumulating a {'level' if level else 'ratio'} is "
                        "meaningless"),
        ]

    # 1. AC vs PY columns over time / category
    if period:
        pcol, ccol, _, _, _ = period
        cat = ccol or (dims[0].name if dims else None)
        if cat:
            cat_label = cat.split("__ibcs_")[-1]
            charts.append(ChartSpec(
                "grouped_column", f"{ml}: AC vs PY by {cat_label}",
                dict(measure=m, period_col=pcol, category=cat, current=cur, previous=prev,
                     agg=agg, **level, **polarity,
                     **({"exclude": agg_dims[cat]} if cat in agg_dims else {})),
                "Two periods are present, so IBCS AC/PY columns with a variance pin apply. "
                "If AC is a part-period, PY is cut to the same dates (like-for-like).",
            ))
    # 2. ranked composition
    if dims:
        d = dims[0]
        issues = []
        if d.n_unique > MAX_BAR_CATEGORIES:
            issues.append(
                f"{d.n_unique} categories: cap at top {MAX_BAR_CATEGORIES} + 'Other'"
                if reveal else f"many categories: cap at top {MAX_BAR_CATEGORIES} + 'Other'")
        params = dict(measure=m, category=d.name, agg=agg, top_n=MAX_BAR_CATEGORIES, **level)
        if d.name in agg_dims:
            params["exclude"] = agg_dims[d.name]
        if period:
            params.update(period_col=period[0], current=cur, previous=prev)
        charts.append(ChartSpec(
            "horizontal_bar", f"{ml} by {d.name}", params,
            "Composition as sorted bars (IBCS discourages pies).",
            "needs_work" if issues else "ready", issues,
        ))
        # 3. variance waterfall
        if period:
            wf_issues = (["negative values: check sign convention"] if has_neg else [])
            charts.append(ChartSpec(
                "variance_waterfall", f"{ml} variance AC-PY by {d.name}",
                dict(measure=m, category=d.name, period_col=period[0], current=cur,
                     previous=prev, agg=agg, top_n=MAX_BAR_CATEGORIES, **level,
                     **polarity,
                     **({"exclude": agg_dims[d.name]} if d.name in agg_dims else {})),
                "Shows which categories drive the net change.",
                "needs_work" if wf_issues else "ready", wf_issues,
            ))
    # 4. small multiples
    if time_cols and dims and 2 <= dims[0].n_unique <= MAX_PANELS:
        charts.append(ChartSpec(
            "small_multiples", f"{ml} trend per {dims[0].name}",
            dict(measure=m, time_col=time_cols[0].name, panel=dims[0].name, agg=agg,
                 **({"grain": grain} if reveal else {}),
                 **({"exclude": agg_dims[dims[0].name]} if dims[0].name in agg_dims else {})),
            "Comparable trends on one shared scale (IBCS CHECK rule).",
        ))

    # 5. time-series calculations
    if time_cols:
        t = time_cols[0].name
        base = dict(measure=m, time_col=t, agg=agg)
        if period:
            base.update(period_col=period[0], current=cur, previous=prev)
        if reveal:
            base["grain"] = grain
        label = "over time" if not reveal else f"by {unit}"
        charts.append(ChartSpec(
            "time_series", f"{ml} {label}", dict(base, calc="trend"),
            f"{unit.title()}ly trend; AC against PY when two years exist."))
        if adds_up:
            charts.append(ChartSpec(
                "time_series", f"{ml} year-to-date", dict(base, calc="ytd"),
                "Cumulative total within each year, AC against PY."))
        if enough:
            charts.append(ChartSpec(
                "time_series", f"{ml} {win}-{unit if reveal else 'period'} rolling",
                dict(base, calc="rolling", window=win),
                f"Smooths noise; the raw {unit}ly series is shown behind it."))

        if reveal and "FC" not in refs:
            from .insights import (  # insights builds on this module
                enough_to_forecast,
                horizon_for,
                period_series,
            )

            try:
                series = period_series(df, t, m, agg)
            except NotEnoughData:
                series = None
            if series is not None and enough_to_forecast(series):
                charts.append(ChartSpec(
                    "forecast", f"{ml}: next {horizon_for(series)} {series.grain}s",
                    dict(measure=m, time_col=t, agg=agg, horizon=horizon_for(series)),
                    "A statistical forecast with an 80% range, assuming the past pattern "
                    "continues. Known events are not in it."))

    if actuals:
        for c in charts:
            c.params = {**actuals, **c.params}
    if period:
        refs.pop("PY", None)  # the dates already give a previous year
    if refs and m != "*":
        compared = _scenario_charts(everything, profile, m, ml, agg, dims, actuals, refs,
                                    polarity, agg_dims, reveal, warnings)
        charts = compared + charts
        for sym in dict.fromkeys(c.params["reference"] for c in compared):
            calcs.append(Calculation(
                f"delta_{sym.lower()}", f"Variance {ml} AC-{sym}", f"{agg}(AC) - {agg}({sym})",
                [m], True, "over the periods that have both"))
    if reveal and time_cols and agg in ("sum", "count"):
        from .insights import outlook_data  # insights builds on this module

        base = {**actuals, "measure": m, "time_col": time_cols[0].name, "agg": agg, **polarity}
        if "PL" in refs:
            base.update(reference="PL", **refs["PL"])
        if "FC" in refs:
            base["forecast_measure"] = refs["FC"].get("reference_measure", "")
        if agg_dims and dims and dims[0].name in agg_dims:
            base.update(category=dims[0].name, exclude=agg_dims[dims[0].name])
        try:
            o = outlook_data(everything, base, simulate=False)
        except (NotEnoughData, ValueError):
            o = None
        if o is not None:
            charts.insert(0, ChartSpec(
                "outlook", f"{ml}: {o.year} full-year outlook", base,
                f"Actuals so far, then {o.source} for the remaining months"
                + (f", against {o.reference}." if o.reference else ".")))

    if not charts:
        warnings.append("No IBCS chart fits: need a dimension or two comparable periods.")
    return _finish(profile, tier, calcs, charts, warnings)


def _py(v):
    return v.item() if hasattr(v, "item") else v


def _finish(profile, tier, calcs, charts, warnings) -> Plan:
    steps = [
        "Confirm the chosen measure and aggregation (sum/mean/closing) with the business owner.",
        "Resolve every chart with status 'needs_work' (see issues).",
        "Render ready specs with ibcs_plotly.planner.render_spec(df, spec) and review.",
        "Wire the figures into the host app (Streamlit, Dash, Jupyter, or a web API).",
    ]
    return Plan(
        tier=tier.name,
        summary={"n_rows": profile.n_rows, "columns": [
            {"name": c.name, "role": c.role, "dtype": c.dtype}
            for c in profile.columns if not c.pii
        ]},
        calculations=calcs, charts=charts, warnings=sorted(set(warnings)), next_steps=steps,
    )
