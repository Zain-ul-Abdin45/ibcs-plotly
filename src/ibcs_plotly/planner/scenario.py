"""Actual, plan/budget and forecast: recognise them in a dataset and line them up fairly.

Two layouts are understood:
    columns   revenue_actual | revenue_budget | revenue_forecast   (or revenue | budget)
    rows      scenario | amount, where scenario is Actual / Budget / Forecast

Specs name scenarios by IBCS symbol (AC, PL, FC, PY), so a plan never quotes the data's labels.
"""

from __future__ import annotations

import re

import pandas as pd

from .profile import DatasetProfile, unique_labels

SCENARIOS = ("AC", "PL", "FC", "PY")
MAX_LABELS = 20
# Most specific first: with both "Budget" and "Target" rows, PL means the budget.
_LABELS = {
    "AC": ("actual", "actuals", "act", "ac"),
    "PL": ("budget", "adopted budget", "approved budget", "original budget", "bud", "bu",
           "plan", "planned", "pl", "target"),
    "FC": ("forecast", "forecasted", "fcst", "fc", "outlook"),
    "PY": ("previous year", "prior year", "last year", "py"),
}
_COLUMN_WORDS = {
    "AC": ("actual", "actuals"),
    "PL": ("budget", "budgeted", "plan", "planned", "target"),
    "FC": ("forecast", "forecasted", "fcst"),
    "PY": ("py",),
}
_FILLER = {"mid", "year", "adopted", "approved"}  # "mid_year_forecast" is the forecast
PERIOD_PART = re.compile(
    r"^(fiscal|calendar)?[_ ]?(month|quarter|qtr|week|period)[_ ]?(name|no|num|number)?$", re.I)


VERSION_NAME = re.compile(
    r"(^|[\W_])(version|revision|vintage)($|[\W_])|(plan|budget|forecast)[\W_]?(year|date|month)",
    re.I)


def _words(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", text)]


def split_name(name: str) -> tuple[str | None, tuple[str, ...]]:
    """'revenue_budget' -> ('PL', ('revenue',)); a name without a scenario word -> (None, ...)."""
    words = _words(name)
    for symbol, known in _COLUMN_WORDS.items():
        for w in words:
            if w in known:
                rest = list(words)
                rest.remove(w)
                return symbol, tuple(r for r in rest if r not in _FILLER)
    return None, tuple(words)


def labels_for(s: pd.Series, scenario: str) -> list[str]:
    """Labels in `s` that mean `scenario`: a symbol such as "PL", or else a label taken as is."""
    labels = list(unique_labels(s))
    if scenario not in SCENARIOS:
        return [v for v in labels if v == scenario]
    for word in _LABELS[scenario]:
        found = [v for v in labels if " ".join(re.split(r"[\W_]+", v.strip().lower())) == word]
        if found:
            return found
    return []


def find_scenario_column(profile: DatasetProfile, df: pd.DataFrame) -> str | None:
    """The column that labels rows as actual or plan/forecast, if there is one."""
    for c in profile.by_role("dimension"):
        if not 2 <= c.n_unique <= MAX_LABELS or pd.api.types.is_numeric_dtype(df[c.name]):
            continue
        if not labels_for(df[c.name], "AC"):
            continue
        # "Budget v2" counts as well: those rows must not be added to the actuals either
        planned = {label for s in ("PL", "FC", "PY") for label in _LABELS[s]}
        if any(set(_words(v)) & planned or labels_for(pd.Series([v]), "PY")
               for v in unique_labels(df[c.name])):
            return c.name
    return None


def find_scenario_measures(profile: DatasetProfile, measure: str) -> tuple[str, dict[str, str]]:
    """(actual column, {symbol: column}) for the measure the plan picked.

    Columns pair up when their names match apart from the scenario word. A bare "budget" column
    pairs with the only other measure; with several it is left alone, as it could belong to any.
    """
    measures = profile.by_role("measure")
    parts = {m.name: split_name(m.name) for m in measures}
    symbol, stem = parts.get(measure, (None, ()))
    if symbol not in (None, "AC"):  # the plan picked the budget: chart the actuals instead
        actual = next((n for n, (s, r) in parts.items() if s in (None, "AC") and r == stem), None)
        plain = [n for n, (s, _) in parts.items() if s is None]
        if actual is None and not stem and len(plain) == 1:
            actual = plain[0]
        if actual is None:
            return measure, {}
        measure, (symbol, stem) = actual, parts[actual]
    only_plain = symbol is None and sum(s is None for s, _ in parts.values()) == 1
    refs: dict[str, str] = {}
    for sym in ("PL", "FC", "PY"):
        found = [n for n, (s, r) in parts.items() if s == sym and (r == stem or
                                                                  (not r and only_plain))]
        if found:
            order = _COLUMN_WORDS[sym]
            refs[sym] = min(found, key=lambda n: min(
                order.index(w) for w in _words(n) if w in order))
    return measure, refs


def version_column(profile: DatasetProfile, df: pd.DataFrame, p: dict) -> str | None:
    """A column holding several versions of the plan for the same month, if there is one.

    Adding up "the 2026 budget as of 2025" and "as of 2026" would double it.
    """
    t = p.get("time_col")
    for c in profile.columns:
        if c.pii or c.name in (t, p.get("scenario_col"), p["measure"]) \
                or not VERSION_NAME.search(c.name):
            continue
        ref = reference_rows(df, p)
        ref = ref[ref[c.name].notna()]
        key = ref[t].dt.to_period("M") if t else pd.Series(0, index=ref.index)
        if len(ref) and ref.groupby(key)[c.name].nunique().max() > 1:
            return c.name
    return None


def reference_rows(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Plan, forecast or PY rows for every period; their values end up in the measure column."""
    m, col = p["measure"], p.get("scenario_col")
    if col:
        want = p.get("reference_scenario", p["reference"])
        ref = df[df[col].astype(str).isin(labels_for(df[col], want))]
    elif p.get("reference_measure"):
        ref = df[df[p["reference_measure"]].notna()]
        ref = ref.assign(**{m: ref[p["reference_measure"]]})
    else:
        raise ValueError("a spec with 'reference' needs 'scenario_col' or 'reference_measure'")
    t = p.get("time_col")
    if t in ref.columns and m in ref.columns and len(ref):
        # a month of nothing but zeros has no plan yet; comparing with it would be meaningless
        month = ref[t].dt.to_period("M")
        ref = ref[ref[m].fillna(0).ne(0).groupby(month).transform("any").astype(bool)]
    return ref


def period_keys(profile: DatasetProfile, time_col: str | None) -> list[str]:
    """Columns that say which period a row belongs to."""
    keys = [time_col] if time_col else []
    keys += [c.name for c in profile.by_role("period")]
    return keys + [c.name for c in profile.by_role("dimension") if PERIOD_PART.match(c.name)]


def actual_rows(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Rows holding actuals: not plan rows, and not future months waiting for a number."""
    col, m, t = p.get("scenario_col"), p.get("measure"), p.get("time_col")
    if col:
        labels = labels_for(df[col], p.get("scenario", "AC"))
        if not labels:
            raise ValueError(f"no rows in {col!r} for scenario {p.get('scenario', 'AC')!r}")
        df = df[df[col].astype(str).isin(labels)]
    if m not in df.columns:
        return df  # counting rows
    if not col:
        df = df[df[m].notna()]
    if t in df.columns:
        # planning files often fill the months ahead with 0
        filled = df.loc[df[m].fillna(0) != 0, t]
        if len(filled):
            df = df[~(df[t] > filled.max())]
    return df


def _keys(df: pd.DataFrame, cols: list[str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([
        df[c].dt.to_period("M").astype(object) if pd.api.types.is_datetime64_any_dtype(df[c])
        else df[c] for c in cols])


def comparison_frames(df: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(actual rows, reference rows) for a spec with "reference", over the same periods.

    Works the same for both layouts.
    """
    ac, ref = actual_rows(df, p), reference_rows(df, p)
    pc = p.get("period_col")
    if pc:
        both = sorted(set(ac[pc].dropna()) & set(ref[pc].dropna()))
        cur = both[-1] if both and p.get("current") in (None, "latest") else p.get("current")
        ac, ref = ac[ac[pc] == cur], ref[ref[pc] == cur]
    cols = p.get("match_on") or []
    if cols and len(ac) and len(ref):
        ka, kr = _keys(ac, cols), _keys(ref, cols)
        ac, ref = ac[ka.isin(kr)], ref[kr.isin(ka)]
    if ac.empty or ref.empty:
        raise ValueError(f"no period has both actuals and {p['reference']} values")
    return ac, ref
