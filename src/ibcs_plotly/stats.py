"""Statistics for business series: trend, unusual periods, drivers, consistency, forecast.

Plain numpy, and independent of the charts and the planner. Every function takes values in time
order and says so when there is too little data, instead of returning a weak answer.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import product
from statistics import NormalDist

import numpy as np
import pandas as pd

MIN_POINTS = 8
MAX_POINTS = 1000  # longer histories use the most recent values


class NotEnoughData(ValueError):
    """The series is too short or too flat for the question."""


class _Result:
    def to_dict(self) -> dict:
        return asdict(self)


def _series(y, minimum: int = MIN_POINTS) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("values must be a flat list without gaps: fill or drop missing periods")
    if len(y) < minimum:
        raise NotEnoughData(f"needs at least {minimum} periods, got {len(y)}")
    return y[-MAX_POINTS:]


# --- trend -------------------------------------------------------------------------------------

@dataclass
class Trend(_Result):
    direction: str  # "up" | "down" | "none": none means not distinguishable from noise
    slope: float  # typical change per period
    low: float  # confidence interval of the slope
    high: float
    p_value: float
    n: int
    seasonal: bool  # compared like with like (January with January)


def _autocorrelation_factor(resid: np.ndarray) -> float:
    """How much neighbouring periods resembling each other overstates the evidence (>= 1)."""
    n = len(resid)
    r = resid - resid.mean()
    denom = float(r @ r)
    if denom == 0:
        return 1.0
    total = 0.0
    for k in range(1, max(2, n // 4)):
        rho = float(r[:-k] @ r[k:]) / denom + 1 / n  # small-sample bias of rho is about -1/n
        if rho < 1.645 / math.sqrt(n):
            break
        total += (1 - k / n) * rho
    return 1 + 2 * total


def trend(y, season: int | None = None, confidence: float = 0.95) -> Trend:
    """Is the series rising or falling, beyond noise?

    Mann-Kendall test with the Theil-Sen slope: a few extreme periods cannot create a trend.
    With `season` (12 for months) only the same season of different years is compared, which
    needs two full cycles: in less than that, a normal yearly rise looks just like a trend.
    Evidence is discounted when neighbouring periods are alike, but strongly drifting series still
    give false alarms, so prefer confidence=0.99 for them.
    """
    seasonal = bool(season and season > 1)
    y = _series(y, minimum=max(MIN_POINTS, 2 * season) if seasonal else MIN_POINTS)
    n = len(y)
    step = season if seasonal else 1
    i, j = np.triu_indices(n, 1)
    same = (j - i) % step == 0
    i, j = i[same], j[same]
    diff = y[j] - y[i]
    slopes = np.sort(diff / (j - i))
    slope = float(np.median(slopes))

    var = 0.0
    for s in range(step):
        part = y[s::step]
        m = len(part)
        ties = np.unique(part, return_counts=True)[1]
        var += (m * (m - 1) * (2 * m + 5) - (ties * (ties - 1) * (2 * ties + 5)).sum()) / 18
    resid = y - slope * np.arange(n)
    if seasonal:
        resid = resid - np.array([np.median(resid[s::step]) for s in range(step)])[
            np.arange(n) % step]
    var *= _autocorrelation_factor(resid)
    if var <= 0:
        return Trend("none", 0.0, 0.0, 0.0, 1.0, n, seasonal)

    score = float(np.sign(diff).sum())
    z = (score - np.sign(score)) / math.sqrt(var)
    p = 2 * (1 - NormalDist().cdf(abs(z)))
    half = NormalDist().inv_cdf(0.5 + confidence / 2) * math.sqrt(var)
    lo = int(np.clip((len(slopes) - half) / 2, 0, len(slopes) - 1))
    hi = int(np.clip((len(slopes) + half) / 2, 0, len(slopes) - 1))
    direction = "none" if p >= 1 - confidence or slope == 0 else ("up" if slope > 0 else "down")
    return Trend(direction, slope, float(slopes[lo]), float(slopes[hi]), float(p), n, seasonal)


# --- unusual periods -----------------------------------------------------------------------------

@dataclass
class Anomaly(_Result):
    index: int  # position in the series passed in
    value: float
    expected: float
    score: float  # robust standard deviations from expected


def anomalies(y, season: int | None = None, threshold: float = 4.0) -> list[Anomaly]:
    """Periods far from what their neighbours (and the same season in other years) suggest.

    Uses medians, so an extreme period does not hide itself. Seasonality needs three full
    cycles; with fewer, a yearly peak can be reported as unusual.
    """
    full = np.asarray(y, dtype=float)
    y = _series(y)
    n, offset = len(y), len(full) - len(y)
    seasonal = bool(season and season > 1 and n >= 3 * season)
    width = season if seasonal else min(7, n)
    half = width // 2

    def level(v):
        # near the ends the window leans inwards; a slope there would bias a plain median
        pos = np.arange(n)
        out = np.empty(n)
        for t in range(n):
            a = min(max(t - half, 0), n - min(2 * half + 1, n))
            w = slice(a, a + 2 * half + 1)
            x, part = pos[w], v[w]
            ii, jj = np.triu_indices(len(x), 1)
            b = np.median((part[jj] - part[ii]) / (x[jj] - x[ii]))
            out[t] = np.median(part - b * (x - t))
        return out

    expected = level(y)
    if seasonal:
        rest = y - expected
        pattern = np.array([np.median(rest[s::season]) for s in range(season)])
        pattern = (pattern - pattern.mean())[np.arange(n) % season]
        expected = level(y - pattern) + pattern
    resid = y - expected
    spread = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    spread = max(spread, 1e-9 * float(np.abs(y).max() or 1))
    # fitted values sit closer to the data than new data would: widen for the degrees used
    spread *= math.sqrt(width / (width - 2)) if width > 2 else 1
    return [Anomaly(t + offset, float(y[t]), float(expected[t]), float(resid[t] / spread))
            for t in range(n) if abs(resid[t]) > threshold * spread]


# --- what drove a change -------------------------------------------------------------------------

def drivers(ac: pd.Series, reference: pd.Series) -> pd.DataFrame:
    """Change per category, biggest first: ac, reference, delta, and share of all movement.

    `share_of_movement` uses absolute changes, so it stays meaningful when increases and
    decreases cancel out. Categories missing on one side count as 0 there.
    """
    out = pd.DataFrame({"ac": ac, "reference": reference}).fillna(0.0).astype(float)
    out["delta"] = out["ac"] - out["reference"]
    total = out["delta"].abs().sum()
    out["share_of_movement"] = out["delta"].abs() / total if total else 0.0
    return out.loc[out["delta"].abs().sort_values(ascending=False, kind="stable").index]


@dataclass
class Consistency(_Result):
    mean_delta: float
    p_value: float
    better: int  # periods where ac is above the reference
    n: int
    consistent: bool  # the gap shows up across periods, not just in one or two


def consistent_change(ac, reference, confidence: float = 0.95, seed: int = 0) -> Consistency:
    """Is AC above (or below) the reference across matched periods, or is it a few lucky ones?

    Sign-flip permutation test on the paired differences: exact up to 14 pairs, else sampled.
    """
    ac, ref = np.asarray(ac, dtype=float), np.asarray(reference, dtype=float)
    if ac.shape != ref.shape:
        raise ValueError("ac and reference must cover the same periods")
    d = _series(ac - ref, minimum=6)  # with fewer, even a perfect record is not significant
    n = len(d)
    if n <= 14:
        signs = np.array(list(product((1.0, -1.0), repeat=n)))
        sums = np.abs(signs @ d)
        p = float((sums >= abs(d.sum()) * (1 - 1e-12)).mean())
    else:
        signs = np.random.default_rng(seed).choice((1.0, -1.0), size=(9999, n))
        sums = np.abs(signs @ d)
        p = float(((sums >= abs(d.sum()) * (1 - 1e-12)).sum() + 1) / 10000)
    return Consistency(float(d.mean()), p, int((d > 0).sum()), n, p < 1 - confidence)


# --- forecast ------------------------------------------------------------------------------------

@dataclass
class Forecast(_Result):
    values: list[float]
    low: list[float]
    high: list[float]
    confidence: float
    method: str
    typical_error: float  # mean absolute error when replaying the past
    naive_error: float  # the same for "repeat the last value (or last year)"
    n: int


_ALPHA, _BETA, _GAMMA, _PHI = (0.05, 0.2, 0.4, 0.6, 0.9), (0.0, 0.05, 0.2), (0.05, 0.2, 0.5), 0.9


@dataclass
class _Fit:
    """A fitted method: its forecast, and what is needed to play the future out many times."""

    point: np.ndarray
    sd: np.ndarray
    resid: np.ndarray  # one-step errors
    paths: object  # (errors: runs x horizon) -> values: runs x horizon


def _smoothing(y: np.ndarray, h: int, m: int) -> _Fit:
    """Additive exponential smoothing with a damped trend; m > 1 adds seasonality.

    Tries all parameters at once and keeps the best one-step fit.
    """
    grid = np.array(list(product(_ALPHA, _BETA, _GAMMA if m > 1 else (0.0,))))
    a, b, g = grid.T
    k = max(m, 1)
    if m > 1:
        first, second = y[:m].mean(), y[m:2 * m].mean()
        slope0 = (second - first) / m
        level = np.full(len(grid), first + slope0 * (m - 1) / 2)
        season = np.tile(y[:m] - first - slope0 * (np.arange(m) - (m - 1) / 2), (len(grid), 1)).T
        start = m
    else:
        level, slope0 = np.full(len(grid), y[:3].mean()), (y[3:6].mean() - y[:3].mean()) / 3
        season = np.zeros((1, len(grid)))
        start = 3
    slope = np.full(len(grid), slope0)
    errs = np.empty((len(y) - start, len(grid)))
    for t in range(start, len(y)):
        base = level + _PHI * slope
        err = errs[t - start] = y[t] - base - season[t % k]
        level = base + a * err
        slope = _PHI * slope + a * b * err
        season[t % k] = season[t % k] + g * (1 - a) * err
    sse = (errs ** 2).sum(axis=0)
    best = int(np.argmin(sse))
    a, b, g = grid[best]
    level, slope, season = level[best], slope[best], season[:, best].copy()
    n = len(y)

    def paths(e: np.ndarray) -> np.ndarray:
        lv, sl = np.full(len(e), level), np.full(len(e), slope)
        se = np.tile(season, (len(e), 1))
        out = np.empty_like(e)
        for j in range(e.shape[1]):
            i = (n + j) % k
            base = lv + _PHI * sl
            out[:, j] = base + se[:, i] + e[:, j]
            lv = base + a * e[:, j]
            sl = _PHI * sl + a * b * e[:, j]
            se[:, i] += g * (1 - a) * e[:, j]
        return out

    damp = np.cumsum(_PHI ** np.arange(1, h + 1))
    sigma2 = sse[best] / max(n - start - (3 if m > 1 else 2), 1)
    c = a * (1 + b * damp) + np.where(np.arange(1, h + 1) % k == 0, g * (1 - a), 0) * (m > 1)
    sd = np.sqrt(sigma2 * (1 + np.concatenate([[0], np.cumsum(c ** 2)[:-1]])))
    return _Fit(level + damp * slope + season[np.arange(n, n + h) % k], sd, errs[:, best], paths)


def _repeat(y: np.ndarray, h: int, m: int) -> _Fit:
    """Repeat the last season (m > 1) or the last value."""
    m = max(m, 1)
    point = np.array([y[len(y) - m + i % m] for i in range(h)])
    resid = y[m:] - y[:-m]

    def paths(e: np.ndarray) -> np.ndarray:
        out = np.empty_like(e)
        for j in range(e.shape[1]):
            out[:, j] = (out[:, j - m] if j >= m else point[j]) + e[:, j]
        return out

    sd = math.sqrt(float(np.mean(resid ** 2))) * np.sqrt(np.arange(h) // m + 1)
    return _Fit(point, sd, resid, paths)


def _best_method(y: np.ndarray, horizon: int, season: int | None):
    """(name, fit, mean error, naive mean error, widening) of the method that replays best."""
    n = len(y)
    if not 1 <= horizon <= n // 2:
        raise NotEnoughData(f"{n} periods support a horizon of 1 to {n // 2}, not {horizon}")
    methods = {"last value": (_repeat, 1), "smoothed trend": (_smoothing, 1)}
    naive = "last value"
    if season and season > 1 and n >= 2 * season + 4:
        methods["same season last cycle"] = (_repeat, season)
        methods["smoothed trend with seasonality"] = (_smoothing, season)
        naive = "same season last cycle"
    shortest = max(8, 2 * (season or 0) if len(methods) > 2 else 0)
    origins = range(max(shortest, n - max(12, 2 * horizon)), n)
    errors = {}
    for name, (fn, m) in methods.items():
        miss = [np.abs(y[o:o + horizon] - fn(y[:o], min(horizon, n - o), m).point)
                for o in origins]
        errors[name] = float(np.concatenate(miss).mean())
    best = min(errors, key=errors.get)
    fn, m = methods[best]
    fit = fn(y, horizon, m)
    # never claim more precision than the replay showed (for a bell curve, mean error = 0.8 sd)
    typical = float(fit.sd.mean())
    widen = max(1.0, errors[best] / (0.8 * typical)) if typical > 0 else 1.0
    return best, fit, errors[best], errors[naive], widen


def forecast(y, horizon: int, season: int | None = None, confidence: float = 0.8) -> Forecast:
    """Forecast the next `horizon` periods, with a range.

    Several simple methods replay the past (each forecasts periods it has not seen) and the
    most accurate one is used. It assumes the future behaves like the past: known events such as
    a price change or a lost customer are not in it.
    """
    y = _series(y, minimum=12)
    best, fit, error, naive, widen = _best_method(y, horizon, season)
    half = NormalDist().inv_cdf(0.5 + confidence / 2) * fit.sd * widen
    point, low, high = fit.point, fit.point - half, fit.point + half
    if (y >= 0).all():  # sales and headcount cannot go below zero
        point, low, high = (np.maximum(v, 0) for v in (point, low, high))
    return Forecast(point.tolist(), low.tolist(), high.tolist(), confidence, best,
                    error, naive, len(y))


@dataclass
class TotalForecast(_Result):
    expected: float
    low: float
    high: float
    confidence: float
    chance: float | None  # of the total reaching `target` (at least it); None without a target
    method: str
    n: int


def forecast_total(y, horizon: int, season: int | None = None, *, already: float = 0.0,
                   target: float | None = None, confidence: float = 0.8, runs: int = 4000,
                   seed: int = 0) -> TotalForecast:
    """Where a total will land: `already` plus the next `horizon` periods.

    Plays the future out many times, drawing errors the method made in the past. Periods cannot
    simply be added up as if independent: a weak month is usually followed by weak months, so
    that gives ranges far too narrow. No bell curve is assumed.
    """
    y = _series(y, minimum=12)
    best, fit, _, _, widen = _best_method(y, horizon, season)
    resid = fit.resid - fit.resid.mean()
    size = math.sqrt(float(np.mean(resid ** 2)))
    if size > 0:  # match the one-step error of the fitted method, corrected for its parameters
        resid = resid * (float(fit.sd[0]) / size) * widen
    draws = np.random.default_rng(seed).choice(resid, size=(runs, horizon))
    values, point = fit.paths(draws), fit.point
    if (y >= 0).all():
        values, point = np.maximum(values, 0), np.maximum(point, 0)
    totals = already + values.sum(axis=1)
    low, high = np.quantile(totals, [(1 - confidence) / 2, (1 + confidence) / 2])
    chance = None if target is None else float((totals >= target).mean())
    return TotalForecast(float(already + point.sum()), float(low), float(high), confidence,
                         chance, best, len(y))


# --- amounts, concentration and rates ------------------------------------------------------------

@dataclass
class Distribution(_Result):
    n: int
    median: float
    mean: float
    low: float  # 80% of the values lie between low and high
    high: float
    skewed: bool  # the mean is pulled away from the typical value
    top_1pct_share: float | None  # of the total; None with negatives or under 100 values


def distribution(x) -> Distribution:
    """The typical value of single amounts such as orders or fares, without assuming a bell curve.

    Business amounts are mostly small with a few very large ones, so the mean describes few of
    them and "mean plus or minus two standard deviations" is misleading.
    """
    x = np.asarray(x, dtype=float)
    x = np.sort(x[np.isfinite(x)])
    if len(x) < 20:
        raise NotEnoughData(f"needs at least 20 values, got {len(x)}")
    low, median, high = np.quantile(x, [0.1, 0.5, 0.9])
    share = None
    if x[0] >= 0 and x.sum() > 0 and len(x) >= 100:
        share = float(x[-(len(x) // 100):].sum() / x.sum())
    mean = float(x.mean())
    # distance of the mean from the median, relative to the width of the middle 80%
    skewed = abs(mean - median) > 0.15 * (high - low)
    return Distribution(len(x), float(median), mean, float(low), float(high), bool(skewed), share)


@dataclass
class Concentration(_Result):
    n: int
    top_10pct_share: float
    count_for_80pct: int  # how many of the largest make up 80% of the total


def concentration(totals) -> Concentration:
    """How much of the total the largest customers, products... bring. One value for each."""
    x = np.asarray(totals, dtype=float)
    x = np.sort(x[np.isfinite(x)])[::-1]
    if len(x) < 10:
        raise NotEnoughData(f"needs at least 10 groups, got {len(x)}")
    if x[-1] < 0 or x.sum() <= 0:
        raise NotEnoughData("some groups are negative, so shares of the total are misleading")
    share = np.cumsum(x) / x.sum()
    return Concentration(len(x), float(share[math.ceil(len(x) / 10) - 1]),
                         int(np.searchsorted(share, 0.8 - 1e-12) + 1))


@dataclass
class Rate(_Result):
    rate: float
    low: float
    high: float
    successes: int
    n: int


def rate(successes: int, n: int, confidence: float = 0.95) -> Rate:
    """A share such as conversion or churn with its range (Wilson): 3 of 10 is not 300 of 1,000."""
    if not 0 <= successes <= n or n < 1:
        raise ValueError("needs 0 <= successes <= n and n >= 1")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p, z2 = successes / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return Rate(p, max(0.0, mid - half), min(1.0, mid + half), int(successes), int(n))
