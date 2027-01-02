"""Dataset profiling: infer what each column *is* (measure, dimension, time...).

The planner never looks at raw rows directly; it works from this profile, so
the same logic runs whether an AI sees only the schema or the full data.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import pandas as pd

ROLES = ("measure", "dimension", "time", "period", "id", "boolean", "text", "geo")


class SpecError(ValueError):
    """A chart spec that cannot be drawn. The message is ours: it never quotes the dataset."""


_PII_NAME = re.compile(
    r"(e-?mail|passport|first_?name|last_?name|full_?name|^name$|birth|password|tax_?id)", re.I)
# Matched against whole words of the name, so "card" is not in "discarded", nor "ssn" in
# "className". Words written as one still count: "phonenumber", "creditcard", "homeaddress".
_PII_WORD = re.compile(
    r"(?!head|ear|micro|mega|smart)[a-z]*phones?(no|nr|num|number)?|[a-z]*address(es|line)?"
    r"|(credit|debit|bank|payment|id)?cards?(no|nr|num|number|holder)?"
    r"|(access|api|auth|refresh|session)?tokens?|(client|api)?secrets?"
    r"|(my)?mobiles?(no|nr|num|number)?|contacts?(no|nr|num|number|person|name|info|details)?"
    r"|(customer|user|employee)?(ssn|iban|dob)s?(no|number)?|cvv2?|cvc")
# Numbers about such things are figures, not personal data: birth_rate, card_sales, tokens_used
_FIGURE_WORDS = frozenset(
    "rate rates ratio ratios share pct percent percentage sales revenue revenues income profit "
    "margin cost costs spend spending expense expenses amount amounts fee fees budget actual "
    "forecast growth balance count counts total totals sum avg average mean median units volume "
    "qty quantity used usage usd eur gbp sent opened opens delivered clicks transactions payments "
    "orders purchases visits sessions views downloads users traffic per".split())
_COUNTED_WORDS = frozenset("emails contacts cards tokens births passports addresses".split())
_KEY_WORDS = frozenset("id ids no nr num number numbers".split())
# A person's name. "customer_name" says so itself; a bare "employee" column may hold codes or
# teams, so there the values must look like names too. Separators are optional: "CustomerName".
_PERSON = (r"(?:customer|client|employee|patient|student|teacher|user|member|guest|passenger|"
           r"driver|owner|manager|doctor|physician|nurse|applicant|candidate|tenant|donor|subscriber|"
           r"recipient|cardholder|person|sales_?person|sales_?rep)")
_PERSON_NAME = re.compile(
    rf"(?:^|[\W_]|(?<=[a-z])(?=(?-i:[A-Z]))){_PERSON}s?[\W_]?names?$|^sur_?name$", re.I)
_PERSON_COLUMN = re.compile(rf"^{_PERSON}s?$", re.I)
_NAME_VALUE = re.compile(r"[^\W\d_][^\W\d_.'\u2019-]*\.?(?:['\u2019-][^\W\d_]+)*"
                         r"(?:,?\s+[^\W\d_][^\W\d_.'\u2019-]*\.?(?:['\u2019-][^\W\d_]+)*){1,3}")
_PII_VALUE = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+"                      # email, also inside free text
    r"|^\+\d{8,15}$"                                 # international phone
    r"|^\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}$"              # US phone
    r"|^\d{3}-\d{2}-\d{4}$"                          # US SSN
    r"|^\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,7}$"         # payment card
    r"|\b\d{1,5}\s+(?:[A-Za-z0-9.']+\s+){1,3}"                  # street address:
    r"(?:st|street|ave|avenue|rd|road|blvd|dr|drive|ln|lane|way)\b"  # 502 Park Avenue
, re.I)
MAX_SCAN_CHARS = 256
_TIME_NAME = re.compile(r"(date|time|timestamp|^ts$|created|updated|_at$|_on$)", re.I)
# Names whose values must be averaged. Whole words: "rate" is not in "corporate_sales".
_WORDS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[^\W\d_]+|%")
_RATIO_WORDS = frozenset(
    "% pct percent percentage percentages perc rate rates ratio ratios share average averages avg "
    "mean median per index".split())
# also averaged, unless the name says it is a total or a count ("total_price", "score_count")
_LEVEL_WORDS = frozenset(
    "price prices margin margins score scores rating conversion churn utilization utilisation "
    "temperature temperatures temp temps tmax tmin tavg humidity dewpoint pressure speed windspeed "
    "velocity age bmi expectancy max".split())
_TOTAL_WORDS = frozenset("total totals sum count counts number num qty quantity".split())
_JOINED_RATIO = re.compile(  # written as one word: "unitprice", "taxrate", "maxtemp"
    r".(price|pct|percent|percentage|ratio|margin|score|temperature|temp|speed)$"
    r"|^(interest|exchange|tax|growth|churn|conversion|discount|error|win|click|bounce|birth|death|"
    r"unemployment|hourly|heart|occupancy|response|return|default)rate$")
# "temp" can be temporary staff, and "wind" a power source
_TEMP_STAFF = frozenset("staff staffing worker workers employee employees labor labour agency cost "
                        "costs hours wages spend headcount".split())
_WIND_READING = frozenset("wind avg gust mph kmh kph ms knots kn".split())
_GEO_NAME = re.compile(
    r"(^|_)(lat|latitude|lon|lng|long|longitude|geo|location)($|_)|coordinate", re.I)
_CODE_NAME = re.compile(
    r"(^|_)(zip|zipcode|postal|postcode|fips|code|district|ward|beat|precinct|council|"
    r"borough|community|bbl|naics|sic|street_number|house_number|lot|parcel|apn)($|_)", re.I)
_MONTHS = {m.lower() for m in (
    "January February March April May June July August September October November December "
    "Jan Feb Mar Apr Jun Jul Aug Sep Sept Oct Nov Dec").split()}
_DATE_TOKEN = re.compile(r"[-/:]|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec", re.I)
_AGG_STRONG = {"world", "total", "all", "overall", "grand total", "all countries"}
_AGG_REGION = re.compile(
    r"^(africa|asia|europe|north america|south america|oceania|european union.*|"
    r"high-income.*|low-income.*|upper-middle-income.*|lower-middle-income.*|"
    r".*\((gcp|ember|eia)\)|.*\(excl\..*\))$", re.I)
_ID_NAME = re.compile(r"(?i:(^|[\s_-])id($|[\s_-])|uuid|key$)|[a-z]ID$")
_ID_LIKE_TEXT = re.compile(
    r"(?i:invoice|order|ticket|ref|sku|stock_?code|account|serial|number|^no$|_no$)"
    r"|(?i:(^|[\s_-])id($|[\s_-]))|[a-z]ID$")
_CODE_VALUE = re.compile(r"[A-Za-z]{1,3}[-_ ]?\d+")
_SCENARIO_NAME = re.compile(r"(^|[\W_]|[a-z](?=[A-Z]))(actuals?|budget(ed)?|forecast(ed)?|fcst)"
                            r"($|[\W_]|(?-i:(?=[A-Z])))", re.I)
_PERIOD_NAME = re.compile(r"^(year|yr|fy|fiscal_?year)$", re.I)


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    role: str
    n_unique: int
    null_pct: float
    pii: bool = False
    min: float | str | None = None
    max: float | str | None = None
    mean: float | None = None
    has_negatives: bool = False
    ratio: str | None = None  # "name" | "range" | "percent-text": summing would be wrong
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DatasetProfile:
    n_rows: int
    columns: list[ColumnProfile]
    notes: list[str] = field(default_factory=list)  # cleaning applied while coercing types

    def by_role(self, role: str) -> list[ColumnProfile]:
        """Columns with this role, excluding PII: sensitive columns are never charted."""
        return [c for c in self.columns if c.role == role and not c.pii]

    def get(self, name: str) -> ColumnProfile:
        return next(c for c in self.columns if c.name == name)

    def to_dict(self) -> dict:
        return {"n_rows": self.n_rows, "columns": [c.to_dict() for c in self.columns]}


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


_TZ_SUFFIX = re.compile(r"(Z|[+-]\d{2}:?\d{2})$")
_DATE_FORMATS = ("%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%d.%m.%Y")
_CURRENCY = re.compile(r"[$\u20ac\u00a3\u00a5\s]")


def _parse_numeric_text(s: pd.Series) -> pd.Series | None:
    """Parse '$1,200.50', '1.234,56', '12%', '(300)' to numbers; None if <90% parse."""
    raw = s.dropna().astype(str).str.strip()
    if raw.empty:
        return None
    sample = raw.head(200)
    eu = sample.str.fullmatch(r"[^\d]*\d{1,3}(\.\d{3})*,\d+[^\d]*").mean() > 0.5

    def clean(x: pd.Series) -> pd.Series:
        neg = x.str.fullmatch(r"\(.*\)", na=False).astype(bool)
        x = x.str.replace(_CURRENCY, "", regex=True).str.strip("()%")
        x = x.str.replace(".", "", regex=False).str.replace(",", ".", regex=False) if eu \
            else x.str.replace(",", "", regex=False)
        num = pd.to_numeric(x, errors="coerce")
        return num.where(~neg, -num)

    if clean(sample).notna().mean() < 0.9:
        return None
    if raw.str.match(r"[^\d]*0\d").mean() > 0.05:
        return None  # zero-padded codes such as lot "008" or ZIP "02139" are labels, not numbers
    out = clean(s.astype(str).str.strip().where(s.notna()))
    failed = raw[out.reindex(raw.index).isna()]
    if len(failed) and failed.str.fullmatch(_CODE_VALUE).mean() > 0.5:
        return None  # e.g. invoice numbers where "C489449" marks a cancellation: not a number
    if len(failed) / len(raw) > 0.02:
        return None  # parsing would silently blank too many values; keep the column as text
    return out


def _parse_dates(s: pd.Series, notes: list[str], name: str) -> pd.Series | None:
    """Return a datetime Series if >=90% of values look like dates, else None."""
    raw = s.dropna().astype(str)
    sample = raw.head(500)
    if set(sample.str.strip().str.lower().unique()[:50]) <= _MONTHS:
        return None  # month names alone are categories, not dates
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fmt_group in (("%Y-%m-%d",), _DATE_FORMATS):
            ok = {f: pd.to_datetime(sample, format=f, errors="coerce").notna().mean()
                  for f in fmt_group}
            good = [f for f, r in ok.items() if r >= 0.98]
            if not good:
                continue
            if len(good) > 1:
                notes.append(f"'{name}': day/month order is ambiguous; assumed {good[0]}")
            return pd.to_datetime(s, format=good[0], errors="coerce")
        if sample.str.contains(_DATE_TOKEN).mean() < 0.9:
            return None  # codes like "0110" or "031A" must not become years
        utc = bool(sample.str.contains(_TZ_SUFFIX).mean() > 0.5)
        parsed = pd.to_datetime(sample, errors="coerce", utc=utc)
        if parsed.notna().mean() < 0.9 or not parsed.dt.year.between(1900, 2100).mean() >= 0.95:
            return None
        out = pd.to_datetime(s, errors="coerce", utc=utc)
        return out.dt.tz_convert("UTC").dt.tz_localize(None) if utc else out


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a frame for profiling: str column names, real dates and numbers.

    Handles date strings (ISO, d/m/Y, tz-aware), Unix timestamps in date-named
    columns, currency/percent/decimal-comma text, and +-inf (treated as missing).
    Anything it changes is recorded in `out.attrs["ibcs_notes"]`.
    """
    out = df.copy()
    out.columns = [str(c) for c in out.columns]
    if out.columns.duplicated().any():
        raise ValueError("duplicate column names: rename them before planning")
    notes: list[str] = list(df.attrs.get("ibcs_notes", []))
    percent_cols: list[str] = list(df.attrs.get("ibcs_percent_cols", []))
    for col in out.columns:
        s = out[col]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            out[col] = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif pd.api.types.is_float_dtype(s):
            if bool(((s == float("inf")) | (s == float("-inf"))).any()):
                out[col] = s.replace([float("inf"), float("-inf")], float("nan"))
                notes.append(f"'{col}': infinite values treated as missing")
        elif pd.api.types.is_integer_dtype(s) and _TIME_NAME.search(col):
            v = s.dropna()
            if len(v) and v.between(1e9, 4e9).all():
                out[col] = pd.to_datetime(s, unit="s")
            elif len(v) and v.between(1e12, 4e12).all():
                out[col] = pd.to_datetime(s, unit="ms")
        elif _is_text(s) and s.notna().any():
            filled = s.dropna()
            # a sample settles most columns without scanning millions of strings
            if all(part.astype(str).str.fullmatch(r"-?\d+(\.\d+)?").all()
                   for part in (filled.head(200), filled)):
                continue
            dates = _parse_dates(s, notes, col)
            if dates is not None:
                out[col] = dates
                continue
            num = None if _ID_LIKE_TEXT.search(col) else _parse_numeric_text(s)
            if num is not None:
                out[col] = num
                if s.dropna().astype(str).str.strip().str.endswith("%").mean() > 0.5:
                    percent_cols.append(col)
                notes.append(f"'{col}': parsed from text (currency/percent/thousand separators)")
    out.attrs["ibcs_notes"] = notes
    out.attrs["ibcs_percent_cols"] = percent_cols
    return out


def _role(s: pd.Series, name: str, n_rows: int, n_unique: int) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "time"
    if pd.api.types.is_numeric_dtype(s):
        vals = s.dropna()
        integral = bool(len(vals)) and bool((vals % 1 == 0).all())
        if _PERIOD_NAME.match(name) and integral and vals.between(1000, 2200).all():
            return "period"
        if _GEO_NAME.search(name):
            return "geo"  # coordinates: location data, not a measure
        repeats = n_unique <= 1000 and n_unique <= 0.5 * max(n_rows, 1)  # a code list, not a key
        if _CODE_NAME.search(name) and integral:
            return "dimension" if repeats else "id"  # zip/district/ward codes
        if _ID_NAME.search(name):
            return "dimension" if repeats else "id"  # code lists vs. row keys
        if n_rows > 20 and n_unique == n_rows and pd.api.types.is_integer_dtype(s):
            return "id"
        if _SCENARIO_NAME.search(name):
            return "measure"  # the same round budget every month is still an amount, not a code
        if pd.api.types.is_integer_dtype(s) and n_unique <= 12 and n_rows > 4 * n_unique:
            return "dimension"  # small-integer codes behave like categories
        return "measure"
    nonnull = s.dropna().astype(str)
    if n_rows > 20 and n_unique == n_rows:
        return "id" if nonnull.str.len().mean() < 40 else "text"
    if len(nonnull) and nonnull.str.len().mean() > 40:
        return "text"
    return "dimension"


def unique_labels(s: pd.Series) -> pd.Series:
    """Distinct non-null values as text. Dedupes before converting: far cheaper on long columns."""
    return pd.Series(s.dropna().unique()).astype(str).drop_duplicates()


def aggregate_labels(s: pd.Series) -> list[str]:
    """Labels that are totals or regions mixed into a detail column (e.g. 'World', 'Asia')."""
    labels = [str(v) for v in unique_labels(s)[:5000]]
    strong = [v for v in labels if v.strip().lower() in _AGG_STRONG]
    regions = [v for v in labels if _AGG_REGION.match(v.strip())]
    return strong + (regions if strong or len(regions) >= 3 else [])


def _pii_by_value(s: pd.Series) -> bool:
    """Value-based PII detection on a sample: emails, phones, SSNs, cards, embedded emails."""
    if pd.api.types.is_integer_dtype(s):
        v = s.dropna().abs()
        return bool(len(v) >= 5 and v.between(1e9, 1e15).mean() >= 0.95)  # phone-length ints
    if not _is_text(s):
        return False
    sample = s.dropna().head(200).astype(str)
    # clip first: the email pattern backtracks quadratically on long hostile strings
    sample = sample.str.slice(0, MAX_SCAN_CHARS)
    return bool(len(sample)) and sample.map(lambda v: bool(_PII_VALUE.search(v))).mean() >= 0.2


def _pii_by_name(s: pd.Series, name: str) -> bool:
    """True if the name says the column holds contact details, identifiers or secrets."""
    words = [w.lower() for w in _WORDS.findall(name)]
    if not (_PII_NAME.search(name) or any(_PII_WORD.fullmatch(w) for w in words)):
        return False
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return True
    if words[:1] in (["number"], ["num"], ["no"]):
        words = ["count", *words[1:]]  # "number_of_contacts", unlike "contact_number"
    figure = (_FIGURE_WORDS | _COUNTED_WORDS) & set(words) and not _KEY_WORDS & set(words)
    # a figure by name, but values as long as phone or card numbers: stay on the safe side
    return not figure or bool(s.dropna().abs().between(1e9, 1e16).mean() >= 0.95)


def _names_people(s: pd.Series, name: str) -> bool:
    """True for columns holding people's names, such as customer_name, or employee = "Ann Lee"."""
    if not _is_text(s):
        return False
    if _PERSON_NAME.search(name):
        return True
    if not _PERSON_COLUMN.match(name):
        return False
    sample = unique_labels(s).head(200).str.strip().str.slice(0, MAX_SCAN_CHARS)
    full = sample.map(lambda v: bool(_NAME_VALUE.fullmatch(v)) and (v.istitle() or v.isupper()))
    return bool(len(sample)) and full.mean() >= 0.5


# levels at a point in time: they add up across teams, but not across months
_LEVELS = frozenset(
    "headcount fte ftes employees staff inventory inventories stock stocks balance balances "
    "backlog outstanding population pop subscribers members receivables payables debt assets "
    "liabilities equity aum arr wip pipeline vacancies positions cumulative".split())
_LEVEL_IF_COUNTED = frozenset("employee member subscriber staff".split())
_ACTIVE_OF = frozenset("users user customers customer accounts account contracts licenses".split())
# what happened to a level during the month does add up
_FLOWS = frozenset(
    "new change changes changed delta added adds removed hired hires hire left leavers leaver "
    "joiners joiner lost gained sold received issued shipped purchased bought cost costs "
    "expense expenses sales revenue paid payment payments turnover churned growth movement "
    "movements adjustment adjustments spend hours training write writeoff".split())


def level_by_name(name: str) -> bool:
    """Headcount, stock, balances: summing them over time counts the same thing again."""
    words = {w.lower() for w in _WORDS.findall(name)}
    if _averaged_by_name(name) or words & _FLOWS:
        return False
    return bool(words & _LEVELS or (words & _LEVEL_IF_COUNTED and words & _TOTAL_WORDS)
                or ("active" in words and words & _ACTIVE_OF) or {"on", "hand"} <= words)


def _averaged_by_name(name: str) -> bool:
    words = {w.lower() for w in _WORDS.findall(name)}
    if words & _RATIO_WORDS:
        return True
    if words & _TOTAL_WORDS:
        return False
    if words & {"temp", "temps"} and words & _TEMP_STAFF:
        return False
    return bool(words & _LEVEL_WORDS or any(_JOINED_RATIO.search(w) for w in words)
                or ("wind" in words and words <= _WIND_READING)
                or {"life", "expect"} <= words)


def _ratio_reason(s: pd.Series, name: str, percent_cols: set[str]) -> str | None:
    if _averaged_by_name(name):
        return "name"
    if name in percent_cols:
        return "percent-text"
    v = s.dropna()
    if pd.api.types.is_float_dtype(s) and len(v) > 5 and v.nunique() > 2 \
            and v.min() >= 0 and v.max() <= 1:
        return "range"
    return None


def profile_dataframe(
    df: pd.DataFrame, pii_columns: Iterable[str] = (), *, coerced: bool = False
) -> DatasetProfile:
    """pii_columns: names the operator knows are sensitive, on top of the heuristics.

    coerced: `df` is already the output of `coerce_types`; skip converting it again.
    """
    df = df if coerced else coerce_types(df)
    n = len(df)
    forced = {str(c) for c in pii_columns}
    percent_cols = set(df.attrs.get("ibcs_percent_cols", []))
    cols = []
    for name in df.columns:
        s = df[name]
        n_unique = int(s.nunique(dropna=True))
        role = _role(s, str(name), n, n_unique)
        pii = bool(str(name) in forced or _pii_by_name(s, str(name))
                   or _names_people(s, str(name)) or _pii_by_value(s))

        cp = ColumnProfile(
            name=str(name), dtype=str(s.dtype), role=role, n_unique=n_unique,
            null_pct=round(float(s.isna().mean() * 100), 2) if n else 0.0, pii=pii,
        )
        if pii:
            cp.notes.append("looks like PII: no statistics or values are exposed")
        elif role in ("measure", "period") and s.notna().any():
            cp.min, cp.max = float(s.min()), float(s.max())
            cp.mean = float(s.mean())
            cp.has_negatives = bool((s < 0).any())
            if cp.has_negatives:
                cp.notes.append("contains negatives: variance % and share-of-total need care")
            if role == "measure":
                cp.ratio = _ratio_reason(s, str(name), percent_cols)
                if cp.ratio:
                    cp.notes.append("looks like a ratio, price or reading: averaged, not summed")
        elif role == "time" and s.notna().any():
            cp.min, cp.max = str(s.min().date()), str(s.max().date())
        if cp.null_pct > 20:
            cp.notes.append(f"{cp.null_pct}% missing")
        if role == "dimension" and n_unique > 30:
            cp.notes.append("high cardinality: show top-N, not every category")
        cols.append(cp)
    return DatasetProfile(n_rows=n, columns=cols, notes=list(df.attrs.get("ibcs_notes", [])))


def core_date_bounds(col: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Date range of the bulk of the data: 1st-99th percentile plus a 10% margin.

    Stray dates (a 2002 trip in a 2024 file) fall outside; real edge days stay inside.
    """
    lo, hi = col.quantile(0.01), col.quantile(0.99)
    pad = pd.Timedelta(days=1) + (hi - lo) * 0.1
    return lo - pad, hi + pad


def with_time_parts(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Add `<col>__ibcs_year` / `<col>__ibcs_month` helper columns for a datetime column."""
    out = df.copy()
    out[f"{col}__ibcs_year"] = out[col].dt.year
    out[f"{col}__ibcs_month"] = out[col].dt.month
    return out


__all__ = [
    "ROLES", "ColumnProfile", "DatasetProfile", "coerce_types",
    "profile_dataframe", "with_time_parts", "aggregate_labels", "core_date_bounds",
    "unique_labels", "level_by_name", "SpecError",
]
