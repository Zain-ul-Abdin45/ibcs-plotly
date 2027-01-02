"""MCP server: lets an AI assistant inspect a dataset and plan IBCS charts.

Run:  IBCS_MCP_DATA_DIR=./data IBCS_MCP_MAX_TIER=STATS ibcs-plotly-mcp

The *operator* (whoever launches the server) controls exposure:
  IBCS_MCP_DATA_DIR   only files under this directory can be loaded (required)
  IBCS_MCP_MAX_TIER   SCHEMA | STATS | SAMPLE | FULL ceiling (default SCHEMA)
  IBCS_MCP_ALLOW_PII  "1" to stop masking PII columns in SAMPLE/FULL
  IBCS_MCP_PII_COLUMNS comma-separated column names to treat as PII, on top of the
                      name/value heuristics (which are best-effort, not a guarantee)
  IBCS_MCP_MIN_GROUP  category counts below this are hidden in STATS (default 5)
  IBCS_MCP_MAX_BYTES  largest file load_dataset will read (default 100 MB)
  IBCS_MCP_CACHE_BYTES memory for loaded datasets (default 2 GB); the least recently used
                      are dropped and read again when next needed
  IBCS_MCP_MAX_CONCURRENCY tool calls that may run at once (default: CPU count)
  IBCS_MCP_OUTPUT_DIR where charts are written (default: the data directory)
  IBCS_MCP_OUTPUT_URL base URL that serves the output directory; adds a link to results
The AI can request a lower tier per call but cannot exceed the ceiling.
Rendering always happens locally on the full data; the AI only receives the
chart file path, not the rows.

To serve a team over HTTP, see http_server.py.
"""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from .lint import check_figure
from .planner import (
    CHART_KINDS,
    ChartSpec,
    Tier,
    build_plan,
    clamp_tier,
    expose,
    insights,
    llm_context,
    render_spec,
)
from .planner.exposure import MIN_GROUP
from .planner.profile import DatasetProfile, SpecError, coerce_types, profile_dataframe
from .planner.scenario import SCENARIOS
from .stats import NotEnoughData

MAX_DATASETS = 20
DEFAULT_MAX_BYTES = 100 * 1024 * 1024
DEFAULT_CACHE_BYTES = 2 * 1024 * 1024 * 1024
audit_log = logging.getLogger("ibcs_plotly.audit")
current_user: contextvars.ContextVar[str] = contextvars.ContextVar("ibcs_user", default="local")
# low_memory=False: chunked type inference yields mixed-type columns on large files
_READERS = {".csv": functools.partial(pd.read_csv, low_memory=False),
            ".parquet": pd.read_parquet, ".json": pd.read_json, ".xlsx": pd.read_excel}


@dataclass(frozen=True)
class _Meta:
    """What is kept beside a cached frame, so no tool call repeats the expensive work."""

    source: Path
    version: tuple[int, int]  # (mtime_ns, size) of the file when it was read
    n_bytes: int
    profile: DatasetProfile


def _version(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size


class Session:
    """Caches loaded datasets and holds the operator's exposure policy. Thread-safe.

    stateless: for several users or replicas. A dataset's name is its path inside data_dir, so
    any replica can answer any call (reading the file on first use), users cannot replace each
    other's datasets, and a changed file is picked up. Charts get unique file names.
    """

    def __init__(self, data_dir: str | Path, max_tier: Tier = Tier.SCHEMA,
                 allow_pii: bool = False, pii_columns: tuple[str, ...] = (),
                 max_bytes: int = DEFAULT_MAX_BYTES, min_group: int = MIN_GROUP,
                 cache_bytes: int = DEFAULT_CACHE_BYTES, output_dir: str | Path | None = None,
                 output_url: str | None = None, stateless: bool = False):
        self.data_dir = Path(data_dir).resolve()
        self.output_dir = Path(output_dir).resolve() if output_dir else self.data_dir
        self.output_url = output_url.rstrip("/") if output_url else None
        self.max_tier = max_tier
        self.allow_pii = allow_pii
        self.pii_columns = tuple(pii_columns)
        self.max_bytes = max_bytes
        self.min_group = min_group
        self.cache_bytes = cache_bytes
        self.stateless = stateless
        self.datasets: OrderedDict[str, pd.DataFrame] = OrderedDict()  # typed; oldest use first
        self._meta: dict[str, _Meta] = {}  # outlives eviction: says where to read a name from
        self._lock = threading.Lock()  # guards the two dicts above; never held while reading
        self._loading: dict[str, threading.Lock] = {}  # one reader per dataset at a time
        self._written: set[Path] = set()  # files this session created; the only ones it may replace

    @classmethod
    def from_env(cls, stateless: bool = False) -> "Session":
        data_dir = os.environ.get("IBCS_MCP_DATA_DIR")
        if not data_dir:
            raise SystemExit("Set IBCS_MCP_DATA_DIR to the directory the AI may read from.")
        pii = tuple(c.strip() for c in os.environ.get("IBCS_MCP_PII_COLUMNS", "").split(",")
                    if c.strip())
        return cls(data_dir, Tier.parse(os.environ.get("IBCS_MCP_MAX_TIER", "SCHEMA")),
                   os.environ.get("IBCS_MCP_ALLOW_PII") == "1", pii,
                   int(os.environ.get("IBCS_MCP_MAX_BYTES", DEFAULT_MAX_BYTES)),
                   int(os.environ.get("IBCS_MCP_MIN_GROUP", MIN_GROUP)),
                   int(os.environ.get("IBCS_MCP_CACHE_BYTES", DEFAULT_CACHE_BYTES)),
                   os.environ.get("IBCS_MCP_OUTPUT_DIR"), os.environ.get("IBCS_MCP_OUTPUT_URL"),
                   stateless)

    def _resolve(self, path: str) -> Path:
        """The file behind a caller's path; refuses anything outside the data directory."""
        full = (self.data_dir / path).resolve()
        if not full.is_relative_to(self.data_dir):
            raise PermissionError("path escapes IBCS_MCP_DATA_DIR")
        if full.suffix.lower() not in _READERS:
            raise ValueError(f"unsupported file type {full.suffix!r}; use {sorted(_READERS)}")
        if not full.is_file():
            raise FileNotFoundError(path)
        return full

    def _read(self, name: str, full: Path) -> tuple[pd.DataFrame, _Meta]:
        """Read, type and profile a file once, then cache the result under `name`."""
        version = _version(full)
        if version[1] > self.max_bytes:
            raise ValueError(f"file is larger than the {self.max_bytes}-byte limit")
        try:
            raw = _READERS[full.suffix.lower()](full)
        except ImportError as e:
            raise ValueError(f"missing optional dependency for {full.suffix}: {e}") from e
        except Exception as e:  # parser messages can quote file content: keep them server-side
            raise ValueError(f"could not parse {full.name} as {full.suffix[1:]}") from e
        df = coerce_types(raw)
        meta = _Meta(full, version, int(df.memory_usage(deep=True).sum()),
                     profile_dataframe(df, self.pii_columns, coerced=True))
        with self._lock:
            self.datasets[name] = df
            self.datasets.move_to_end(name)
            self._meta[name] = meta
            # the newest dataset always stays, even if it alone is over budget
            while len(self.datasets) > 1 and (
                    len(self.datasets) > MAX_DATASETS
                    or sum(self._meta[n].n_bytes for n in self.datasets) > self.cache_bytes):
                self.datasets.popitem(last=False)
        return df, meta

    def _loading_lock(self, name: str) -> threading.Lock:
        with self._lock:
            return self._loading.setdefault(name, threading.Lock())

    def load(self, path: str, name: str | None = None) -> dict:
        full = self._resolve(path)
        if self.stateless:
            name = full.relative_to(self.data_dir).as_posix()
            df, _ = self._get(name)
        else:
            name = name or full.stem
            with self._loading_lock(name):
                df, _ = self._read(name, full)
        return {"name": name, "n_rows": len(df), "n_columns": df.shape[1],
                "max_tier": self.max_tier.name}

    def _cached(self, name: str) -> tuple[pd.DataFrame, _Meta] | None:
        with self._lock:
            df = self.datasets.get(name)
            if df is None:
                return None
            self.datasets.move_to_end(name)
            return df, self._meta[name]

    def _get(self, name: str) -> tuple[pd.DataFrame, _Meta]:
        """A dataset by name, reading its file if it is not in memory (or, stateless, changed)."""
        if self.stateless:
            if not Path(name).suffix:
                raise ValueError(f"unknown dataset {name!r}; use the name load_dataset returned "
                                 "(the file path, e.g. 'sales.csv')")
            full = self._resolve(name)
            name = full.relative_to(self.data_dir).as_posix()
        else:
            hit = self._cached(name)
            if hit:
                return hit
            meta = self._meta.get(name)
            if meta is None:
                raise ValueError(f"dataset {name!r} is not loaded; call load_dataset first "
                                 f"(loaded: {sorted(self._meta)})")
            full = self._resolve(str(meta.source))

        with self._loading_lock(name):  # callers that waited here find it cached
            hit = self._cached(name)
            if hit and (not self.stateless or hit[1].version == _version(full)):
                return hit
            return self._read(name, full)

    @staticmethod
    def _spec(spec) -> ChartSpec:
        fields = {"kind", "title", "params", "rationale", "status", "issues"}
        if not isinstance(spec, dict) or "kind" not in spec:
            raise ValueError("spec must be an object with 'kind' and 'params': copy one chart "
                             "from the plan_charts result")
        if set(spec) - fields:
            raise ValueError(f"unknown spec fields {sorted(set(spec) - fields)}; "
                             f"allowed: {sorted(fields)}")
        if spec["kind"] not in CHART_KINDS:
            raise ValueError(f"kind must be one of {list(CHART_KINDS)}")
        return ChartSpec(**spec)

    def _tier(self, requested: str) -> Tier:
        return clamp_tier(Tier.parse(requested), self.max_tier)

    def describe(self, name: str, tier: str = "SCHEMA", sample_rows: int = 20) -> dict:
        df, meta = self._get(name)
        return expose(df, self._tier(tier), sample_rows=sample_rows, allow_pii=self.allow_pii,
                      min_group=self.min_group, profile=meta.profile, coerced=True)

    def plan(self, name: str, tier: str = "SCHEMA", goal: str | None = None) -> dict:
        df, meta = self._get(name)
        plan = build_plan(df, self._tier(tier), goal, profile=meta.profile, coerced=True)
        return {**plan.to_dict(), "markdown": plan.to_markdown()}

    def context(self, name: str, tier: str = "SCHEMA", goal: str | None = None) -> dict:
        df, meta = self._get(name)
        return llm_context(df, self._tier(tier), goal, allow_pii=self.allow_pii,
                           min_group=self.min_group, profile=meta.profile, coerced=True)

    def analyze(self, name: str, goal: str | None = None) -> dict:
        df, meta = self._get(name)
        return insights(df, min(self.max_tier, Tier.STATS), goal, min_group=self.min_group,
                        profile=meta.profile, coerced=True)

    def _check_params(self, df: pd.DataFrame, profile: DatasetProfile, p: dict) -> None:
        """Refuse specs whose success or failure would tell the caller about hidden values."""
        cols = {c.name: c for c in profile.columns}
        for key in ("measure", "reference_measure", "forecast_measure"):
            c = p.get(key)
            if c in cols and not pd.api.types.is_numeric_dtype(df[c]) \
                    and p.get("agg") not in ("count", "nunique"):
                raise SpecError(f"{key} {c!r} is not numeric: use agg 'count' or 'nunique'")
        t = p.get("time_col")
        if t in cols and not pd.api.types.is_datetime64_any_dtype(df[t]):
            raise SpecError(f"time_col {t!r} is not a date column")

        named = [(p.get("scenario_col"), p.get(k)) for k in ("scenario", "reference_scenario")
                 if p.get(k) not in (None, *SCENARIOS)]
        named += [(p.get("period_col"), p.get(k)) for k in ("current", "previous")
                  if p.get(k) not in (None, "latest", "previous")]
        named += [(p.get(k), None) for k in ("category", "panel") if p.get("exclude")]
        if named and self.max_tier < Tier.STATS:
            raise SpecError("at the SCHEMA tier a spec cannot name values from the data: use AC, "
                            "PL, FC or PY for scenarios, 'latest' and 'previous' for periods, and "
                            "no 'exclude'")
        for col, value in named:
            c = cols.get(col)
            if c is None:
                continue  # a year taken from a date column, or a column render_spec will miss
            if c.pii and not self.allow_pii:
                raise SpecError(f"{col!r} looks like PII: a spec cannot name its values")
            if value is None or c.role == "period" or self.max_tier == Tier.FULL:
                continue
            if int((df[col].astype(str) == str(value)).sum()) < self.min_group:
                # the same words whether the value is rare or absent
                raise SpecError(f"{col!r} has no group of at least {self.min_group} rows with "
                                "that value")

    def _draw(self, name: str, spec: dict):
        """Render a caller's spec. Only our own messages get out: pandas' can quote cells."""
        df, meta = self._get(name)
        spec = self._spec(spec)
        if not isinstance(spec.params, dict):
            raise SpecError("params must be an object")
        try:
            self._check_params(df, meta.profile, spec.params)
            return render_spec(df, spec, coerced=True)
        except (SpecError, NotEnoughData):
            raise
        except KeyError as e:
            key = e.args[0] if e.args else None
            if key in ("measure", "category", "panel", "time_col", "calc") or \
                    any(isinstance(v, str) and v == key for v in spec.params.values()):
                raise
        except Exception:  # noqa: BLE001 - not logged either: the text may hold cell values
            pass
        raise SpecError("this spec cannot be drawn: check that its columns and parameters fit "
                        "the chart kind") from None

    def check(self, name: str, spec: dict) -> list[dict]:
        fig = self._draw(name, spec)
        findings = [f.to_dict() for f in check_figure(fig)]
        if self.max_tier < Tier.STATS:
            # messages quote figure values (axis starts, bar counts): rule + severity only
            findings = [{"rule": f["rule"], "severity": f["severity"]} for f in findings]
        return findings

    def render(self, name: str, spec: dict, out_path: str) -> dict:
        out = (self.output_dir / out_path).resolve()
        if not out.is_relative_to(self.output_dir) or out.suffix not in (".html", ".json"):
            where = "IBCS_MCP_DATA_DIR" if self.output_dir == self.data_dir \
                else "IBCS_MCP_OUTPUT_DIR"
            raise PermissionError(f"output must be a .html or .json file under {where}")
        if self.stateless:  # users and replicas share the folder: never reuse a name
            out = out.with_name(f"{out.stem}-{secrets.token_hex(8)}{out.suffix}")
        if out.exists() and out not in self._written:
            raise FileExistsError("refusing to overwrite a file this session did not create")
        fig = self._draw(name, spec)
        self._written.add(out)
        out.write_text(fig.to_html(include_plotlyjs="cdn") if out.suffix == ".html"
                       else fig.to_json())
        result = {"written": str(out)}
        if self.output_url:
            rel = quote(out.relative_to(self.output_dir).as_posix())
            result["url"] = f"{self.output_url}/{rel}"
        return result


def _tool_error_class():
    try:
        from mcp.server.mcpserver.exceptions import ToolError  # mcp >= 2
    except ImportError:
        from mcp.server.fastmcp.exceptions import ToolError  # mcp 1.x
    return ToolError


def _guard(fn):
    """Turn expected refusals into short client-facing errors (no server traceback)."""
    ToolError = _tool_error_class()

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except KeyError as e:
            raise ToolError(f"unknown dataset or column: {e}") from None
        except (PermissionError, FileExistsError, FileNotFoundError, ValueError) as e:
            raise ToolError(str(e) or type(e).__name__) from None

    return wrapper


def _audit(tool: str, kwargs: dict, started: float, error: str | None) -> None:
    """One JSON line per call: who, what, outcome. Never cell values, goals or specs."""
    audit_log.info(json.dumps({
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "user": current_user.get(), "tool": tool,
        "dataset": kwargs.get("name") or kwargs.get("path"), "tier": kwargs.get("tier"),
        "ok": error is None, "error": error,
        "ms": round((time.perf_counter() - started) * 1000)}))


def _tool(limiter):
    """Run a tool in a worker thread, so a slow chart never blocks other users or health checks.

    `limiter` caps how many run at once: each may need memory for a copy of its columns.
    """
    def decorate(fn):
        import anyio.to_thread

        guarded = _guard(fn)

        @functools.wraps(fn)
        async def wrapper(**kwargs):
            started, error = time.perf_counter(), "Cancelled"
            try:
                result = await anyio.to_thread.run_sync(
                    functools.partial(guarded, **kwargs), limiter=limiter)
                error = None
                return result
            except Exception as e:
                error = type(e.__context__ or e).__name__  # the refusal behind a ToolError
                raise
            finally:
                _audit(fn.__name__, kwargs, started, error)

        return wrapper

    return decorate


def build_server(session: Session, max_concurrency: int | None = None, **server_options):
    """server_options are passed to the MCP SDK's server class."""
    try:
        from mcp.server.mcpserver import MCPServer as Server  # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server  # mcp 1.x
        except ImportError as e:  # pragma: no cover
            raise SystemExit("Install the MCP extra: pip install 'ibcs-plotly[mcp]'") from e

    import anyio

    mcp = Server("ibcs-plotly", **server_options)
    tool = _tool(anyio.CapacityLimiter(
        max_concurrency or int(os.environ.get("IBCS_MCP_MAX_CONCURRENCY", 0))
        or os.cpu_count() or 1))

    @mcp.tool()
    @tool
    def load_dataset(path: str, name: str | None = None) -> dict:
        """Load a CSV/Parquet/JSON/XLSX file from the operator's data directory.
        Use the `name` it returns in later calls; a shared server ignores a custom name."""
        return session.load(path, name)

    @mcp.tool()
    @tool
    def describe_dataset(name: str, tier: str = "SCHEMA", sample_rows: int = 20) -> dict:
        """Describe a dataset at an exposure tier: SCHEMA, STATS, SAMPLE or FULL.
        Capped by the operator's ceiling; start at SCHEMA and escalate only if needed."""
        return session.describe(name, tier, sample_rows)

    @mcp.tool()
    @tool
    def plan_charts(name: str, tier: str = "SCHEMA", goal: str | None = None) -> dict:
        """Return a development plan: column roles, feasible calculations
        (variance, share, rank, YTD...), IBCS chart specs, warnings, next steps."""
        return session.plan(name, tier, goal)

    @mcp.tool()
    @tool
    def llm_context_bundle(name: str, tier: str = "SCHEMA", goal: str | None = None) -> dict:
        """One bundle (instructions + data view + plan + spec schema) at an exposure tier."""
        return session.context(name, tier, goal)

    @mcp.tool()
    @tool
    def analyze_dataset(name: str, goal: str | None = None) -> dict:
        """Tested findings in plain language: trend, unusual periods, what drove the change
        against last year, plan or forecast, and a forecast with a range. Needs the operator's
        ceiling to be STATS or higher. Report the caveats and the skipped questions too."""
        return session.analyze(name, goal)

    @mcp.tool()
    @tool
    def check_chart(name: str, spec: dict) -> list[dict]:
        """Render a ChartSpec locally and return IBCS rule findings (no data leaves)."""
        return session.check(name, spec)

    @mcp.tool()
    @tool
    def render_chart(name: str, spec: dict, out_path: str) -> dict:
        """Render a ChartSpec from plan_charts to an .html or .json file."""
        return session.render(name, spec, out_path)

    return mcp


def main() -> None:  # pragma: no cover
    build_server(Session.from_env()).run()


if __name__ == "__main__":  # pragma: no cover
    main()
