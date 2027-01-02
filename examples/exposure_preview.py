"""Exposure preview: see exactly what an AI assistant would receive from your data.

Run with: streamlit run examples/exposure_preview.py

Upload a file or connect to a database, pick a tier, mark extra sensitive columns, and read the
JSON an assistant would get, the plan it would work from, and the charts that plan produces.
Nothing leaves your machine: this page only calls ibcs-plotly locally. The settings
tab shows the matching MCP server environment variables.
"""

import io

import numpy as np
import pandas as pd
import streamlit as st

from ibcs_plotly import check_figure, database
from ibcs_plotly.planner import (
    Tier,
    build_plan,
    estimate_tokens,
    llm_context,
    profile_dataframe,
    render_spec,
    to_json,
)
from ibcs_plotly.planner.exposure import MIN_GROUP
from ibcs_plotly.streamlit_ext import full_width, inject_theme_css, kpi_card

MAX_UPLOAD_MB = 50
TIER_HELP = {
    "SCHEMA": "Column names, types and inferred roles only. No values at all.",
    "STATS": "Adds null %, min/max/mean, date ranges and top categories (small groups hidden).",
    "SAMPLE": "Adds a small random sample of rows. Sensitive columns are masked as ***.",
    "FULL": "Adds all rows (capped at 1,000). Sensitive columns are still masked.",
}


@st.cache_data
def sample_data(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2025-01-01", "2026-06-30")
    n = len(days)
    region = rng.choice(["North", "South", "East", "West"], n)
    region[:3] = "Rare Client A"  # a tiny group: hidden from STATS output
    return pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "region": region,
        "product": rng.choice([f"P{i}" for i in range(6)], n),
        "customer_email": [f"user{i}@example.com" for i in range(n)],
        "revenue": rng.uniform(10, 500, n).round(2),
    })


@st.cache_data(show_spinner="Reading file...")
def read_upload(name: str, raw: bytes) -> pd.DataFrame:
    buf = io.BytesIO(raw)
    if name.endswith(".parquet"):
        return pd.read_parquet(buf)
    if name.endswith(".json"):
        return pd.read_json(buf)
    return pd.read_csv(buf, low_memory=False)


@st.cache_data(show_spinner="Building the preview...")
def preview(df: pd.DataFrame, tier: str, goal: str, pii: tuple, min_group: int, rows: int):
    profile = profile_dataframe(df, pii)
    ctx = llm_context(df, tier, goal or None, pii_columns=pii, min_group=min_group,
                      sample_rows=rows)
    plan = build_plan(df, tier, goal or None, profile=profile)
    return profile.to_dict(), ctx, plan


NEW = "New connection"
TYPES = {"Connection string": None, "PostgreSQL": "postgres", "SQLite file": "sqlite",
         "SQL Server, MySQL, Oracle, Impala (ODBC)": "odbc"}


def new_connection(box) -> database.Connection | None:
    """The form for a connection; None while it is incomplete."""
    label = box.selectbox("Type", list(TYPES))
    name = box.text_input("Name (to save it)", placeholder="sales-db")
    if label == "Connection string":
        text = box.text_input("Connection string", type="password",
                              placeholder="postgresql://user:password@host:5432/dbname",
                              help="Also: sqlite:///path/file.db, host=... dbname=..., or "
                                   "DRIVER={...};SERVER=...;DATABASE=...;UID=...;PWD=...;")
        return database.from_string(text, name) if text.strip() else None
    kind = TYPES[label]
    if kind == "sqlite":
        path = box.text_input("Database file", placeholder="/path/to/sales.db")
        return database.Connection(name, kind, file_path=path) if path else None
    driver = ""
    if kind == "odbc":
        preset = box.selectbox("Database", list(database.ODBC_DRIVERS))
        driver = box.text_input("ODBC driver name", database.ODBC_DRIVERS[preset])
    server = box.text_input("Server", "localhost" if kind == "postgres" else "")
    port = box.text_input("Port", "5432" if kind == "postgres" else "",
                          placeholder="leave empty for the default")
    db = box.text_input("Database name")
    user = box.text_input("Username", help="SQL Server: leave empty to use your Windows sign-in")
    password = box.text_input("Password", type="password")
    ssl = box.checkbox("Use SSL / encrypt", value=server not in ("", "localhost", "127.0.0.1"))
    if not (server and db):
        return None
    return database.Connection(name, kind, driver=driver, server=server, port=port, database=db,
                               username=user, password=password, use_ssl=ssl)


def database_source(box) -> tuple[pd.DataFrame | None, str]:
    """Connect, pick a table or write a query, load it. Returns (data, where it came from)."""
    state, store = st.session_state, database.ConnectionStore()
    saved = store.load()
    choice = box.selectbox("Connection", [*saved, NEW], key="connection")
    if choice == NEW:
        conn = new_connection(box)
    else:
        conn = saved[choice]
        if conn.kind != "sqlite":
            conn.password = box.text_input("Password", type="password", key=f"pw_{choice}",
                                           help="Not stored: enter it once per session.")
    left, right = box.columns(2)
    if left.button("Connect", type="primary", **full_width(st.button)):
        state.pop("db", None)
        if conn is None:
            raise database.DatabaseError("fill in the connection first")
        with st.spinner("Connecting..."):
            state.db = (conn, database.list_tables(conn))
    if choice == NEW:
        if right.button("Save", **full_width(st.button),
                        help="Saves everything except the password."):
            if conn is None:
                raise database.DatabaseError("fill in the connection first")
            store.save(conn)
            box.success(f"Saved '{conn.name}' without its password.")
    elif right.button("Delete", **full_width(st.button)):
        store.delete(choice)
        st.rerun()

    if "db" in state:
        conn, tables = state.db
        box.caption(f"Connected, read-only: {len(tables)} tables and views.")
        modes = ["Table"] + ([] if conn.kind == "odbc" else ["SQL query"])
        mode = box.radio("Read", modes, horizontal=True)
        table = query = None
        if mode == "Table":
            table = box.selectbox("Table", tables, format_func=lambda t: ".".join(filter(None, t)))
        else:
            query = box.text_area("One SELECT", placeholder="SELECT month, SUM(revenue) ...")
        limit = box.number_input("Row limit", 1_000, 5_000_000, database.MAX_ROWS, 100_000)
        if box.button("Load data", **full_width(st.button)):
            with st.spinner("Reading..."):
                df, complete = database.read(conn, table, query=query or None, max_rows=int(limit))
            source = ".".join(filter(None, table)) if table else "your query"
            state.loaded = (df, source, complete)
    if "loaded" not in state:
        return None, ""
    df, source, complete = state.loaded
    if not complete:
        st.warning(f"Only the first {len(df):,} rows of {source} were read, so **totals are too "
                   "low**. Raise the row limit, or add up the data in a query.")
    return df, source


st.set_page_config(page_title="ibcs-plotly exposure preview", layout="wide")
inject_theme_css()
st.title("What would the AI see?")
st.caption("Nothing leaves your machine. Built with ibcs-plotly: "
           "https://github.com/Zain-ul-Abdin45/ibcs-plotly")

origin = st.sidebar.radio("Data from", ["File", "Database"], horizontal=True)
df = None
if origin == "File":
    upload = st.sidebar.file_uploader(f"CSV, Parquet or JSON, up to {MAX_UPLOAD_MB} MB",
                                      type=["csv", "parquet", "json"])
    if upload is not None and upload.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.sidebar.error(f"File is over {MAX_UPLOAD_MB} MB.")
    elif upload is not None:
        df = read_upload(upload.name, upload.getvalue())
else:
    try:
        df, source = database_source(st.sidebar)
    except database.DatabaseError as e:
        st.sidebar.error(str(e))
    else:
        if df is not None:
            st.sidebar.success(f"Showing {source}: {len(df):,} rows")
if df is not None and df.empty:
    st.sidebar.warning("No rows in this source.")
    df = None
if df is None:
    st.info("Showing built-in sample data. Choose a file or a database in the sidebar.")
    df = sample_data()

tier = st.sidebar.selectbox("Exposure tier", [t.name for t in Tier], index=0)
st.sidebar.caption(TIER_HELP[tier])
goal = st.sidebar.text_input("Measure to focus on (optional)", "")
pii = tuple(st.sidebar.multiselect("Also treat as sensitive", list(df.columns)))
min_group = st.sidebar.number_input("Hide groups smaller than", 1, 50, MIN_GROUP)
rows = st.sidebar.slider("Sample rows (SAMPLE tier)", 1, 100, 20)

profile, ctx, plan = preview(df, tier, goal, pii, int(min_group), rows)
flagged = [c["name"] for c in profile["columns"] if c["pii"]]

cards = [
    ("Tier", tier),
    ("Rows x columns", f"{len(df):,} x {df.shape[1]}"),
    ("Sensitive columns", str(len(flagged))),
    ("Approx. tokens", f"{estimate_tokens(ctx):,}"),
]
for col, (label, value) in zip(st.columns(4), cards):
    col.markdown(kpi_card(label, value, na_reason=""), unsafe_allow_html=True)
if flagged:
    st.warning("Detected as sensitive, never exposed and never charted: "
               + ", ".join(f"`{c}`" for c in flagged)
               + ". Detection is heuristic; add anything else in the sidebar.")

tab_ai, tab_cols, tab_plan, tab_charts, tab_ops = st.tabs(
    ["What the AI receives", "Columns", "Plan", "Charts", "Operator settings"])

with tab_ai:
    st.caption("The data section below is exactly what an assistant would be given.")
    st.json(ctx["data"], expanded=3)
    with st.expander("Instructions sent with it"):
        st.write(ctx["instructions"])
    st.download_button("Download this bundle (JSON)", to_json(ctx), "ibcs_context.json")

with tab_cols:
    st.dataframe(pd.DataFrame(profile["columns"])[["name", "role", "dtype", "pii", "ratio"]],
                 **full_width(st.dataframe), hide_index=True)

with tab_plan:
    st.markdown(plan.to_markdown())

with tab_charts:
    ready = [c for c in plan.charts if c.status == "ready"]
    if not ready:
        st.info("No chart is ready at this tier. See the Plan tab for why.")
    else:
        everything = st.toggle(f"Open all {len(ready)} charts", value=False)
    for i, spec in enumerate(ready):
        # the invisible character makes it a new element, so "Open all" also opens closed ones
        with st.expander(spec.title + "\u200b" * everything, expanded=everything or i == 0):
            try:
                fig = render_spec(df, spec)
            except Exception as e:  # noqa: BLE001 - show the problem, do not crash the page
                st.error(f"{type(e).__name__}: this chart could not be drawn")
                continue
            st.caption(spec.rationale)
            st.plotly_chart(fig, **full_width(st.plotly_chart), config={"displayModeBar": False},
                            key=f"chart_{i}_{everything}")
            findings = check_figure(fig)
            st.caption("IBCS check: " + ("no issues" if not findings else
                                         "; ".join(f"{f.severity}: {f.rule}" for f in findings)))

with tab_ops:
    st.caption("Set these when you start the MCP server to apply what you see here.")
    lines = [f"IBCS_MCP_MAX_TIER={tier}", f"IBCS_MCP_MIN_GROUP={int(min_group)}"]
    if pii:
        lines.append("IBCS_MCP_PII_COLUMNS=" + ",".join(pii))
    lines.append("IBCS_MCP_DATA_DIR=/path/to/your/data")
    st.code("\n".join(lines) + "\nibcs-plotly-mcp", language="bash")
    st.caption("The assistant can ask for less than this ceiling, never more.")
