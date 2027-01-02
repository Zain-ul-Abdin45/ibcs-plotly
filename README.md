<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/ibcs-plotly-header-dark.svg">
  <img src="https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/ibcs-plotly-header-light.svg" alt="ibcs-plotly" width="480">
</picture>
</h1>

Interactive [IBCS](https://www.ibcs.com/)-style business charts on Plotly, with optional Streamlit components.

*Not officially affiliated with or certified by the IBCS Association or Plotly.*

IBCS (International Business Communication Standards) fixes a small set of
rules for business reports: current-period and comparison-period values get
consistent colors, variance gets its own consistent colors, composition
charts are sorted bars instead of pies, and comparable small multiples share
one scale. This library gives you those chart types as plain functions that
return a `plotly.graph_objects.Figure`, plus a thin Streamlit layer for KPI
cards and the AC/PY/variance legend.

There's an existing IBCS-inspired Python package,
[clean_business_chart](https://github.com/MarcelW1323/clean_business_chart),
built on matplotlib. This one targets interactive dashboards (Plotly +
Streamlit) rather than static reports.

## Install

```bash
pip install ibcs-plotly            # core: plotly + pandas + numpy
pip install ibcs-plotly[streamlit] # + Streamlit KPI cards / legend
```

## Quick start: let an AI plan your charts

```python
import pandas as pd
from ibcs_plotly.planner import build_plan, render_spec

df = pd.read_csv("sales.csv")
plan = build_plan(df, tier="STATS")      # the AI-readable plan: roles, calculations, chart specs
print(plan.to_markdown())
render_spec(df, plan.charts[0]).show()   # build the first chart locally, on the full data
```

Want an assistant to do this for you? [Connect it over MCP](#connect-it-to-claude-or-another-assistant).

## Quick example

```python
from ibcs_plotly import grouped_column, compare_periods

df_ac, df_py, py_year = compare_periods(df, period_col="year", current=2026)

fig = grouped_column(
    ac=df_ac.groupby("month")["revenue"].sum(),
    py=df_py.groupby("month")["revenue"].sum(),
    labels=month_names,
)
fig.show()
```

See [`examples/streamlit_demo.py`](https://github.com/Zain-ul-Abdin45/ibcs-plotly/blob/main/examples/streamlit_demo.py) for a full
dashboard on synthetic data — run it with:

```bash
pip install -e ".[streamlit]"
streamlit run examples/streamlit_demo.py
```

## Plan charts with AI (MCP)

`ibcs_plotly.planner` profiles a dataset, works out what can be calculated
(variance against last year, budget or forecast, share, rank, trend, rolling, YTD), and emits a
plan of IBCS chart specs that a developer - or an agent - can build from.
An MCP server exposes this to any MCP-capable assistant.

The operator decides how much of the data the AI may see; the AI can ask for
less per call, never more:

| Tier | The AI receives |
|---|---|
| `SCHEMA` | column names, dtypes, inferred roles (measure / dimension / time / period / id) |
| `STATS` | + null %, min/max/mean, date ranges, top categories (groups under 5 rows are hidden; the leftover rows are reported as `other_rows` and never total fewer than 5, so subtraction cannot recover them) |
| `SAMPLE` | + a small random row sample |
| `FULL` | + all rows (capped). PII columns are masked in SAMPLE/FULL by default |

Columns that hold people's names (`customer_name`, or `employee` with values like "Ann Lee") count as PII, as do
emails, phones and addresses. PII columns are not charted by the planner. Figures about them are not PII: `birth_rate`,
`card_sales` and `tokens_used` are charted. Detection is a best effort: add your own
with `IBCS_MCP_PII_COLUMNS`. Chart requests cannot name PII values, or any value from the data at `SCHEMA`.

```bash
pip install "ibcs-plotly[mcp]"
IBCS_MCP_DATA_DIR=./data IBCS_MCP_MAX_TIER=STATS ibcs-plotly-mcp
```

It reads CSV, Parquet, JSON and Excel (`.xlsx`) files.

Tools: `load_dataset`, `describe_dataset`, `plan_charts`, `llm_context_bundle`,
`analyze_dataset`, `check_chart`, `render_chart`.
Charts are always rendered locally on the full data; the AI only gets back a
file path. Without MCP, the same pieces work as a library:

```python
from ibcs_plotly.planner import build_plan, render_spec
plan = build_plan(df, tier="STATS")
print(plan.to_markdown())
render_spec(df, plan.charts[0]).show()
```

### Connect it to Claude or another assistant

Point the server at a folder of data files. The assistant can only read inside that folder,
and only up to the tier you set.

Claude Code:

```bash
pip install "ibcs-plotly[mcp]"
claude mcp add ibcs -e IBCS_MCP_DATA_DIR=$PWD/data -e IBCS_MCP_MAX_TIER=STATS -- ibcs-plotly-mcp
```

Claude Desktop or any client that uses a JSON config:

```json
{
  "mcpServers": {
    "ibcs": {
      "command": "ibcs-plotly-mcp",
      "env": { "IBCS_MCP_DATA_DIR": "/path/to/data", "IBCS_MCP_MAX_TIER": "STATS" }
    }
  }
}
```

Then ask, for example: *"Load sales.csv and plan the charts that show how revenue compares with last year."*
The assistant loads the file, reads the plan, and asks for charts to be rendered. The images are written
to your machine; the assistant never receives more than the tier allows. Optional settings:
`IBCS_MCP_MIN_GROUP`, `IBCS_MCP_PII_COLUMNS`, `IBCS_MCP_ALLOW_PII`, `IBCS_MCP_MAX_BYTES`,
`IBCS_MCP_CACHE_BYTES`, `IBCS_MCP_MAX_CONCURRENCY`, `IBCS_MCP_OUTPUT_DIR`, `IBCS_MCP_OUTPUT_URL`.

### Serve a team over HTTP

`ibcs-plotly-http` serves the same tools, under the same tier ceiling, to many people:

```bash
echo "alice:$(openssl rand -hex 32)" > tokens.txt        # one user:token per line
IBCS_MCP_DATA_DIR=./data IBCS_MCP_MAX_TIER=STATS IBCS_HTTP_TOKENS_FILE=tokens.txt ibcs-plotly-http
claude mcp add --transport http ibcs http://localhost:8000/mcp --header "Authorization: Bearer <token>"
```

To run several replicas behind nginx with Docker, follow the comment at the top of
[`deploy/compose.yaml`](https://github.com/Zain-ul-Abdin45/ibcs-plotly/blob/main/deploy/compose.yaml).

| To handle | Change |
|---|---|
| bigger files | `IBCS_MCP_MAX_BYTES`, then `IBCS_MCP_CACHE_BYTES` and the machine's memory |
| more users on one machine | `IBCS_HTTP_WORKERS` (each worker has its own cache, so memory use multiplies) |
| more users than one machine | more replicas: requests carry no session, so any replica can answer any call |

- Replicas must see the same data directory. It can be mounted read-only if `IBCS_MCP_OUTPUT_DIR` is set.
- A dataset's name is its path in the data directory, and a changed file is read again on the next call.
- Charts are written on the server under unique names. Set `IBCS_MCP_OUTPUT_URL` if a web server behind
  your company sign-in serves that folder; results then include a link. Old charts are not deleted for you.
- Each call is logged as one JSON line: user, tool, dataset, tier, outcome and duration, never cell values.
- `/healthz` and `/readyz` are for load balancers. Terminate TLS there too: the server speaks plain HTTP.
- All tokens have equal access. Run one deployment per team if teams must not see each other's data.

Measured with 12 clients planning charts on a 1-million-row file: 17 calls/s with one replica and
41 with three, all on one 11-CPU laptop. Stopping a replica during the run caused no failed calls.

### Exposure preview

`streamlit run examples/exposure_preview.py` shows exactly what an assistant would receive from your data
at each tier, before you connect anything. Upload a file, connect to a database, or use the built-in sample. Pick a tier, mark extra
sensitive columns, and read the JSON, the plan and the charts. The last tab prints the matching MCP server
settings. Nothing leaves your machine.

<img src="https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/exposure_preview_overview.png" alt="Exposure preview at the STATS tier" width="800">

At the SAMPLE tier the email column is masked in every row:

<img src="https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/exposure_preview_masked_rows.png" alt="Masked rows at the SAMPLE tier" width="800">

### Read from a database

```bash
pip install "ibcs-plotly[postgres]"   # or [odbc] for SQL Server, MySQL, Oracle, Impala; SQLite needs nothing
```

```python
from ibcs_plotly import database as db

conn = db.from_string("postgresql://user:password@host:5432/sales")
db.list_tables(conn)                                # [("public", "orders"), ...]
df, complete = db.read(conn, ("public", "orders"))  # complete is False if the row limit cut it off
df, _ = db.read(conn, query="SELECT month, region, SUM(revenue) AS revenue FROM orders GROUP BY 1, 2")
```

- Connection strings can be `postgresql://...`, `host=... dbname=...`, `sqlite:///file.db`, or ODBC
  (`DRIVER={...};SERVER=...;`). `db.Connection` takes the separate fields instead.
- A query is one SELECT. Comments, and `;` inside quotes, are fine.
- SQLite and PostgreSQL are opened read-only. Over ODBC the driver may ignore that request, so use a read-only
  account; only tables and views can be read there, not free queries.
- `db.ConnectionStore` saves connections for reuse, without the password.
- PostgreSQL and SQLite were tested against real databases. The ODBC connection strings follow the vendors'
  documentation and have not been tried against live servers yet.

The exposure preview has the same as a form. Run it on your own machine: whoever opens the page can connect to
any database that machine can reach.

### Costs, churn and other measures where less is better

Green means good news, so for a cost an increase is red. The planner decides this from the column name
(`cost`, `expense`, `churn`, `defects`...) and says so in the plan's warnings. To decide yourself, set it on
the chart spec, or on the chart, KPI card or legend directly:

```python
plan.charts[0].params["higher_is_better"] = False
variance_waterfall(labels, ac, py, higher_is_better=False)
kpi_card("Operating cost", "$1.2M", delta_pct=4.0, higher_is_better=False)   # red, up arrow
```

### Measures that are averaged, not added up

Rates, prices, scores and readings are averaged: `conversion_rate`, `unit_price`, `temp_max`, `wind_speed`, `age`.
Everything else is summed, and so are names that say they are a total or a count, such as `total_price`. The plan
says when it averages. The names are English; to decide yourself, set `agg` in the chart spec:

```python
plan.charts[0].params["agg"] = "mean"   # or "sum"
```

Differences between averages do not add up either, so their variance chart has no total bar, and a category with
only one of the two values reads "n/a". For sums, categories beyond the 30 largest changes are shown as "Other".

### Headcount, stock and balances

100 people for 12 months are 100 people, not 1,200. Columns named like a level (`headcount`, `stock_level`,
`account_balance`, `active_users`, `population`) are added up across teams but not over time: each month or year
shows its last date (`agg="closing"`). They get no year-to-date or full-year total. Names that describe a flow,
such as `new_employees` or `stock_sold`, are summed as usual.

If groups report on different dates there is no common closing date, so charts average and the plan warns. Set it
yourself for other names, such as a column called `count`:

```python
plan.charts[0].params.update(agg="closing", time_col="date")
```

### Budget and forecast

The planner compares actuals (AC) with a plan or budget (PL) and a forecast (FC), from either layout:

| Layout | Example | Recognised by |
|---|---|---|
| columns | `revenue_actual`, `revenue_budget`, `revenue_forecast` (or `revenue`, `budget`) | `actual`, `budget`, `plan`, `target`, `forecast`... in the name |
| rows | `scenario` = Actual / Budget / Forecast, beside one `revenue` column | those words as the labels |

Each reference gets a column chart by period and a variance waterfall by dimension. Plan bars are outlined
and forecast bars hatched.

- Only periods that have both values are compared, for the latest year that has both. Actuals up to June are
  compared with the budget up to June, also when the months ahead are filled with 0.
- All other charts use the actual rows only, so a budget is never added to the actuals.
- Budgets are matched by month. A budget that looks quarterly or yearly is flagged `needs_work`, and daily
  actuals that stop mid-month get a warning.
- With several versions ("Budget v1", "Budget v2") nothing is compared until you pick one:
  set `reference` to `"PL"` and `reference_scenario` to the label in the chart spec.

Without the planner, pass the values yourself:

```python
grouped_column(actual, budget, months, reference="PL")
kpi_card("Revenue", "$1.2M", delta_pct=-3.0, reference="PL")   # "3.0% vs PL"
```

### Statistics: what is real, what is noise

```python
from ibcs_plotly.planner import insights

for f in insights(df)["findings"]:
    print(f["text"])
# revenue against 2025: +1,083 (+2.3%). Biggest movements by product: P1 (+3,033.83), ...
# revenue was above 2025 in 4 of 6 months: the overall gap could come from a few months ...
```

| Question | Method | Needs |
|---|---|---|
| Is it rising or falling? | seasonal Mann-Kendall test, Theil-Sen slope, 99% confidence | 24 months, or 42 days |
| Which periods are unusual? | distance from a median-based seasonal pattern | 36 months, or 42 days |
| What drove the change against PY, plan or forecast? | change per category | something to compare with |
| Is the gap consistent, or a few months? | paired permutation test | 6 matched months |
| Where will the year end, and will we reach the target? | actuals so far plus your forecast or a statistical one, against plan or last year; the chance comes from simulated futures | 28 months and an unfinished year |
| What is a typical value? | median and percentiles, and the share held by the top 1% | 20 values |
| Do a few customers or products carry the total? | share of the top 10%, and how many make up 80% | 10 groups |
| How reliable is a rate (conversion, churn)? | Wilson range, and the groups that clearly differ | a yes/no column |
| Where is it heading? | the best of several simple methods, chosen by replaying the past; 80% range | 28 months, or 42 days |

A question the data cannot answer is listed under `skipped` with the reason. Incomplete first and last months
are left out. Findings describe patterns, not causes, and a forecast does not know about planned price
changes or lost customers.

Assistants get the same through the `analyze_dataset` tool. It needs a `STATS` ceiling, and withholds figures
that rest on fewer than `IBCS_MCP_MIN_GROUP` rows. The planner also adds a forecast chart when there is enough
history and the data has no forecast of its own.

The full-year outlook is also a chart: actual months solid, remaining months hatched, against the plan. If the
plan does not cover the whole year, last year is used instead and the finding says so. On small tables that are
already totals, `STATS` withholds most findings; use `insights(df, tier="SAMPLE")` when the reader may see rows.

Single amounts such as invoices or fares are rarely bell-shaped, so nothing here uses "average plus or minus two
standard deviations" on them.

The functions in `ibcs_plotly.stats` (`trend`, `anomalies`, `drivers`, `consistent_change`, `forecast`,
`forecast_total`, `distribution`, `concentration`, `rate`) take plain lists and work on their own. They were checked against scipy and pymannkendall, and by simulation: the
80% range covered 73 to 91% of outcomes across four kinds of series, and 69 to 86% for
multi-month totals, so treat the range and the chance as slightly optimistic. Series that drift for long stretches still
trigger false trends more often than the confidence level suggests.

### LLM-ready export and IBCS rule check

```python
from ibcs_plotly.planner import llm_context, estimate_tokens, to_json
ctx = llm_context(df, tier="STATS", goal="revenue by region")  # instructions + data view + plan
print(estimate_tokens(ctx))        # check it fits the prompt before pasting
prompt_payload = to_json(ctx)

from ibcs_plotly import check_figure
for f in check_figure(fig):        # works on any Plotly figure
    print(f.severity, f.rule, f.message)
```

`check_figure` flags pies and sunbursts, 3D, truncated or logarithmic bar axes, unshared small-multiple
scales, wrong AC/PY/variance colors, filled plan or forecast bars, too many categories and color noise.
It checks only what is mechanically verifiable from the figure; it cannot
judge titles, units or message quality.

## Tested on real data

<img src="https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/real_data_charts.gif" alt="Charts planned for real open datasets" width="800">

Every chart above and below is the planner's own output for a real public dataset
(nothing hand-drawn); each image carries its source and licence.

| Chart | Dataset | What it shows |
|---|---|---|
| [AC vs PY by month](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/retail_months.png) | UCI Online Retail II | 2011 against the same dates of 2010 |
| [Bars by country](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/retail_countries.png) | UCI Online Retail II | ranked, AC over PY |
| [Daily trend](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/taxi_daily.png) | NYC taxi, Jan 2024 | daily grain because the data spans one month |
| [Small multiples](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/taxi_vendors.png) | NYC taxi, Jan 2024 | one scale across panels |
| [Bars by country](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/co2_countries.png), [variance](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/co2_variance.png) | Our World in Data CO2 | "World" and regional totals excluded |
| [Row counts by district](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/chicago_events.png) | Chicago crimes | no numeric column, so it counts events |
| [AC vs PY by month](https://raw.githubusercontent.com/Zain-ul-Abdin45/ibcs-plotly/main/docs/images/real/seattle_months.png) | Seattle weather | 2015 against 2014 |

### What was tested

The test suites are kept out of this repository (unit tests, seed data, the downloaded datasets, the
harnesses and their reports all live in git-ignored `tests/` and `testdata/`), and were run locally before
release. CI runs lint, an import check of every module, and an end-to-end smoke test of plan, render and lint.

| Suite | Data | Checks | Covers |
|---|---|---|---|
| Unit tests | small crafted frames and the datasets below | 765 | roles, averaged or summed, closing levels, cost measures, budget and forecast, statistics, full-year outlook, forecasts replayed against what really happened, tiers, plans, rendering, lint, MCP session, HTML escaping, caching, concurrency, HTTP sign-in, two servers sharing work |
| Synthetic harness | 62 generated files | 3,263 | edge cases: negatives, nulls, infinities, 500k rows, 200 columns, a dozen date formats, hidden and obvious PII, prompt-injection text, path escapes, bad files |
| Real-data harness | 29 open datasets (below) | 1,320 | all four exposure tiers; no cell text at SCHEMA; small groups hidden at STATS and not recoverable by subtraction; PII never exposed; chart totals re-computed with plain pandas; plausibility review |
| MCP end to end | stdio server | 1 script | all seven tools, tier ceiling, path-traversal refusals |
| Assistant test | real Claude sessions using the MCP server, no other tools | 12 prompts | tier ceilings respected, PII masked, small groups hidden, prompt injection in the data not obeyed, path escape refused |

| Dataset | Licence | Rows | Stresses |
|---|---|---|---|
| UCI Online Retail II | CC BY 4.0 | 1,067,371 | cancellations and returns, mixed-type invoice ids, missing customer ids |
| NYC TLC yellow taxi, Jan 2024 | open data | 2,964,624 | stray dates from 2002/2009/2023, negative fares, float counts with NaN |
| NYC 311, Jan 2024 | public domain | 100,000 | street addresses, free text, many sparse columns |
| Chicago crimes 2023 (sample) | public domain | 100,000 | code columns, coordinates, no numeric measure |
| Our World in Data CO2 | CC BY 4.0 | 50,411 | 79 columns, heavy missing data, regional totals beside countries |
| Movies, cars, gapminder, stocks | vega-datasets | 406 to 3,201 | text dates, JSON, nulls |
| Seattle weather, flights, titanic, penguins, diamonds | NOAA, seaborn-data | 144 to 53,940 | month names, small groups, no time column |
| COVID-19 by country (JHU), World Bank GDP | CC BY 4.0 | 13,979 to 161,568 | running totals, aggregates beside countries, ISO country codes |
| SF building permits, LA parking citations (samples) | public domain | 50,000 each | addresses and owner names, zero-padded lot codes, sparse columns |
| MTA revenue and staffing (New York State) | open data | 8,994 to 29,270 | real budget beside actuals, several plan versions, unfilled months |
| US employment, unemployment by industry, population, Iowa electricity, planets, health expenditure, tips, S&P 500 list | vega-datasets, seaborn-data, datahub | 51 to 19,000 | period columns, year/month beside a date, negative changes, a table with no measure |

Real data found problems synthetic data did not, all fixed and covered by unit tests: code columns such as
`zip`, `district` and `iucr` read as measures or dates; invoice ids with cancellation prefixes turned
into numbers and blanked; latitude and longitude summed; regional totals double counted; stray dates
picked as the comparison year; a part-year compared with a full year; monthly lines for one month of data;
street addresses missed as PII; ID-like columns charted as categories; zero-padded codes such as
lot `008` turned into numbers, and codes with a few letters silently blanked.

Not covered: charts are never judged for meaning (only for the rules listed above), PII detection
is heuristic, and derived measures such as quantity times price are not built for you.

Charts built from CC BY datasets credit their sources in the image:
Our World in Data, "CO2 and Greenhouse Gas Emissions" (CC BY 4.0);
Chen, D. (2012), "Online Retail II", UCI Machine Learning Repository (CC BY 4.0).

## What's included

- `grouped_column`, `horizontal_bar`, `variance_waterfall`, `small_multiples`,
  `line_comparison`
  — chart primitives, framework-agnostic
- `compare_periods`, `safe_delta_pct` — period-over-period comparison helpers
- `IBCSTheme` — colors/layout as a dataclass you can override
- `ibcs_plotly.streamlit_ext` — `kpi_card`, `legend_html`, `inject_theme_css`

- `ibcs_plotly.planner` — dataset profiling, exposure tiers, chart plans, spec renderer, LLM export
- `ibcs_plotly.check_figure` — checks any Plotly figure against a set of IBCS rules
- `ibcs_plotly.mcp_server` — MCP server (`ibcs-plotly-mcp`) for AI-assisted chart planning
- `ibcs_plotly.http_server` — the same tools over HTTP for a team (`ibcs-plotly-http`)

Not in scope yet: matplotlib/other backends, PDF/PPT export.

## Contributing

See [CONTRIBUTING.md](https://github.com/Zain-ul-Abdin45/ibcs-plotly/blob/main/CONTRIBUTING.md), and
[SECURITY.md](https://github.com/Zain-ul-Abdin45/ibcs-plotly/blob/main/SECURITY.md) for reporting a data leak or other
security problem. Changes are listed in
[CHANGELOG.md](https://github.com/Zain-ul-Abdin45/ibcs-plotly/blob/main/CHANGELOG.md).

## License

MIT
