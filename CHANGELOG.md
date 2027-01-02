# Changelog

Full notes for each version are on the
[releases page](https://github.com/Zain-ul-Abdin45/ibcs-plotly/releases).

## 0.5.0

### Added
- `check_figure` also reports logarithmic bar axes, cut-off axes of negative bars, limits set through
  `minallowed` or `autorangeoptions`, sunburst and funnel-area charts, and plan or forecast bars that are
  filled like actuals.
- `streamlit_ext.full_width` stretches an element in both old and new Streamlit versions.
- Type information for editors and type checkers (`py.typed`).
- `SECURITY.md`, `CONTRIBUTING.md`, this changelog and issue templates.

### Fixed
- Database queries may start with a comment or a bracket, and may contain `;` inside quotes or comments.
- A missing value no longer turns the total of `variance_waterfall` into "nan": it reads "n/a" and is left
  out of the total. `safe_delta_pct` returns `None` for missing values.
- Database error messages also hide a password that was percent-encoded in the connection URL.
- The Streamlit demo compares a part-year with the same dates of the year before, not with the full year.
- The examples no longer use `use_container_width`, which Streamlit is removing.

### Changed
- `is_compliant` can now return `False` for charts that passed before, because of the new checks.

## 0.4.2 (2027-01-02)
- The `[mcp]` install reads Parquet and Excel files.
- Figures such as `birth_rate` and `card_sales` are no longer treated as personal data.

## 0.4.1 (2027-01-02)
- **Security:** chart requests over MCP or HTTP could reveal values above the allowed tier. Please upgrade.
- People's names count as personal data.
- Waterfall totals cover every category, and averages without data are no longer shown as 0.

## 0.4.0 (2027-01-01)
- Budget and forecast comparisons, statistics, full-year outlook, and reading from databases.
- Rising costs are red, readings are averaged, and headcount or stock shows closing levels.

## 0.3.0 (2027-01-01)
- HTTP server for teams, faster planning on large files, and "n/a" where a percentage has no meaning.
