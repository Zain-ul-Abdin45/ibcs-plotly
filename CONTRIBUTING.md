# Contributing

Bug reports and pull requests are welcome. For a larger change, please open an issue first.

## Set up

```bash
git clone https://github.com/Zain-ul-Abdin45/ibcs-plotly
cd ibcs-plotly
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,streamlit,mcp]"
```

## Before you open a pull request

- Run `ruff check src examples`.
- The full test suite is not in the repository yet. CI runs lint and the smoke tests in
  [`.github/workflows/ci.yml`](.github/workflows/ci.yml); please add a check there if you fix a bug, and
  describe in the pull request how you tested the change.
- Python 3.10 and the oldest versions in `pyproject.toml` must keep working. CI tests them.
- Add a line to [CHANGELOG.md](CHANGELOG.md) if users will notice the change.

## What matters here

- **Numbers must be right.** If a figure cannot be worked out, show "n/a" or raise an error.
- **Nothing above the exposure tier may leak**, including through error messages. They must not quote cells.
- **Same meaning, same look.** AC, PY, PL, FC and variance keep their notation in every chart.

Security problems: see [SECURITY.md](SECURITY.md).

ibcs-plotly is not officially affiliated with or certified by the IBCS Association or Plotly.
