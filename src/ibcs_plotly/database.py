"""Read a table or query from a database into a DataFrame: SQLite, PostgreSQL, or any ODBC source.

Drivers are imported only when used: `pip install ibcs-plotly[postgres]` or `[odbc]`; SQLite needs
nothing. Connections are for reading, and passwords are never written to disk.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import pandas as pd

KINDS = ("sqlite", "postgres", "odbc")
ODBC_DRIVERS = {
    "SQL Server": "ODBC Driver 18 for SQL Server",
    "MySQL": "MySQL ODBC 8.0 Unicode Driver",
    "Oracle": "Oracle in OraClient19",
    "Impala": "Cloudera ODBC Driver for Impala",
}
MAX_ROWS = 1_000_000
TIMEOUT_SECONDS = 15
QUERY_TIMEOUT_SECONDS = 120
DEFAULT_STORE = Path("~/.config/ibcs-plotly/connections.json")

_LIBPQ_PASSWORD = re.compile(r"\bpassword\s*=\s*('(?:\\.|[^'\\])*'|\S+)\s*", re.I)
_ODBC_PASSWORD = re.compile(r"\b(?:PWD|PASSWORD)\s*=\s*(\{(?:[^}]|\}\})*\}|[^;]*);?", re.I)


class DatabaseError(ValueError):
    """A connection or query problem, worded for the user and without the password."""


@dataclass
class Connection:
    """How to reach a database. `connection_string`, if given, replaces the separate fields."""

    name: str
    kind: str
    file_path: str = ""
    driver: str = ""
    server: str = ""
    port: str = ""
    database: str = ""
    username: str = ""
    use_ssl: bool = False
    connection_string: str = field(default="", repr=False)
    password: str = field(default="", repr=False)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise DatabaseError(f"kind must be one of {KINDS}")


def from_string(text: str, name: str = "", password: str = "") -> Connection:
    """Recognise a URL (postgresql://, sqlite:///), "host=... dbname=...", or an ODBC string."""
    text = text.strip()
    low = text.lower()
    if low.startswith("sqlite:"):
        path = re.sub(r"^sqlite:(//)?/?", "", text, flags=re.I)
        return Connection(name, "sqlite", file_path=path)
    if re.match(r"postgres(ql)?(\+\w+)?://", low):
        text = "postgresql" + text[text.index("://"):]  # libpq knows no "+psycopg2"
        return Connection(name, "postgres", connection_string=text, password=password)
    if re.search(r"\b(driver|dsn|filedsn)\s*=", low):
        return Connection(name, "odbc", connection_string=text, password=password)
    if re.search(r"\b(host|dbname|service)\s*=", low):
        return Connection(name, "postgres", connection_string=text, password=password)
    if "://" in low:
        raise DatabaseError(f"{low.split('://')[0]}:// is not supported directly: use an ODBC "
                            "connection string (DRIVER=...;SERVER=...;...)")
    raise DatabaseError("not a connection string this page knows: use postgresql://..., "
                        "sqlite:///file.db, host=... dbname=..., or DRIVER=...;SERVER=...;")


def _libpq(v: str) -> str:
    return "'" + str(v).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _odbc(v: str) -> str:
    v = str(v)
    return "{" + v.replace("}", "}}") + "}" if re.search(r"[;{}=\s]", v) else v


def postgres_dsn(c: Connection) -> str:
    if c.connection_string:
        s = c.connection_string
        if not c.password:
            return s
        if "://" not in s:
            return f"{_LIBPQ_PASSWORD.sub('', s).strip()} password={_libpq(c.password)}"
        u = urlsplit(s)
        cred, _, host = u.netloc.rpartition("@")
        user = cred.split(":")[0]
        return urlunsplit(u._replace(netloc=f"{user}:{quote(c.password, safe='')}@{host}"))
    parts = {"host": c.server or "localhost", "port": c.port or "5432", "dbname": c.database,
             "user": c.username, "password": c.password,
             "sslmode": "require" if c.use_ssl else "prefer"}
    return " ".join(f"{k}={_libpq(v)}" for k, v in parts.items() if v)


def odbc_string(c: Connection) -> str:
    """Each vendor's driver has its own keywords for the address and for TLS."""
    if c.connection_string:
        s = c.connection_string
        if c.password:
            s = f"{_ODBC_PASSWORD.sub('', s).rstrip(';')};PWD={_odbc(c.password)};"
        return s
    d = c.driver.lower()
    parts = [("DRIVER", "{" + c.driver + "}")]
    if "oracle" in d:
        if c.use_ssl:
            raise DatabaseError("Oracle sets up TLS in tnsnames.ora or a wallet: use a connection "
                                "string with a DSN configured for it")
        parts.append(("DBQ", f"//{c.server}:{c.port or 1521}/{c.database}"))
    elif "impala" in d:
        parts += [("HOST", _odbc(c.server)), ("PORT", c.port or "21050"),
                  ("DATABASE", _odbc(c.database)), ("SSL", "1" if c.use_ssl else "0")]
        if c.username:
            parts.append(("AuthMech", "3"))
    elif "mysql" in d or "maria" in d:
        parts += [("SERVER", _odbc(c.server)), ("PORT", c.port or "3306"),
                  ("DATABASE", _odbc(c.database)),
                  ("SSLMODE", "REQUIRED" if c.use_ssl else "PREFERRED")]
    else:
        parts += [("SERVER", f"{c.server},{c.port}" if c.port else c.server),
                  ("DATABASE", _odbc(c.database)), ("Encrypt", "yes" if c.use_ssl else "no")]
        if not c.username:
            parts.append(("Trusted_Connection", "yes"))
    parts += [("UID", _odbc(c.username)), ("PWD", _odbc(c.password))]
    return "".join(f"{k}={v};" for k, v in parts if v)


def _driver(module: str, extra: str):
    try:
        return __import__(module)
    except ImportError as e:
        raise DatabaseError(f"the {module} driver is missing: "
                            f"pip install 'ibcs-plotly[{extra}]'") from e


def _open(c: Connection):
    if c.kind == "sqlite":
        path = Path(c.file_path).expanduser()
        if not c.file_path or not path.is_file():
            raise DatabaseError(f"no database file at {str(path)!r}")
        # read-only: a wrong path must not create an empty database either
        return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True,
                               timeout=TIMEOUT_SECONDS)
    if c.kind == "postgres":
        conn = _driver("psycopg", "postgres").connect(postgres_dsn(c),
                                                      connect_timeout=TIMEOUT_SECONDS)
        conn.read_only = True
        conn.execute(f"SET statement_timeout = {QUERY_TIMEOUT_SECONDS * 1000}")
        return conn
    conn = _driver("pyodbc", "odbc").connect(odbc_string(c), timeout=TIMEOUT_SECONDS,
                                             readonly=True)
    conn.timeout = QUERY_TIMEOUT_SECONDS
    return conn


def _secrets(c: Connection) -> list[str]:
    found = [c.password, c.connection_string]
    for pattern in (_LIBPQ_PASSWORD, _ODBC_PASSWORD):
        found += [m.strip("'{}") for m in pattern.findall(c.connection_string)]
    if "://" in c.connection_string:
        password = urlsplit(c.connection_string).netloc.rpartition("@")[0].partition(":")[2]
        found += [password, unquote(password)]  # drivers may quote it decoded
    return sorted({s for s in found if s}, key=len, reverse=True)


def _explain(c: Connection, e: Exception) -> DatabaseError:
    if isinstance(e, DatabaseError):
        return e
    text = str(e).strip() or type(e).__name__
    for s in _secrets(c):
        text = text.replace(s, "***")
    return DatabaseError(text[:500])


_PG_TABLES = """
    SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relkind IN ('r', 'v', 'm', 'p', 'f') AND NOT c.relispartition
      AND n.nspname <> 'information_schema' AND n.nspname NOT LIKE 'pg\\_%'
      AND has_schema_privilege(n.oid, 'USAGE') AND has_table_privilege(c.oid, 'SELECT')
    ORDER BY 1, 2"""


def _tables(c: Connection, conn) -> list[tuple[str, str]]:
    if c.kind == "sqlite":
        rows = conn.execute("SELECT '', name FROM sqlite_master WHERE type IN ('table', 'view') "
                            "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY name")
        return [tuple(r) for r in rows]
    if c.kind == "postgres":
        return [tuple(r) for r in conn.execute(_PG_TABLES).fetchall()]
    hidden = {"sys", "information_schema", "performance_schema", "mysql"}
    return sorted((r[1] or "", r[2]) for r in conn.cursor().tables()
                  if r[3] in ("TABLE", "VIEW") and (r[1] or "").lower() not in hidden)


def list_tables(c: Connection) -> list[tuple[str, str]]:
    """(schema, table) for every table and view this user may read. Also tests the connection."""
    try:
        with closing(_open(c)) as conn:
            return _tables(c, conn)
    except Exception as e:  # noqa: BLE001 - each driver has its own error classes
        raise _explain(c, e) from None


def _quoted(c: Connection, conn, table: tuple[str, str]) -> str:
    q = '"'
    if c.kind == "odbc":
        q = (conn.getinfo(29) or "").strip()  # SQL_IDENTIFIER_QUOTE_CHAR: ` in MySQL
        if not q and not all(re.fullmatch(r"\w*", p) for p in table):
            raise DatabaseError("this driver cannot quote a name with special characters")
    return ".".join(q + p.replace(q, q * 2) + q if q else p for p in table if p)


# Quoted text and comments. A comment ends at \r too, as PostgreSQL has it.
_SQL_OPAQUE = re.compile(r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|--[^\r\n]*|/\*.*?\*/""", re.S)


def _one_select(sql: str) -> str:
    """The query without a closing ';'. Refuses a second statement: after a COMMIT, PostgreSQL
    would no longer be read-only. So where a ';' might not be inside quotes, the answer is no."""
    def blank(m: re.Match) -> str:
        text = m.group()
        return " " * len(text) if text[0] in "-/" else "x" * len(text)

    sql = sql.strip()
    code = _SQL_OPAQUE.sub(blank, sql).rstrip()
    while code.endswith(";"):
        code = code[:-1].rstrip()
    unclear = (  # other ways to quote, or comments inside comments: dialects differ
        "\\" in sql or "\0" in sql or re.search(r"\$\w*\$", sql)
        or any("/*" in m[2:] for m in _SQL_OPAQUE.findall(sql) if m.startswith("/*")))
    if not re.match(r"[\s(]*(select|with)\b", code, re.I) or ";" in code \
            or (unclear and ";" in sql[:len(code)]):
        raise DatabaseError("write one SELECT (or WITH ... SELECT), not several statements")
    return sql[:len(code)]


def _frame(names: list[str], rows: list) -> pd.DataFrame:
    df = pd.DataFrame.from_records([tuple(r) for r in rows], columns=names, coerce_float=True)
    for i, n in enumerate(names):
        s = df.iloc[:, i]
        first = s.dropna().head(1)
        if s.dtype == object and len(first) and type(first.iloc[0]) is dt.date \
                and names.count(n) == 1:
            df[n] = pd.to_datetime(s, errors="coerce")
    return df


def read(c: Connection, table: tuple[str, str] | None = None, *, query: str | None = None,
         max_rows: int = MAX_ROWS) -> tuple[pd.DataFrame, bool]:
    """(rows, complete). complete is False if the source has more than `max_rows` rows: totals
    would then be too low, so say so or aggregate in a query.

    Queries are for SQLite and PostgreSQL, where the database itself refuses to write.
    """
    if (table is None) == (query is None):
        raise DatabaseError("give either a table or a query")
    if max_rows < 1:
        raise DatabaseError("max_rows must be at least 1")
    if query is not None and c.kind == "odbc":
        raise DatabaseError("queries are not available over ODBC, where read-only access cannot "
                            "be enforced: choose a table, or create a view")
    try:
        with closing(_open(c)) as conn:
            if query is not None:
                sql = _one_select(query)
            else:
                if tuple(table) not in _tables(c, conn):
                    raise DatabaseError(f"no readable table {'.'.join(filter(None, table))!r}")
                sql = f"SELECT * FROM {_quoted(c, conn, table)}"
            # a named cursor streams from PostgreSQL instead of fetching everything first
            cur = conn.cursor(name="ibcs") if c.kind == "postgres" else conn.cursor()
            cur.execute(sql)
            rows = cur.fetchmany(max_rows + 1)
            names = [str(d[0]) for d in cur.description]
            cur.close()
    except Exception as e:  # noqa: BLE001 - each driver has its own error classes
        raise _explain(c, e) from None
    return _frame(names, rows[:max_rows]), len(rows) <= max_rows


def without_password(c: Connection) -> dict:
    """What may be stored: everything but the password, also if it is inside the string."""
    d = asdict(c)
    del d["password"]
    s = c.connection_string
    if "://" in s:
        u = urlsplit(s)
        cred, at, host = u.netloc.rpartition("@")
        s = urlunsplit(u._replace(netloc=cred.split(":")[0] + at + host))
    elif c.kind == "odbc":
        s = _ODBC_PASSWORD.sub("", s)
    else:
        s = _LIBPQ_PASSWORD.sub("", s).strip()
    if re.search(r"(password|pwd)\s*=", s, re.I):
        raise DatabaseError("the connection string still contains a password: move it to the "
                            "password field before saving")
    d["connection_string"] = s
    return d


class ConnectionStore:
    """Named connections in a JSON file only you can read. Passwords are left out."""

    def __init__(self, path: str | Path | None = None):
        path = path or os.environ.get("IBCS_CONNECTIONS_FILE") or DEFAULT_STORE
        self.path = Path(path).expanduser()

    def load(self) -> dict[str, Connection]:
        if not self.path.exists():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return {n: Connection(**d) for n, d in raw.items()}
        except (ValueError, TypeError, AttributeError) as e:
            raise DatabaseError(f"cannot read {self.path}: {type(e).__name__}") from None

    def _write(self, items: dict[str, Connection]) -> None:
        raw = {n: without_password(c) for n, c in sorted(items.items())}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w",
                  encoding="utf-8") as f:
            json.dump(raw, f, indent=2)
        tmp.replace(self.path)

    def save(self, c: Connection) -> None:
        if not c.name.strip():
            raise DatabaseError("give the connection a name")
        self._write({**self.load(), c.name: c})

    def delete(self, name: str) -> None:
        self._write({n: c for n, c in self.load().items() if n != name})


__all__ = ["KINDS", "MAX_ROWS", "ODBC_DRIVERS", "Connection", "ConnectionStore", "DatabaseError",
           "from_string", "list_tables", "read"]
