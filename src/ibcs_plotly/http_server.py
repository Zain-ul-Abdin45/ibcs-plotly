"""Serve the MCP tools to a team over HTTP, on one machine or many.

Run:  IBCS_MCP_DATA_DIR=/data IBCS_HTTP_TOKENS_FILE=/run/secrets/tokens ibcs-plotly-http

Every request stands alone (no server-side sessions), so any number of workers or replicas
can sit behind a plain load balancer as long as they see the same data directory.
Clients connect to http://<host>:<port>/mcp with "Authorization: Bearer <token>".

All IBCS_MCP_* settings in mcp_server.py apply, plus:
  IBCS_HTTP_TOKENS_FILE   file with one "user:token" per line (# starts a comment)
  IBCS_HTTP_TOKENS        the same, comma-separated, if a file is not practical
  IBCS_HTTP_ALLOW_ANONYMOUS "1" to run without tokens; only this machine can connect
  IBCS_HTTP_HOST          address to listen on (default 127.0.0.1)
  IBCS_HTTP_PORT          default 8000
  IBCS_HTTP_WORKERS       processes (default 1); each has its own dataset cache
  IBCS_HTTP_ALLOWED_HOSTS comma-separated Host headers to accept (default: any, with tokens)

GET /healthz says the process is up; GET /readyz says the data and output folders are usable.
Every token has the same access. For teams that must not see each other's data, run one
deployment per team. TLS belongs in the load balancer.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from pathlib import Path

from .mcp_server import Session, audit_log, build_server, current_user

MIN_TOKEN_CHARS = 24


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def parse_tokens(text: str) -> dict[str, bytes]:
    """{user: token digest} from "user:token" entries separated by newlines or commas."""
    out: dict[str, bytes] = {}
    for line in text.splitlines():
        for entry in line.split("#", 1)[0].split(","):
            if not entry.strip():
                continue
            user, sep, token = (part.strip() for part in entry.partition(":"))
            # never echo the entry: it may be a token pasted without a user name
            if not sep or not user:
                raise SystemExit("each token entry must look like user:token")
            if len(token) < MIN_TOKEN_CHARS:
                raise SystemExit(f"the token for {user!r} is shorter than {MIN_TOKEN_CHARS} "
                                 "characters; generate one with: openssl rand -hex 32")
            if user in out:
                raise SystemExit(f"{user!r} has more than one token")
            out[user] = _digest(token)
    return out


def _tokens_from_env() -> dict[str, bytes]:
    file = os.environ.get("IBCS_HTTP_TOKENS_FILE")
    tokens = parse_tokens(Path(file).read_text() if file
                          else os.environ.get("IBCS_HTTP_TOKENS", ""))
    if not tokens and os.environ.get("IBCS_HTTP_ALLOW_ANONYMOUS") != "1":
        raise SystemExit("Set IBCS_HTTP_TOKENS_FILE (or IBCS_HTTP_TOKENS) so only known users "
                         "can connect, or IBCS_HTTP_ALLOW_ANONYMOUS=1 to try it on localhost.")
    return tokens


class _Gate:
    """ASGI wrapper: health endpoints, bearer-token check, and the user name for the audit log."""

    def __init__(self, app, session: Session, tokens: dict[str, bytes]):
        self.app, self.session, self.tokens = app, session, tokens

    def _user(self, scope) -> str | None:
        if not self.tokens:
            # the peer address, unlike the Host header, cannot be forged by a remote client
            peer = (scope.get("client") or ("",))[0]
            return "anonymous" if peer in ("127.0.0.1", "::1") else None
        header = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        scheme, _, token = header.partition(" ")
        given = _digest(token.strip())
        found = None
        for user, digest in self.tokens.items():  # no early exit: constant-time over all users
            if hmac.compare_digest(given, digest):
                found = user
        return found if scheme.lower() == "bearer" else None

    def _ready(self) -> bool:
        return (os.access(self.session.data_dir, os.R_OK | os.X_OK)
                and os.access(self.session.output_dir, os.W_OK | os.X_OK))

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":  # lifespan
            return await self.app(scope, receive, send)
        if scope["path"] == "/healthz":
            return await _reply(send, 200, {"status": "ok"})
        if scope["path"] == "/readyz":
            ready = self._ready()
            return await _reply(send, 200 if ready else 503, {"ready": ready})
        user = self._user(scope)
        if user is None:
            return await _reply(send, 401, {"error": "missing or unknown bearer token"},
                                [(b"www-authenticate", b"Bearer")])
        reset = current_user.set(user)
        try:
            await self.app(scope, receive, send)
        finally:
            current_user.reset(reset)


async def _reply(send, status: int, body: dict, headers: list | None = None) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), *(headers or [])]})
    await send({"type": "http.response.body", "body": json.dumps(body).encode()})


def build_app(session: Session, tokens: dict[str, bytes],
              allowed_hosts: tuple[str, ...] = ()):
    """ASGI app for `session`. Without tokens, only clients on this machine are served."""
    if not session.stateless:
        raise ValueError("HTTP needs Session(stateless=True): users would share dataset names")
    try:
        from mcp.server.transport_security import TransportSecuritySettings
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Install the MCP extra: pip install 'ibcs-plotly[mcp]'") from e

    hosts = list(allowed_hosts)
    if not tokens and not hosts:
        hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    options = dict(stateless_http=True, json_response=True,
                   transport_security=TransportSecuritySettings(
                       enable_dns_rebinding_protection=bool(hosts), allowed_hosts=hosts))
    try:
        from mcp.server import mcpserver  # noqa: F401  (mcp >= 2: options go to the app)
    except ImportError:
        app = build_server(session, **options).streamable_http_app()  # mcp 1.x
    else:
        app = build_server(session).streamable_http_app(**options)
    return _Gate(app, session, tokens)


def create_app():
    """App factory configured from the environment; each uvicorn worker calls it."""
    if not audit_log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        audit_log.addHandler(handler)
        audit_log.setLevel(logging.INFO)
        audit_log.propagate = False
    hosts = tuple(h.strip() for h in os.environ.get("IBCS_HTTP_ALLOWED_HOSTS", "").split(",")
                  if h.strip())
    return build_app(Session.from_env(stateless=True), _tokens_from_env(), hosts)


def main() -> None:  # pragma: no cover
    try:
        import uvicorn
    except ImportError as e:
        raise SystemExit("Install the MCP extra: pip install 'ibcs-plotly[mcp]'") from e
    create_app()  # fail here with a clear message, not once per worker
    uvicorn.run("ibcs_plotly.http_server:create_app", factory=True,
                host=os.environ.get("IBCS_HTTP_HOST", "127.0.0.1"),
                port=int(os.environ.get("IBCS_HTTP_PORT", "8000")),
                workers=int(os.environ.get("IBCS_HTTP_WORKERS", "1")))


if __name__ == "__main__":  # pragma: no cover
    main()
