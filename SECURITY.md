# Security

ibcs-plotly decides how much of a dataset an AI assistant may see. Anything that reveals more than the
chosen exposure tier is a security problem, and so is reading files outside the data directory, writing to
a database, or getting past the sign-in of the HTTP server.

## Reporting a problem

Please do not describe the problem in a public issue.

1. Open the [Security tab](https://github.com/Zain-ul-Abdin45/ibcs-plotly/security) and choose
   **Report a vulnerability**.
2. If that button is missing, open an issue that only says you want to report a security problem. Leave out
   the details; you will be told where to send them.

Include the version, the exposure tier and the smallest example that shows the problem. Use made-up data,
never real personal data.

## Supported versions

Fixes go into the newest release only. Versions before 0.4.1 have a known leak in the MCP and HTTP servers:
chart requests could reveal values above the allowed tier. Please upgrade.

## Known limits

- Finding personal data by column name and value is a best effort, and column names are English only. List
  other sensitive columns in `IBCS_MCP_PII_COLUMNS`.
- All tokens of the HTTP server have equal access, and it speaks plain HTTP: put TLS in front of it.
- Over ODBC the driver may ignore the read-only request. Use a database account that cannot write.
