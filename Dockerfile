FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[mcp]" pyarrow openpyxl \
    && useradd --system --uid 10001 ibcs \
    && mkdir /data /charts && chown ibcs /charts
USER ibcs
ENV IBCS_MCP_DATA_DIR=/data IBCS_MCP_OUTPUT_DIR=/charts IBCS_HTTP_HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s CMD ["python", "-c", \
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=2)"]
CMD ["ibcs-plotly-http"]
