FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=8 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=2

WORKDIR /app

RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

COPY requirements.txt pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements.txt || python -m pip install -r requirements.txt

# 构建时预取分词词典，API 冷启动不需要再访问模型站点。
ENV TIKTOKEN_CACHE_DIR=/app/tokenizer-cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

COPY src ./src
COPY prompts ./prompts
COPY schemas ./schemas
COPY scripts ./scripts
COPY sql ./sql
# 新卷只带仓库的公开参考文本与出处。样例台账由 seed 生成，旧卷保持不变。
COPY data/sops.json data/public_sops_sources.json ./data/

RUN mkdir -p /app/data /app/reports /app/tokenizer-cache && chown -R appuser:appgroup /app/data /app/reports /app/tokenizer-cache

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"

CMD ["uvicorn", "petro_alarm_agent.api.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8080"]
