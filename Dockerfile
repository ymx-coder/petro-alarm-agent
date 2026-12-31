FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=8 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=2 \
    DATA_DIR=/app/data \
    OFFLINE_DB_PATH=/app/data/petro_alarm.sqlite3 \
    SESSION_DB_PATH=/app/data/sessions.sqlite3 \
    PROMPTS_DIR=/app/prompts

WORKDIR /app

RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

COPY requirements.txt pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements.txt || python -m pip install -r requirements.txt

# 可选 local_bge 依赖（91）：默认不装以保持镜像精简；启用时
# docker compose build --build-arg INSTALL_BGE=true（或在 .env 设 INSTALL_BGE=true）。
ARG INSTALL_BGE=false
RUN --mount=type=cache,target=/root/.cache/pip \
    if [ "$INSTALL_BGE" = "true" ]; then \
      python -m pip install "sentence-transformers>=3.0.0,<6.0"; \
    fi

# 启动守卫（82/91）：回环模型地址、local_bge 缺权重/缺依赖时明确报错退出，
# 不静默降级为离线模式。compose 的 api/seed command 先执行 petro-guard。
RUN cat > /usr/local/bin/petro-guard <<'GUARD_EOF'
#!/bin/sh
if [ "$LLM_MODE" = "openai" ]; then
  case "$LLM_BASE_URL" in
    *127.0.0.1*|*localhost*)
      echo "ERROR: LLM_BASE_URL=$LLM_BASE_URL 指向容器回环地址（容器自身），宿主机 vLLM/Qwen3 请改用 http://host.docker.internal:8000/v1" >&2
      exit 78 ;;
  esac
fi
if [ "$EMBEDDING_MODE" = "openai" ]; then
  case "$EMBEDDING_BASE_URL" in
    *127.0.0.1*|*localhost*)
      echo "ERROR: EMBEDDING_BASE_URL=$EMBEDDING_BASE_URL 指向容器回环地址，宿主机服务请改用 host.docker.internal" >&2
      exit 78 ;;
  esac
fi
if [ "$EMBEDDING_MODE" = "local_bge" ]; then
  if [ ! -f "$EMBEDDING_MODEL_PATH/config.json" ]; then
    echo "ERROR: EMBEDDING_MODE=local_bge 但 $EMBEDDING_MODEL_PATH 下无 config.json；请用 BGE_MODEL_HOST_PATH 挂载宿主机权重目录，或改 EMBEDDING_MODE=offline" >&2
    exit 78
  fi
  if ! python -c "import sentence_transformers" 2>/dev/null; then
    echo "ERROR: EMBEDDING_MODE=local_bge 但镜像未装 sentence-transformers；请以 INSTALL_BGE=true 重新构建，或改 EMBEDDING_MODE=offline" >&2
    exit 78
  fi
fi
exit 0
GUARD_EOF
RUN chmod +x /usr/local/bin/petro-guard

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
