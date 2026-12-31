"""模型与向量适配层导出。"""

from petro_alarm_agent.adapters.embeddings import (
    EmbeddingClient,
    OfflineLSAEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
    create_embedding_client,
)
from petro_alarm_agent.adapters.llm import (
    LLMClient,
    MockLLMClient,
    OfflineSchemaRouterLLM,
    OpenAICompatibleLLMClient,
    ToolDecision,
    create_llm_client,
)

# 兼容别名
OfflineSemanticEmbeddingClient = OfflineLSAEmbeddingClient

__all__ = [
    "EmbeddingClient",
    "LLMClient",
    "MockLLMClient",
    "OfflineLSAEmbeddingClient",
    "OfflineSchemaRouterLLM",
    "OfflineSemanticEmbeddingClient",
    "OpenAICompatibleEmbeddingClient",
    "OpenAICompatibleLLMClient",
    "ToolDecision",
    "create_embedding_client",
    "create_llm_client",
]
