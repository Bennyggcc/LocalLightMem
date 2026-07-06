import os
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, Literal
from lightmem.configs.memory_manager.base import MemoryManagerConfig
from lightmem.configs.text_embedder.base import TextEmbedderConfig
from lightmem.configs.multimodal_embedder.base import MMEmbedderConfig
from lightmem.configs.retriever.contextretriever.base import ContextRetrieverConfig
from lightmem.configs.retriever.embeddingretriever.base import EmbeddingRetrieverConfig
from lightmem.configs.logging.base import LoggingConfig

lightmem_dir = ""


class NuExtractConfig(BaseModel):
    model_name: str = Field(
        default="numind/NuExtract-2.0-2B",
        description="HuggingFace model name or local path for NuExtract.",
    )
    max_facts: int = Field(
        default=12,
        description="Maximum facts extracted from one session.",
    )
    max_new_tokens: int = Field(
        default=768,
        description="Maximum generated tokens for one NuExtract call.",
    )
    use_examples: bool = Field(
        default=True,
        description="Whether to include compact few-shot examples.",
    )
    max_examples: int = Field(
        default=9,
        description="Maximum few-shot examples included in the prompt (matches test_SLM_summary_NuExtract defaults).",
    )
    device_map: str = Field(
        default="auto",
        description="Transformers device_map used when loading NuExtract.",
    )


class BaseMemoryConfigs(BaseModel):
    model_config = ConfigDict(extra="ignore")

    nuextract_config: NuExtractConfig = Field(
        default_factory=NuExtractConfig,
        description="NuExtract: session-level structured fact extraction loaded in LightMemory.",
    )
    messages_use: Optional[Literal["user_only", "assistant_only", "hybrid"]] = Field(
        default="user_only",
        description="NuExtract add_memory path always feeds user-only utterances regardless of this value. "
                    "Field kept for config compatibility / other tooling. Choices: "
                    "'user_only' | 'assistant_only' | 'hybrid'."
    )
    metadata_generate: Optional[bool] = Field(
        default=True,
        description="If True, extract metadata for optimized memory management and faster subsequent retrieval; if False, skip metadata generation."
    )
    text_summary: Optional[bool] = Field(
        default=True,
        description="When enabled, stores a summarized version in memory; otherwise only stores the original text unmodified."
    )
    memory_manager: MemoryManagerConfig = Field(
        description="Configuration for the memory management model, primarily used for metadata generation and text summarization",
        default_factory=MemoryManagerConfig
    )
    extract_threshold: float = Field(
        default=0.5,
    )
    index_strategy: Optional[Literal["embedding", "context", "hybrid"]] = Field(
        default=None,
        description="Indexing strategy to use. Choices: "
                "embedding|text|hybrid"
    )
    text_embedder: Optional[TextEmbedderConfig] = Field(
        description="Configuration for the text embedding model",
        default=None
    )
    multimodal_embedder: Optional[MMEmbedderConfig] = Field(
        description="Configuration for the image embedding model",
        default=None,
    )
    history_db_path: Optional[str] = Field(
        description="Path to the history database",
        default=os.path.join(lightmem_dir, "history.db"),
    )
    retrieve_strategy: Optional[Literal["context", "embedding", "hybrid"]] = Field(
        default="embedding",
        description="Retrieving strategy to use. Choices: "
                "embedding|context|hybrid"
    )
    context_retriever: Optional[ContextRetrieverConfig] = Field(
        description="Configuration for the context-based retriever (active only if retrieve_strategy is 'context' or 'hybrid')",
        default=None,
    )
    embedding_retriever: Optional[EmbeddingRetrieverConfig] = Field(
        description="Configuration for the embedding-based retriever (active only if retrieve_strategy is 'embedding' or 'hybrid')",
        default=None,
    )
    summary_retriever: Optional[EmbeddingRetrieverConfig] = Field(
        description="Configuration for the summary retriever (optional, for storing and retrieving memory summaries)",
        default=None,
    )
    update: Optional[Literal["online","offline"]] = Field(
        description="'online'=immediate during execution, 'offline'=scheduled updates",
        default="offline",
    )
    kv_cache: Optional[bool] = Field(
        default=False,
        description="If True, enable precompute KV cache; otherwise disable it."
    )
    kv_cache_path: Optional[str] = Field(
        description="Path to the KV cache base",
        default=os.path.join(lightmem_dir, "kv_cache.db"),
    )
    graph_mem: Optional[bool] = Field(
        default=False,
        description="If True, enable graph memory (GraphMem); otherwise disable it."
    )
    version: Optional[str] = Field(
        description="The version of the API",
        default="v1.1",
    )
    logging: Optional[LoggingConfig] = Field(
        default=None,
        description="Logging configuration for the LocalLightMem system."
    )
    extraction_mode: Optional[Literal["flat", "event"]] = Field(
        default="flat",
        description="Memory extraction mode:\n"
                    "- 'flat': Extract factual entries only (independent units)\n"
                    "- 'event': Extract event-level structure (factual + relational, temporally bound)"
    )

