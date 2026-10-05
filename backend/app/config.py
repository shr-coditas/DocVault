from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocVault"
    log_level: str = "INFO"
    log_json: bool = False

    database_url: str = "postgresql+asyncpg://docvault:docvault@localhost:5432/docvault"
    database_echo: bool = False

    jwt_secret: str = "dev-only-secret-not-for-production"
    access_token_ttl_minutes: int = 1440
    refresh_token_ttl_days: int = 7

    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "docvault"
    s3_secret_key: str = "docvault123"
    s3_bucket: str = "docvault"
    s3_region: str = "us-east-1"

    max_upload_size_bytes: int = 25 * 1024 * 1024  # 25 MiB

    allowed_upload_extensions: list[str] = [".pdf", ".txt", ".md", ".csv", ".docx"]

    cors_origins: list[str] = []

    # Values belong in .env; this class declares only their names and types.
    chunk_max_tokens: int
    embedding_model_name: str
    embedding_batch_size: int
    embedding_threads: int
    fastembed_cache_dir: str | None = None
    embedding_query_prefix: str

    index_batch_limit: int = 50

    search_default_limit: int = 10

    search_semantic_min_score: float | None = None

    search_iterative_scan: str = "strict_order"
    search_default_mode: str = "hybrid"
    search_candidate_limit: int = 40
    search_fusion_limit: int = 50
    search_rerank_limit: int = 20
    search_rrf_k: int = 60
    search_per_document_limit: int = 4
    reranker_model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    guardrail_max_query_chars: int = 2000
    guardrail_reject_hidden_characters: bool = True

    llm_provider: str  # = "google_genai"  # "groq"
    llm_model: str  # = "gemini-3.1-flash-lite"  # "llama-3.3-70b-versatile"

    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 10000
    llm_timeout_seconds: float = 30.0

    resolver_provider: str | None = None
    resolver_model: str | None = None
    resolver_timeout_seconds: float = 20.0
    resolver_history_max_turns: int = 6

    # -- agent ----------------------------------------------------------
    # The supervised graph. Off means the linear pipeline answers instead:
    # guardrail, classify, one search, one generation.
    agent_enabled: bool = True
    # Falls back to the answering model when unset. Kept separable because the
    # supervisor wants a fast model with reliable structured output, and the
    # answerer wants a good writer - not always the same choice.
    agent_model_provider: str | None = None
    agent_model: str | None = None
    agent_max_output_tokens: int = Field(default=1000, ge=128, le=4096)
    agent_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    # Guard, classify, detect_calendar_intent, rephrase, scope, and respond are
    # acyclic. This remains a defensive LangGraph backstop rather than a product
    # budget. Raised from 8 to 10 in Sub-slice 8A Item 2: the longest path
    # (guard, classify, detect_calendar_intent, rephrase, supervisor,
    # scope_gate, out_of_scope, respond) is now 8 super-steps, and a limit equal
    # to the longest legal path leaves no margin at all.
    agent_max_steps: int = Field(default=10, ge=8, le=16)
    agent_output_prompt_overlap_chars: int = Field(default=80, ge=40, le=500)
    agent_output_source_overlap_chars: int = Field(default=300, ge=100, le=2000)

    answer_max_sources: int
    groq_api_key: str | None = None

    google_studio_api_key: str | None = None
    document_summary_enabled: bool = False
    document_summary_source_chunks: int = Field(default=4, ge=1, le=12)
    document_summary_max_lines: int = Field(
        default=7,
        ge=1,
        le=20,
    )
    document_summary_max_chars: int = Field(default=4000, ge=500, le=10000)

    # Decides whether a turn is asking to write to the user's Google account
    # (Sub-slice 8A Item 2). Separable from the supervisor for the same reason
    # the supervisor is separable from the answerer: this one wants the
    # cheapest model that can answer a yes/no reliably, and it runs on every
    # document question. Both fall back to the agent model, then the answering
    # model, so an unconfigured deployment still works.
    calendar_intent_model_provider: str | None = None
    calendar_intent_model: str | None = None

    # -- Google integrations (Sub-slice 8A) -------------------------------
    # Per-user OAuth for Calendar/Tasks. All four are None in a deployment that
    # has not set the feature up; the routes answer 503 rather than 500 in that
    # case, so an unconfigured DocVault still boots and serves everything else.
    google_client_id: str | None = None
    google_client_secret: SecretStr | None = None
    # Must byte-for-byte match one of the redirect URIs registered on the OAuth
    # client in Google Cloud Console - Google compares the string, not the host.
    # A setting rather than a constant because the compose port (8080) and the
    # bare-uvicorn dev loop (8000) are different URIs.
    google_redirect_uri: str | None = None
    # Where the unauthenticated callback sends the browser once it is done. The
    # flag it appends says connected-or-why-not; tokens never travel here.
    google_oauth_success_redirect: str = "http://localhost:8501"
    # Fernet key (44-char urlsafe base64) encrypting refresh tokens and PKCE
    # verifiers at rest. Deliberately separate from jwt_secret: rotating a
    # signing secret should not silently destroy stored credentials, and the two
    # have different blast radii. Never derive one from the other.
    google_token_encryption_key: SecretStr | None = None
    # How long a consent round trip may take. Short because the state is minted
    # the instant before the browser leaves for Google.
    google_oauth_state_ttl_seconds: int = Field(default=600, ge=60, le=3600)

    # IANA zone the calendar-agent's create-event tool assumes when the user's
    # own phrasing does not name one. A single deployment-wide setting rather
    # than a per-user preference for now - see AGENTS.md Sub-slice 8A, "Open
    # questions".
    calendar_default_timezone: str = "UTC"
    # Off by default on purpose: Sub-slice 8A Item 3 builds the tool-calling
    # subgraph itself (bind_tools model, ToolNode, tools_condition), but the
    # human confirmation gate in front of any write is Item 4's job, not yet
    # implemented. Leaving this off means a connected Google account is never
    # write-accessed without that gate, even though the graph's routing already
    # exists - flip it on once Item 4 lands.
    calendar_write_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
