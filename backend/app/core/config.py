import os
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    PROJECT_NAME: str = "YouTube RAG Q&A Bot API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Groq LLM & Qdrant Vector DB Settings
    GROQ_API_KEY: Optional[str] = None
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_COLLECTION_NAME: str = "youtube-qa-bot"

    # Web Evidence Search APIs for Fact Checking
    GOOGLE_SEARCH_API_KEY: Optional[str] = None
    GOOGLE_SEARCH_ENGINE_ID: Optional[str] = None
    SERPAPI_KEY: Optional[str] = None

    # LangSmith Observability
    LANGCHAIN_API_KEY: Optional[str] = None
    LANGCHAIN_PROJECT: str = "youtube-qa-bot"
    LANGCHAIN_TRACING_V2: str = "false"

    # Server & Service Host Settings
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000
    FASTAPI_API_PREFIX: str = "/api/v1"
    API_BASE_URL: str = "http://localhost:8000/api/v1"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
