"""Configuration for RoleScout loaded from environment variables / ``.env``."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")


class Settings:
    def __init__(self) -> None:
        self.gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "").strip()
        self.gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-flash-latest").strip()
        self.gemini_embedding_model: str = os.environ.get(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip()
        self.embedding_dim: int = int(os.environ.get("EMBEDDING_DIM", "768"))
        default_sqlite = f"sqlite:///{(BASE_DIR / 'rolescout.db').as_posix()}"
        raw_db = os.environ.get("DATABASE_URL", default_sqlite).strip() or default_sqlite
        if raw_db.startswith("postgres://"):
            raw_db = "postgresql+psycopg://" + raw_db[len("postgres://") :]
        elif raw_db.startswith("postgresql://"):
            raw_db = "postgresql+psycopg://" + raw_db[len("postgresql://") :]
        self.database_url: str = raw_db
        self.allowed_origins: list[str] = [
            o.strip()
            for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
            if o.strip()
        ]
        self.evals_dir: Path = BASE_DIR.parent / "evals"
        self.seed_jobs_path: Path = BASE_DIR / "data" / "seed_jobs.json"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
