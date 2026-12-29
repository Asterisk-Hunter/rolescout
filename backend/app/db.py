"""SQLAlchemy 2.0 models supporting PostgreSQL (pgvector + tsvector) and SQLite fallback."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class JobPosting(Base):
    """Normalized job record with content hash for incremental re-embedding and tombstoning."""

    __tablename__ = "job_postings"
    __table_args__ = (
        Index("ix_job_postings_active_source", "is_active", "source"),
    )

    id: Mapped[str] = mapped_column(String(80), primary_key=True)
    external_id: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    company: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    location: Mapped[str] = mapped_column(String(160), nullable=False, default="Remote")
    remote: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    seniority: Mapped[str] = mapped_column(String(40), nullable=False, default="early-career", index=True)
    salary_min: Mapped[int | None] = mapped_column(Integer, nullable=True)
    salary_max: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str] = mapped_column(String(12), nullable=False, default="INR")
    skills: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    apply_url: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    embedding: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    embedding_model: Mapped[str] = mapped_column(String(80), nullable=False, default="local-hash-tfidf-768")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    posted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "external_id": self.external_id,
            "source": self.source,
            "title": self.title,
            "company": self.company,
            "location": self.location,
            "remote": self.remote,
            "seniority": self.seniority,
            "salary_min": self.salary_min,
            "salary_max": self.salary_max,
            "currency": self.currency,
            "skills": list(self.skills or []),
            "description": self.description,
            "apply_url": self.apply_url,
            "is_active": self.is_active,
            "posted_at": self.posted_at.isoformat() if self.posted_at else None,
            "embedding_model": self.embedding_model,
        }


class UserProfile(Base):
    """Persistent agent memory across turns and sessions."""

    __tablename__ = "user_profiles"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, default="Candidate")
    target_roles: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    skills: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    preferred_locations: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    remote_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    seniority: Mapped[str] = mapped_column(String(40), nullable=False, default="intern")
    resume_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    notes: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "name": self.name,
            "target_roles": list(self.target_roles or []),
            "skills": list(self.skills or []),
            "preferred_locations": list(self.preferred_locations or []),
            "remote_only": self.remote_only,
            "seniority": self.seniority,
            "resume_text": self.resume_text,
            "notes": list(self.notes or []),
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class UserFeedback(Base):
    """Explicit thumbs-up / thumbs-down signal used by the personalized reranker."""

    __tablename__ = "user_feedback"
    __table_args__ = (UniqueConstraint("user_id", "job_id", name="uq_user_job_feedback"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("user_profiles.user_id", ondelete="CASCADE"), nullable=False, index=True)
    job_id: Mapped[str] = mapped_column(ForeignKey("job_postings.id", ondelete="CASCADE"), nullable=False, index=True)
    signal: Mapped[int] = mapped_column(Integer, nullable=False)  # +1 like, -1 dislike
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class ChatMessage(Base):
    """Conversation memory log including tool-call traces for transparency."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("user_profiles.user_id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    structured_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class SyncRun(Base):
    """Audit log of every incremental index sync pass."""

    __tablename__ = "sync_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    inserted: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_unchanged: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tombstoned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str] = mapped_column(String(80), nullable=False, default="")
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class Database:
    """Portable engine/session factory supporting Postgres + pgvector/FTS and SQLite."""

    def __init__(self, database_url: str, *, embedding_dim: int = 768) -> None:
        self.url = database_url
        self.is_postgres = database_url.startswith("postgresql")
        self.embedding_dim = embedding_dim
        kwargs: dict[str, Any] = {"future": True, "pool_pre_ping": True}
        if database_url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in database_url:
                kwargs["poolclass"] = StaticPool
        self.engine = create_engine(database_url, **kwargs)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, autoflush=False)

    def init_schema(self) -> None:
        if self.is_postgres:
            with self.engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(self.engine)
        if self.is_postgres:
            # Add pgvector column + generated tsvector GIN index for native hybrid search.
            with self.engine.begin() as conn:
                conn.execute(
                    text(
                        f"ALTER TABLE job_postings ADD COLUMN IF NOT EXISTS embedding_vec vector({self.embedding_dim})"
                    )
                )
                conn.execute(
                    text(
                        """
                        ALTER TABLE job_postings
                        ADD COLUMN IF NOT EXISTS search_tsv tsvector
                        GENERATED ALWAYS AS (
                            to_tsvector('english',
                                coalesce(title, '') || ' ' ||
                                coalesce(company, '') || ' ' ||
                                coalesce(location, '') || ' ' ||
                                coalesce(description, '')
                            )
                        ) STORED
                        """
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_job_postings_tsv ON job_postings USING GIN (search_tsv)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_job_postings_vec ON job_postings USING hnsw (embedding_vec vector_cosine_ops)"
                    )
                )

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def dispose(self) -> None:
        self.engine.dispose()
