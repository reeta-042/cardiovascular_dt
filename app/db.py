"""SQLAlchemy engine/session management for durable patient storage."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

Base = declarative_base()

_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker] = None
_database_url: Optional[str] = None


def _engine_kwargs(url: str) -> dict:
    kwargs = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool
    return kwargs


def configure(database_url: str) -> Engine:
    """Create (or reuse) the process-wide engine for `database_url`."""
    global _engine, _session_factory, _database_url
    if database_url.startswith("postgres://"):
        database_url = "postgresql+psycopg://" + database_url[len("postgres://"):]
    elif database_url.startswith("postgresql://"):
        database_url = "postgresql+psycopg://" + database_url[len("postgresql://"):]
    if _engine is not None and _database_url == database_url:
        return _engine
    if _engine is not None:
        _engine.dispose()
    _engine = create_engine(database_url, **_engine_kwargs(database_url))
    _session_factory = sessionmaker(
        bind=_engine, autoflush=False, expire_on_commit=False, future=True)
    _database_url = database_url
    return _engine


def get_engine() -> Engine:
    if _engine is None:
        raise RuntimeError("database is not configured")
    return _engine


def get_session_factory() -> sessionmaker:
    if _session_factory is None:
        raise RuntimeError("database is not configured")
    return _session_factory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Open one transaction: commit on success, roll back on failure."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def dispose() -> None:
    """Release the current engine; tests use this between database URLs."""
    global _engine, _session_factory, _database_url
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
    _database_url = None
