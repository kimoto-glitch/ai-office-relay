"""DB 엔진/세션/부팅 재시도.

Render 무료 PostgreSQL 은 콜드 스타트 때 연결이 곧바로 붙지 않는다.
`init_db()` 는 지수 백오프로 최대 N회 재시도해서 부팅 실패를 막는다.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Iterator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from .config import settings
from .models import Base

log = logging.getLogger("ai_office.db")

_engine: Optional[Engine] = None
_session_factory: Optional[sessionmaker] = None
_lock = threading.Lock()


def normalize_database_url(url: str) -> str:
    """`postgres://`, `postgresql://` 를 psycopg3 드라이버 URL 로 변환.

    Render 는 예전 형식(`postgres://...`)을 주기도 하고, SQLAlchemy 2.x 는
    `postgresql+psycopg://` 를 요구한다.
    """
    if not url:
        return "sqlite:///./local.db"
    url = url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def _build_engine(url: str) -> Engine:
    normalized = normalize_database_url(url)
    kwargs = {"pool_pre_ping": True, "future": True}
    if normalized.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in normalized:
            from sqlalchemy.pool import StaticPool

            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_recycle"] = 300           # 5분마다 커넥션 재활용 (무료 DB 유휴 끊김 대비)
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 5
        kwargs["connect_args"] = {"connect_timeout": 10}
    return create_engine(normalized, **kwargs)


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                _engine = _build_engine(settings.database_url)
    return _engine


def get_session_factory() -> sessionmaker:
    global _session_factory
    if _session_factory is None:
        with _lock:
            if _session_factory is None:
                _session_factory = sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)
    return _session_factory


def get_db() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def reset_engine(url: Optional[str] = None) -> None:
    """테스트/재설정용. 엔진을 새로 만든다."""
    global _engine, _session_factory
    with _lock:
        if _engine is not None:
            try:
                _engine.dispose()
            except Exception:  # pragma: no cover
                pass
        _engine = None
        _session_factory = None
    if url:
        _engine = _build_engine(url)


def init_db(retries: Optional[int] = None, base_delay: Optional[float] = None) -> None:
    """테이블 생성. 콜드 스타트 대비 지수 백오프 재시도."""
    attempts = settings.init_db_retries if retries is None else retries
    delay = settings.init_db_delay if base_delay is None else base_delay
    last_error: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            engine = get_engine()
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            Base.metadata.create_all(bind=engine)
            log.info("DB 준비 완료 (시도 %d회)", attempt)
            return
        except SQLAlchemyError as exc:  # 연결 실패/권한/콜드 스타트
            last_error = exc
            wait = min(delay * (2 ** (attempt - 1)), settings.init_db_max_delay)
            log.warning("DB 연결 실패 (%d/%d): %s — %.1fs 후 재시도", attempt, attempts, exc.__class__.__name__, wait)
            if attempt < attempts:
                time.sleep(wait)
    log.error("DB 초기화 실패: %s", last_error)
    raise RuntimeError(f"DB 초기화 실패: {last_error}")


def check_db() -> bool:
    """실제 쿼리로 DB 상태 확인."""
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # pragma: no cover - 장애 상황
        log.warning("DB 헬스체크 실패: %s", exc)
        return False
