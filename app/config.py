"""환경변수 설정.

모든 비밀값은 환경변수에서만 읽는다. 코드에 절대 하드코딩하지 않는다.
`.env` 파일이 있으면 python-dotenv 로 로드한다(Render 에서는 Environment Variables 사용).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List

try:  # .env 는 로컬 개발용. 없으면 조용히 넘어간다.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv 미설치 환경
    pass


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_list(name: str, default: str = "") -> List[str]:
    raw = _env(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # --- 필수 ---
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///./local.db"))
    google_client_id: str = field(default_factory=lambda: _env("GOOGLE_CLIENT_ID"))
    allowed_email: str = field(default_factory=lambda: _env("ALLOWED_EMAIL").lower())
    session_secret: str = field(default_factory=lambda: _env("SESSION_SECRET"))
    relay_shared_key: str = field(default_factory=lambda: _env("RELAY_SHARED_KEY"))

    # --- Gemini ---
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    gemini_fallback_models: List[str] = field(
        default_factory=lambda: _env_list("GEMINI_FALLBACK_MODELS", "gemini-2.5-flash")
    )
    gemini_timeout: float = field(default_factory=lambda: _env_float("GEMINI_TIMEOUT", 25.0))

    # --- Claude (Anthropic) ---
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY"))
    anthropic_model: str = field(default_factory=lambda: _env("ANTHROPIC_MODEL", "claude-sonnet-5-5"))
    anthropic_fallback_models: List[str] = field(
        default_factory=lambda: _env_list("ANTHROPIC_FALLBACK_MODELS", "claude-sonnet-4-6,claude-haiku-5-5")
    )
    anthropic_max_tokens: int = field(default_factory=lambda: _env_int("ANTHROPIC_MAX_TOKENS", 1200))
    anthropic_timeout: float = field(default_factory=lambda: _env_float("ANTHROPIC_TIMEOUT", 30.0))

    # --- CORS ---
    cors_origins: List[str] = field(
        default_factory=lambda: _env_list(
            "CORS_ORIGINS",
            "https://kimmiso.github.io,http://localhost:8000,http://127.0.0.1:8000",
        )
    )

    # --- 운영 파라미터 ---
    session_days: int = field(default_factory=lambda: _env_int("SESSION_DAYS", 30))
    max_messages: int = field(default_factory=lambda: _env_int("MAX_MESSAGES", 500))
    cookie_name: str = field(default_factory=lambda: _env("SESSION_COOKIE_NAME", "ai_office_session"))
    init_db_retries: int = field(default_factory=lambda: _env_int("INIT_DB_RETRIES", 10))
    init_db_delay: float = field(default_factory=lambda: _env_float("INIT_DB_DELAY", 2.0))
    init_db_max_delay: float = field(default_factory=lambda: _env_float("INIT_DB_MAX_DELAY", 20.0))
    # 서버가 스스로를 소개할 때 쓰는 이름
    office_name: str = field(default_factory=lambda: _env("OFFICE_NAME", "AI 비서실"))
    user_display_name: str = field(default_factory=lambda: _env("USER_DISPLAY_NAME", "방장님"))

    def missing_critical(self) -> List[str]:
        """배포에 반드시 필요한 값 중 비어 있는 것들."""
        required = {
            "GOOGLE_CLIENT_ID": self.google_client_id,
            "ALLOWED_EMAIL": self.allowed_email,
            "SESSION_SECRET": self.session_secret,
            "RELAY_SHARED_KEY": self.relay_shared_key,
        }
        return [key for key, value in required.items() if not value]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
