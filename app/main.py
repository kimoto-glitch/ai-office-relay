"""AI 비서실 릴레이 서버 (FastAPI).

Render 무료 플랜 기준:
- 부팅 시 `init_db()` 가 지수 백오프로 DB 연결을 재시도
- `GET /health` 는 실제 `SELECT 1` 로 DB 를 확인한 뒤 응답
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Response, status as http_status
from fastapi.middleware.cors import CORSMiddleware

from . import db as db_module
from .config import settings
from .routers import agent as agent_router
from .routers import auth as auth_router
from .routers import meetings as meetings_router
from .routers import messages as messages_router
from .schemas import HealthResponse
from .services import claude, gemini

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ai_office")

VERSION = "1.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = settings.missing_critical()
    if missing:
        log.warning("환경변수 누락: %s — 로그인/에이전트 API 가 동작하지 않습니다.", ", ".join(missing))
    if not gemini.is_configured():
        log.warning("GEMINI_API_KEY 없음 — Gemini 응답 대신 에이전트 대기열로 넘어갑니다.")
    if not claude.is_configured():
        log.warning("ANTHROPIC_API_KEY 없음 — @클로드 호출에는 API 키 안내만 돌려줍니다.")
    try:
        db_module.init_db()
    except Exception as exc:  # 서버는 뜨고, /health 가 503 으로 알려준다
        log.error("DB 초기화 실패(서버는 계속 기동): %s", exc)
    yield


app = FastAPI(
    title="AI 비서실 Relay",
    version=VERSION,
    description="또또순이님 전용 AI 비서실 — 웹(Google 로그인) + AI 에이전트(X-API-Key) 릴레이 서버",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

app.include_router(auth_router.router)
app.include_router(messages_router.router)
app.include_router(meetings_router.router)
app.include_router(agent_router.router)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(response: Response) -> HealthResponse:
    db_ok = db_module.check_db()
    if not db_ok:
        response.status_code = http_status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(
        ok=db_ok,
        db="ok" if db_ok else "error",
        model=settings.gemini_model,
        claude_model=settings.anthropic_model,
        claude_configured=claude.is_configured(),
        version=VERSION,
    )


@app.get("/", tags=["system"])
def root() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "ai-office-relay",
        "version": VERSION,
        "office": settings.office_name,
        "docs": "/docs",
        "health": "/health",
    }
