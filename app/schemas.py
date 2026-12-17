"""요청/응답 스키마."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

ALLOWED_MEETING_TURNS = (0, 4, 6, 8)


class GoogleAuthRequest(BaseModel):
    credential: str = Field(..., description="Google Sign-In ID 토큰 (JWT)")


class TokenResponse(BaseModel):
    ok: bool = True
    token: str
    email: str
    expires_at: int
    expires_in: int
    session_days: int


class MessageCreate(BaseModel):
    message: str = ""
    image_data: Optional[str] = None
    mentions: Optional[List[str]] = None
    meeting_turns: int = 0
    cross_check: bool = False
    client_id: Optional[str] = None

    @field_validator("meeting_turns")
    @classmethod
    def _check_turns(cls, value: int) -> int:
        if value not in ALLOWED_MEETING_TURNS:
            raise ValueError("meeting_turns 는 0, 4, 6, 8 중 하나여야 합니다.")
        return value

    @field_validator("message")
    @classmethod
    def _strip(cls, value: str) -> str:
        return (value or "").strip()


class StatusUpdate(BaseModel):
    status: str
    note: Optional[str] = None

    @field_validator("status")
    @classmethod
    def _allowed(cls, value: str) -> str:
        allowed = {"pending", "done", "draft", "approved", "running", "error", "archived"}
        if value not in allowed:
            raise ValueError(f"status 는 {sorted(allowed)} 중 하나여야 합니다.")
        return value


class AgentReply(BaseModel):
    message_id: int
    reply: str
    status: str = "done"
    source: Optional[str] = None
    agent: Optional[str] = None
    image_data: Optional[str] = None
    meta: Optional[Dict[str, Any]] = None

    @field_validator("status")
    @classmethod
    def _allowed(cls, value: str) -> str:
        allowed = {"done", "draft", "error", "running", "approved"}
        if value not in allowed:
            raise ValueError(f"status 는 {sorted(allowed)} 중 하나여야 합니다.")
        return value

    @field_validator("reply")
    @classmethod
    def _not_empty(cls, value: str) -> str:
        if not (value or "").strip():
            raise ValueError("reply 가 비어 있습니다.")
        return value.strip()


class AgentRegister(BaseModel):
    name: str
    display_name: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    capabilities: Optional[str] = None


class HealthResponse(BaseModel):
    ok: bool
    db: str
    model: Optional[str] = None
    claude_model: Optional[str] = None
    claude_configured: bool = False
    version: Optional[str] = None
