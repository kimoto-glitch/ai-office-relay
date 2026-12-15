"""ORM 모델.

- messages : 비서실 대화 로그 (사용자/AI/에이전트 모두 한 테이블, 최근 500건 유지)
- agents   : 연결된 AI 에이전트(@멘션 태그 포함)
- meetings : 자동 회의(4/6/8턴) 진행 상태
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: Optional[datetime]) -> Optional[str]:
    """SQLite 는 tz 정보를 잃어버리므로 UTC 로 되돌려 ISO 문자열을 만든다."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


class Base(DeclarativeBase):
    pass


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 말한 주체: user / gemini / 에이전트 이름 / system
    source: Mapped[str] = mapped_column(String(60), nullable=False, default="user", index=True)
    # 사용자가 한 말(원문) 또는 에이전트에게 던진 지시문
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # AI/에이전트의 답변
    reply: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # pending(에이전트 답변 대기) / done / draft(초안 보고) / approved(결재 완료·실행) / running / error
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="done", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=func.now(), index=True
    )
    image_data: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    parent_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    meeting_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True, index=True)
    turn_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    target: Mapped[Optional[str]] = mapped_column(String(60), nullable=True, index=True)
    mentions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array
    meta: Mapped[Optional[str]] = mapped_column(Text, nullable=True)      # JSON object

    # --- helpers ---
    def mentions_list(self) -> list[str]:
        try:
            data = json.loads(self.mentions or "[]")
            return [str(x) for x in data] if isinstance(data, list) else []
        except Exception:
            return []

    def meta_dict(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.meta or "{}")
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "message": self.message,
            "reply": self.reply,
            "status": self.status,
            "created_at": iso(self.created_at),
            "image_data": self.image_data,
            "parent_id": self.parent_id,
            "meeting_id": self.meeting_id,
            "turn_index": self.turn_index,
            "target": self.target,
            "mentions": self.mentions_list(),
            "meta": self.meta_dict(),
        }


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(60), nullable=False, unique=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    tags: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array: @멘션 이름들
    capabilities: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_seen: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=func.now()
    )

    def tags_list(self) -> list[str]:
        try:
            data = json.loads(self.tags or "[]")
            return [str(x) for x in data] if isinstance(data, list) else []
        except Exception:
            return []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "display_name": self.display_name,
            "tags": self.tags_list(),
            "capabilities": self.capabilities,
            "active": self.active,
            "last_seen": iso(self.last_seen),
        }


class Meeting(Base):
    __tablename__ = "meetings"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    topic: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    turns: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")  # running / done
    parent_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # 시작한 사용자 메시지
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "topic": self.topic,
            "turns": self.turns,
            "status": self.status,
            "parent_id": self.parent_id,
            "created_at": iso(self.created_at),
        }
