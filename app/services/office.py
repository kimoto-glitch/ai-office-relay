"""비서실 공통 로직 — 멘션 라우팅, 메시지 적재, 500건 유지, 에이전트 등록."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Agent, Message
from . import claude

# Gemini 를 부르는 멘션 별칭 (화면 표시 이름은 '제메이', 옛 별칭은 하위 호환용으로 유지)
GEMINI_DISPLAY_NAME = "제메이"
GEMINI_ALIASES = {"gemini", "제메이", "제미나이", "제미니", "젬", "gem"}

# Claude 를 부르는 멘션 별칭 (화면 표시 이름은 '클로드')
CLAUDE_DISPLAY_NAME = "클로드"
CLAUDE_ALIASES = {"claude", "클로드", "클"}

# 내장(서버 직접 호출) AI 타겟 키
BUILTIN_TARGETS = ("gemini", "claude")

MENTION_RE = re.compile(r"@([0-9A-Za-z가-힣_.\-]+)")


def _norm(text: str) -> str:
    return re.sub(r"[\s_\-]+", "", (text or "").lower())


_GEMINI_KEYS = {_norm(alias) for alias in GEMINI_ALIASES}
_CLAUDE_KEYS = {_norm(alias) for alias in CLAUDE_ALIASES}


# --------------------------------------------------------------------------- #
# 에이전트
# --------------------------------------------------------------------------- #
def get_active_agents(db: Session) -> List[Agent]:
    return list(db.scalars(select(Agent).where(Agent.active.is_(True)).order_by(Agent.id.asc())).all())


def get_all_agents(db: Session) -> List[Agent]:
    return list(db.scalars(select(Agent).order_by(Agent.id.asc())).all())


def get_agent(db: Session, name: str) -> Optional[Agent]:
    return db.scalar(select(Agent).where(Agent.name == name))


def register_agent(db: Session, name: str, tags: Sequence[str] = (), display_name: Optional[str] = None,
                   capabilities: Optional[str] = None) -> Agent:
    """에이전트 등록/갱신. name 은 고유."""
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("에이전트 이름이 필요합니다.")
    agent = get_agent(db, clean_name)
    merged_tags: List[str] = []
    for tag in [clean_name, *tags]:
        tag = (tag or "").strip().lstrip("@")
        if tag and _norm(tag) not in {_norm(x) for x in merged_tags}:
            merged_tags.append(tag)
    if agent is None:
        agent = Agent(name=clean_name, tags=json.dumps(merged_tags, ensure_ascii=False))
        db.add(agent)
    else:
        existing = agent.tags_list()
        for tag in merged_tags:
            if _norm(tag) not in {_norm(x) for x in existing}:
                existing.append(tag)
        agent.tags = json.dumps(existing, ensure_ascii=False)
        agent.active = True
    if display_name:
        agent.display_name = display_name
    if capabilities:
        agent.capabilities = capabilities
    agent.last_seen = datetime.now(timezone.utc)
    db.commit()
    db.refresh(agent)
    return agent


def touch_agent(db: Session, name: Optional[str]) -> None:
    if not name:
        return
    agent = get_agent(db, name)
    if agent:
        agent.last_seen = datetime.now(timezone.utc)
        db.commit()


# --------------------------------------------------------------------------- #
# 멘션 라우팅
# --------------------------------------------------------------------------- #
def extract_mentions(text: str) -> List[str]:
    return [m.group(1) for m in MENTION_RE.finditer(text or "")]


def resolve_mention(token: str, agents: Sequence[Agent]) -> Optional[str]:
    """멘션 토큰 → 타겟 키('gemini'·'claude' 또는 에이전트 name)."""
    key = _norm(token.lstrip("@"))
    if not key:
        return None
    if key in _GEMINI_KEYS:
        return "gemini"
    if key in _CLAUDE_KEYS:
        return "claude"
    for agent in agents:
        candidates = [agent.name, agent.display_name or "", *agent.tags_list()]
        if any(_norm(c) == key for c in candidates if c):
            return agent.name
    return None


def resolve_targets(db: Session, text: str, explicit: Optional[Iterable[str]] = None) -> List[str]:
    """질문 하나를 누가 답할지 결정한다.

    - `@멘션` 이 있으면 그 대상만 (Gemini·Claude 포함)
    - 멘션이 없으면 연결된 AI 전부(Gemini + 설정된 Claude + 활성 에이전트)가 각각 1회씩
    """
    agents = get_active_agents(db)
    tokens: List[str] = list(explicit or []) + extract_mentions(text)
    targets: List[str] = []
    for token in tokens:
        resolved = resolve_mention(str(token), agents)
        if resolved and resolved not in targets:
            targets.append(resolved)
    if targets:
        return targets

    targets = ["gemini"]
    if claude.is_configured():
        targets.append("claude")
    for agent in agents:
        if agent.name not in targets:
            targets.append(agent.name)
    return targets


def default_agent_target(db: Session) -> Optional[str]:
    agents = get_active_agents(db)
    return agents[0].name if agents else None


# --------------------------------------------------------------------------- #
# 메시지 적재 / 500건 유지
# --------------------------------------------------------------------------- #
def add_message(
    db: Session,
    *,
    source: str,
    message: Optional[str] = None,
    reply: Optional[str] = None,
    status: str = "done",
    image_data: Optional[str] = None,
    parent_id: Optional[int] = None,
    meeting_id: Optional[str] = None,
    turn_index: Optional[int] = None,
    target: Optional[str] = None,
    mentions: Optional[Sequence[str]] = None,
    meta: Optional[Dict] = None,
    commit: bool = True,
) -> Message:
    row = Message(
        source=source,
        message=message,
        reply=reply,
        status=status,
        image_data=image_data,
        parent_id=parent_id,
        meeting_id=meeting_id,
        turn_index=turn_index,
        target=target,
        mentions=json.dumps(list(mentions), ensure_ascii=False) if mentions is not None else None,
        meta=json.dumps(meta, ensure_ascii=False) if meta else None,
    )
    db.add(row)
    if commit:
        db.commit()
        db.refresh(row)
        trim_messages(db)
    return row


def trim_messages(db: Session, keep: Optional[int] = None) -> int:
    """최근 N건(기본 500건)만 남기고 오래된 레코드 정리.

    대기 중(pending) 레코드는 후순위로 지운다 — 진행 중인 지시가 사라지지 않게.
    """
    keep = settings.max_messages if keep is None else keep
    total = db.scalar(select(func.count()).select_from(Message)) or 0
    if total <= keep:
        return 0

    cutoff_id = db.scalar(
        select(Message.id).order_by(Message.id.desc()).offset(keep - 1).limit(1)
    )
    deleted = 0
    if cutoff_id is not None:
        deleted += db.execute(
            delete(Message).where(Message.id < cutoff_id, Message.status != "pending")
        ).rowcount or 0

    total = db.scalar(select(func.count()).select_from(Message)) or 0
    if total > keep:
        excess = total - keep
        old_ids = list(db.scalars(select(Message.id).order_by(Message.id.asc()).limit(excess)).all())
        if old_ids:
            deleted += db.execute(delete(Message).where(Message.id.in_(old_ids))).rowcount or 0
    db.commit()
    return deleted


def count_messages(db: Session) -> int:
    return int(db.scalar(select(func.count()).select_from(Message)) or 0)


def recent_messages(
    db: Session,
    limit: int = 60,
    after_id: Optional[int] = None,
    before_id: Optional[int] = None,
    meeting_id: Optional[str] = None,
) -> List[Message]:
    stmt = select(Message)
    if after_id:
        stmt = stmt.where(Message.id > after_id).order_by(Message.id.asc())
    else:
        if before_id:
            stmt = stmt.where(Message.id < before_id)
        if meeting_id:
            stmt = stmt.where(Message.meeting_id == meeting_id)
        stmt = stmt.order_by(Message.id.desc()).limit(max(1, min(limit, 500)))
        return list(reversed(list(db.scalars(stmt).all())))
    stmt = stmt.limit(max(1, min(limit, 500)))
    return list(db.scalars(stmt).all())


def pending_requests(db: Session, agent_name: Optional[str] = None, limit: int = 20,
                     include_claimed: bool = False) -> List[Message]:
    """에이전트가 처리할 대기 항목(질문/멘션/결재된 실행 지시)."""
    stmt = select(Message).where(Message.status.in_(["pending", "approved"]))
    if agent_name:
        stmt = stmt.where(
            (Message.target.is_(None)) | (Message.target == agent_name)
        )
    stmt = stmt.order_by(Message.id.asc()).limit(max(1, min(limit, 200)))
    return list(db.scalars(stmt).all())


def speaker_label(source: Optional[str]) -> str:
    """화면·대화록에 쓰는 말한 주체 이름. Gemini 는 '제메이', Claude 는 '클로드'로 보여 준다."""
    if not source or source == "user":
        return settings.user_display_name
    if source == "gemini" or _norm(source) in _GEMINI_KEYS:
        return GEMINI_DISPLAY_NAME
    if source == "claude" or _norm(source) in _CLAUDE_KEYS:
        return CLAUDE_DISPLAY_NAME
    return source


def transcript_lines(db: Session, limit: int = 12, meeting_id: Optional[str] = None) -> List[str]:
    rows = recent_messages(db, limit=limit, meeting_id=meeting_id)
    lines: List[str] = []
    for row in rows:
        who = row.source or "user"
        label = settings.user_display_name if who == "user" else speaker_label(who)
        body = row.reply if row.reply else row.message
        if not body:
            continue
        lines.append(f"{label}: {body}")
    return lines
