"""AI 에이전트 라우터 — `X-API-Key` 인증.

에이전트(피클-김미소, 클로드 등)가 하는 일:
1) `POST /api/agent/register` 로 이름/멘션 태그 등록
2) `GET /api/agent/messages` 로 대기 중인 질문·멘션·결재된 실행 지시 폴링
3) `POST /api/agent/reply` 로 답변/초안/결과 등록
4) `GET /api/agent/tasks` 로 결재 완료(approved) 지시만 따로 가져가기
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import unquote

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status as http_status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..auth import require_agent_key
from ..db import get_db
from ..models import Agent, Meeting, Message
from ..schemas import AgentRegister, AgentReply, StatusUpdate
from ..services import meetings as meeting_service, office

log = logging.getLogger("ai_office.routes.agent")

router = APIRouter(prefix="/api/agent", tags=["agent"], dependencies=[Depends(require_agent_key)])


def _agent_name(
    x_agent_name: Optional[str],
    fallback: Optional[str] = None,
    agent: Optional[str] = None,
) -> str:
    """에이전트 이름 결정.

    HTTP 헤더는 ASCII 만 실을 수 있어서, 한글 이름('피클-김미소')은
    `?agent=` 쿼리나 본문 `agent`/`source` 필드로 보내거나 `X-Agent-Name` 에
    URL 인코딩(`%ED%94%BC...`)해서 보낸다.
    """
    for candidate in (agent, x_agent_name, fallback):
        if candidate and str(candidate).strip():
            return unquote(str(candidate)).strip()
    return "agent"


@router.post("/register")
def register(
    payload: AgentRegister,
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    try:
        agent = office.register_agent(
            db,
            name=payload.name or _agent_name(x_agent_name, agent=agent_name),
            tags=payload.tags,
            display_name=payload.display_name,
            capabilities=payload.capabilities,
        )
    except ValueError as exc:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return {"ok": True, "agent": agent.to_dict()}


@router.delete("/agents/{agent_name}")
def delete_agent(
    agent_name: str,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """에이전트 삭제 — 이름을 바꾸기 전에 등록돼 남은 옛 행 정리용.

    경로의 이름은 URL 인코딩해서 보낸다(`%EB%AE%A4%EC%A6%88-%EB%AF%B8%EC%86%8C`).
    """
    name = unquote(str(agent_name or "")).strip()
    if not name:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="에이전트 이름이 필요합니다.")
    agent = db.scalar(select(Agent).where(Agent.name == name))
    if agent is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="해당 에이전트를 찾을 수 없습니다.")
    db.delete(agent)
    db.commit()
    log.info("agent deleted: %s", name)
    return {"ok": True, "deleted": name}


@router.post("/heartbeat")
def heartbeat(
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    name = _agent_name(x_agent_name, agent=agent_name)
    office.touch_agent(db, name)
    pending = office.pending_requests(db, name, limit=200)
    return {
        "ok": True,
        "agent": name,
        "server_time": datetime.now(timezone.utc).isoformat(),
        "pending_count": len(pending),
    }


@router.get("/messages")
def agent_messages(
    status: str = Query(default="pending,approved", description="쉼표 구분 상태값"),
    limit: int = Query(default=20, ge=1, le=200),
    since_id: Optional[int] = Query(default=None, ge=0),
    meeting_id: Optional[str] = None,
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    name = _agent_name(x_agent_name, agent=agent_name)
    office.touch_agent(db, name)
    wanted = [value.strip() for value in status.split(",") if value.strip()] or ["pending"]

    stmt = select(Message).where(Message.status.in_(wanted))
    if name != "agent":  # 특정 에이전트가 이름을 밝히면 자기 것 + 공용 것만
        stmt = stmt.where((Message.target.is_(None)) | (Message.target == name))
    if since_id:
        stmt = stmt.where(Message.id > since_id)
    if meeting_id:
        stmt = stmt.where(Message.meeting_id == meeting_id)
    rows = list(db.scalars(stmt.order_by(Message.id.asc()).limit(limit)).all())

    return {
        "ok": True,
        "agent": name,
        "count": len(rows),
        "messages": [row.to_dict() for row in rows],
        "server_time": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/pending")
def agent_pending(
    limit: int = Query(default=20, ge=1, le=200),
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """대기 중인 질문/멘션 + 결재된 실행 지시 요약."""
    name = _agent_name(x_agent_name, agent=agent_name)
    office.touch_agent(db, name)
    questions = [
        row.to_dict()
        for row in office.pending_requests(db, name, limit=limit)
        if row.status == "pending" and row.meta_dict().get("kind") in (None, "question", "meeting_turn", "cross_check")
    ]
    tasks = [row.to_dict() for row in office.pending_requests(db, name, limit=limit) if row.status == "approved"]
    meetings_running = db.scalar(
        select(func.count()).select_from(Meeting).where(Meeting.status == "running")
    ) or 0
    return {
        "ok": True,
        "agent": name,
        "questions": questions,
        "tasks": tasks,
        "question_count": len(questions),
        "task_count": len(tasks),
        "running_meetings": int(meetings_running),
    }


@router.post("/reply")
def agent_reply(
    payload: AgentReply,
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    row = db.get(Message, payload.message_id)
    if row is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="해당 메시지를 찾을 수 없습니다.")
    if row.status in ("archived",):
        raise HTTPException(status_code=http_status.HTTP_409_CONFLICT, detail="보관된 항목에는 답할 수 없습니다.")

    name = _agent_name(x_agent_name, fallback=row.target or payload.source, agent=payload.agent)
    previous = row.status
    row.reply = payload.reply
    row.status = payload.status
    if payload.source:
        row.source = payload.source
    elif row.target:
        row.source = row.target
    if payload.image_data:
        row.image_data = payload.image_data

    meta = row.meta_dict()
    meta["answered_by"] = name
    meta["answered_at"] = datetime.now(timezone.utc).isoformat()
    meta.setdefault("status_history", []).append(
        {"from": previous, "to": payload.status, "by": name, "at": meta["answered_at"]}
    )
    if payload.meta:
        meta.update(payload.meta)
    row.meta = json.dumps(meta, ensure_ascii=False)
    db.commit()
    db.refresh(row)
    office.trim_messages(db)

    payload_out: Dict[str, Any] = {"ok": True, "message": row.to_dict()}
    if row.meeting_id:
        meeting = db.get(Meeting, row.meeting_id)
        if meeting:
            payload_out["meeting"] = meeting_service.meeting_status(db, meeting)
    return payload_out


@router.post("/messages/{message_id}/claim")
def claim(
    message_id: int,
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    row = db.get(Message, message_id)
    if row is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="해당 메시지를 찾을 수 없습니다.")
    name = _agent_name(x_agent_name, fallback=row.target, agent=agent_name)
    if row.status not in ("pending", "approved"):
        return {"ok": True, "message": row.to_dict(), "already": row.status}
    row.status = "running"
    meta = row.meta_dict()
    meta["claimed_by"] = name
    meta["claimed_at"] = datetime.now(timezone.utc).isoformat()
    row.meta = json.dumps(meta, ensure_ascii=False)
    db.commit()
    db.refresh(row)
    return {"ok": True, "message": row.to_dict()}


@router.post("/messages/{message_id}/status")
def set_status(
    message_id: int,
    payload: StatusUpdate,
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    row = db.get(Message, message_id)
    if row is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="해당 메시지를 찾을 수 없습니다.")
    previous = row.status
    row.status = payload.status
    meta = row.meta_dict()
    meta.setdefault("status_history", []).append(
        {
            "from": previous,
            "to": payload.status,
            "by": _agent_name(x_agent_name, agent=agent_name),
            "at": datetime.now(timezone.utc).isoformat(),
            "note": payload.note,
        }
    )
    row.meta = json.dumps(meta, ensure_ascii=False)
    db.commit()
    db.refresh(row)
    return {"ok": True, "message": row.to_dict(), "previous": previous}


@router.get("/tasks")
def approved_tasks(
    limit: int = Query(default=20, ge=1, le=200),
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """사용자가 승인(ㅇㅋ)한 실행 지시만."""
    name = _agent_name(x_agent_name, agent=agent_name)
    stmt = select(Message).where(Message.status == "approved")
    if name != "agent":
        stmt = stmt.where((Message.target.is_(None)) | (Message.target == name))
    rows = list(db.scalars(stmt.order_by(Message.id.asc()).limit(limit)).all())
    return {"ok": True, "agent": name, "count": len(rows), "tasks": [row.to_dict() for row in rows]}


@router.post("/message", status_code=http_status.HTTP_201_CREATED)
def post_agent_message(
    payload: Dict[str, Any],
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """에이전트가 먼저 말을 거는 경우(보고/알림)."""
    text = str(payload.get("message") or payload.get("reply") or "").strip()
    if not text:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="message 가 비어 있습니다.")
    name = str(
        payload.get("source") or payload.get("agent") or _agent_name(x_agent_name)
    ).strip()
    row = office.add_message(
        db,
        source=name,
        reply=text,
        status=str(payload.get("status") or "done"),
        image_data=payload.get("image_data"),
        parent_id=payload.get("parent_id"),
        meeting_id=payload.get("meeting_id"),
        meta={"kind": "agent_note"},
    )
    return {"ok": True, "message": row.to_dict()}


@router.get("/state")
def agent_state(
    agent_name: Optional[str] = Query(default=None, alias="agent"),
    x_agent_name: Optional[str] = Header(default=None, alias="X-Agent-Name"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    name = _agent_name(x_agent_name, agent=agent_name)
    office.touch_agent(db, name)
    counts = {
        str(status): int(count)
        for status, count in db.execute(select(Message.status, func.count()).group_by(Message.status)).all()
    }
    agents: List[Dict[str, Any]] = [agent.to_dict() for agent in office.get_all_agents(db)]
    running = list(db.scalars(select(Meeting).where(Meeting.status == "running")).all())
    return {
        "ok": True,
        "agent": name,
        "status_counts": counts,
        "agents": agents,
        "running_meetings": [meeting.to_dict() for meeting in running],
        "total_messages": office.count_messages(db),
    }
