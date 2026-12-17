"""비서실 대화 라우터 (웹 사용자용)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status

from ..auth import get_current_user
from ..config import settings
from ..db import get_db
from ..models import Meeting, Message
from ..schemas import MessageCreate, StatusUpdate
from ..services import claude, gemini, meetings as meeting_service, office

log = logging.getLogger("ai_office.routes.messages")

router = APIRouter(prefix="/api", tags=["messages"])


def _builtin_payload() -> List[Dict[str, Any]]:
    """내장 AI(제메이·클로드) 목록 — 웹 UI 칩·발화자 표시용."""
    return [
        {
            "name": "gemini",
            "display_name": office.GEMINI_DISPLAY_NAME,
            "aliases": sorted(office.GEMINI_ALIASES),
            "active": gemini.is_configured(),
        },
        {
            "name": "claude",
            "display_name": office.CLAUDE_DISPLAY_NAME,
            "aliases": sorted(office.CLAUDE_ALIASES),
            "active": claude.is_configured(),
        },
    ]


def _builtin_reply(
    db: Session,
    *,
    target: str,
    text: str,
    image_data: Optional[str],
    transcript: List[str],
    parent_id: int,
    targets: List[str],
) -> Message:
    """내장 AI(제메이·클로드) 즉답 1건을 대화록에 남긴다."""
    if target == "gemini":
        reply_text = gemini.generate(text, image_data=image_data, transcript=transcript)
        if reply_text:
            return office.add_message(
                db,
                source="gemini",
                reply=reply_text,
                status="done",
                parent_id=parent_id,
                meta={"kind": "answer", "mentions": targets},
            )
        return office.add_message(
            db,
            source="gemini",
            status="error",
            parent_id=parent_id,
            meta={"kind": "answer", "error": "gemini_unavailable", "mentions": targets},
        )

    # --- Claude ---
    if not claude.is_configured():
        return office.add_message(
            db,
            source="claude",
            reply=claude.NOT_CONFIGURED_MESSAGE,
            status="done",
            parent_id=parent_id,
            meta={"kind": "answer", "mentions": targets, "notice": "claude_not_configured"},
        )
    reply_text = claude.generate(text, image_data=image_data, transcript=transcript)
    if reply_text:
        return office.add_message(
            db,
            source="claude",
            reply=reply_text,
            status="done",
            parent_id=parent_id,
            meta={"kind": "answer", "mentions": targets},
        )
    return office.add_message(
        db,
        source="claude",
        status="error",
        parent_id=parent_id,
        meta={"kind": "answer", "error": "claude_unavailable", "mentions": targets},
    )


def _pending_summary(db: Session) -> Dict[str, int]:
    rows = db.execute(
        select(Message.status, func.count()).group_by(Message.status)
    ).all()
    summary = {str(status): int(count) for status, count in rows}
    return summary


@router.get("/messages")
def list_messages(
    limit: int = Query(default=80, ge=1, le=500),
    after_id: Optional[int] = Query(default=None, ge=0),
    before_id: Optional[int] = Query(default=None, ge=0),
    meeting_id: Optional[str] = None,
    advance: bool = True,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    # 진행 중인 회의를 요청당 한 칸씩 진행(폴링이 곧 회의 진행)
    if advance:
        running = db.scalars(
            select(Meeting).where(Meeting.status == "running").order_by(Meeting.created_at.asc())
        ).all()
        for meeting in running:
            try:
                meeting_service.advance_meeting(db, meeting, max_gemini_calls=1)
            except Exception as exc:  # 회의 진행 실패가 조회를 막지 않게
                log.warning("회의 진행 실패(%s): %s", meeting.id, exc)
            break  # 한 요청에서는 회의 하나만

    rows = office.recent_messages(db, limit=limit, after_id=after_id, before_id=before_id, meeting_id=meeting_id)
    meetings_payload = meeting_service.active_meetings(db)
    return {
        "ok": True,
        "messages": [row.to_dict() for row in rows],
        "meetings": meetings_payload,
        "agents": [agent.to_dict() for agent in office.get_all_agents(db)],
        "status_counts": _pending_summary(db),
        "total": office.count_messages(db),
        "server_time": datetime.now(timezone.utc).isoformat(),
        "model": gemini.settings.gemini_model,
        "claude_model": settings.anthropic_model,
        "claude_configured": claude.is_configured(),
        "assistants": _builtin_payload(),
    }


@router.post("/messages", status_code=http_status.HTTP_201_CREATED)
def create_message(
    payload: MessageCreate,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    text = (payload.message or "").strip()
    if not text and not payload.image_data:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="메시지나 사진이 필요합니다.")

    user_row = office.add_message(
        db,
        source="user",
        message=text or "(사진)",
        status="done",
        image_data=payload.image_data,
        mentions=payload.mentions,
    )

    result: Dict[str, Any] = {
        "ok": True,
        "message": user_row.to_dict(),
        "targets": [],
        "replies": [],
        "pending": [],
        "meeting": None,
    }

    # --- 자동 회의 ---
    if payload.meeting_turns:
        meeting = meeting_service.create_meeting(
            db, topic=text or "(사진)", turns=payload.meeting_turns, parent_id=user_row.id
        )
        state = meeting_service.advance_meeting(db, meeting, max_gemini_calls=1)
        result["meeting"] = state
        result["targets"] = [row["source"] for row in state.get("messages", [])]
        return result

    # --- 일반 질문 라우팅 ---
    targets = office.resolve_targets(db, text, payload.mentions)
    result["targets"] = targets
    transcript = office.transcript_lines(db, limit=6)

    if "gemini" in targets or "claude" in targets:
        for target in targets:
            if target not in office.BUILTIN_TARGETS:
                continue
            row = _builtin_reply(
                db,
                target=target,
                text=text or "첨부한 사진 봐줘.",
                image_data=payload.image_data,
                transcript=transcript,
                parent_id=user_row.id,
                targets=targets,
            )
            result["replies"].append(row.to_dict())

    agent_targets = [target for target in targets if target not in office.BUILTIN_TARGETS]
    for target in agent_targets:
        row = office.add_message(
            db,
            source=target,
            message=text or "(사진을 보고 판단해 주세요)",
            status="pending",
            image_data=payload.image_data,
            parent_id=user_row.id,
            target=target,
            meta={"kind": "question", "mentions": targets},
        )
        result["pending"].append(row.to_dict())

    # 교차검증: 연결된 AI들이 서로의 답을 한 번씩 검토
    if payload.cross_check:
        reviewers = agent_targets or [agent.name for agent in office.get_active_agents(db)]
        for target in reviewers:
            row = office.add_message(
                db,
                source=target,
                message=(
                    f"교차검증 요청 — 원래 질문: {text}\n"
                    "다른 AI의 답변과 비교해서 동의/보완/반대를 구분해 짧게 남겨 주세요."
                ),
                status="pending",
                parent_id=user_row.id,
                target=target,
                meta={"kind": "cross_check", "mentions": targets},
            )
            result["pending"].append(row.to_dict())

    return result


@router.get("/messages/{message_id}")
def get_message(
    message_id: int,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    row = db.get(Message, message_id)
    if row is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="메시지를 찾을 수 없습니다.")
    payload: Dict[str, Any] = {"ok": True, "message": row.to_dict()}
    if row.meeting_id:
        meeting = db.get(Meeting, row.meeting_id)
        if meeting:
            payload["meeting"] = meeting_service.meeting_status(db, meeting)
    return payload


@router.patch("/messages/{message_id}/status")
def update_status(
    message_id: int,
    payload: StatusUpdate,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """결재 흐름: 초안(draft) → 사용자가 'ㅇㅋ' → approved(실행 대기) → 에이전트가 집어감."""
    row = db.get(Message, message_id)
    if row is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="메시지를 찾을 수 없습니다.")

    previous = row.status
    row.status = payload.status
    meta = row.meta_dict()
    meta.setdefault("status_history", []).append(
        {
            "from": previous,
            "to": payload.status,
            "by": "user",
            "at": datetime.now(timezone.utc).isoformat(),
            "note": payload.note,
        }
    )
    row.meta = json.dumps(meta, ensure_ascii=False)
    db.commit()
    db.refresh(row)
    return {"ok": True, "message": row.to_dict(), "previous": previous}


@router.get("/agents")
def list_agents(
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    agents: List[Dict[str, Any]] = [agent.to_dict() for agent in office.get_all_agents(db)]
    builtins = {item["name"]: item for item in _builtin_payload()}
    return {
        "ok": True,
        "agents": agents,
        "gemini": builtins["gemini"],
        "claude": builtins["claude"],
    }
