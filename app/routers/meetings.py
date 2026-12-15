"""자동 회의 라우터 (웹 사용자용)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..auth import get_current_user
from ..db import get_db
from ..models import Meeting
from ..schemas import ALLOWED_MEETING_TURNS
from ..services import meetings as meeting_service

log = logging.getLogger("ai_office.routes.meetings")

router = APIRouter(prefix="/api/meetings", tags=["meetings"])


@router.get("")
def list_meetings(
    limit: int = Query(default=10, ge=1, le=50),
    advance: bool = False,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    rows = list(db.scalars(select(Meeting).order_by(Meeting.created_at.desc()).limit(limit)).all())
    payload = []
    for meeting in rows:
        if advance and meeting.status == "running":
            try:
                payload.append(meeting_service.advance_meeting(db, meeting, max_gemini_calls=1))
                continue
            except Exception as exc:
                log.warning("회의 진행 실패(%s): %s", meeting.id, exc)
        payload.append(meeting_service.meeting_status(db, meeting))
    return {"ok": True, "meetings": payload}


@router.post("", status_code=http_status.HTTP_201_CREATED)
def start_meeting(
    topic: str,
    turns: int = 4,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    if turns not in ALLOWED_MEETING_TURNS or turns == 0:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST, detail="turns 는 4, 6, 8 중 하나여야 합니다."
        )
    meeting = meeting_service.create_meeting(db, topic=topic, turns=turns)
    return {"ok": True, "meeting": meeting_service.advance_meeting(db, meeting, max_gemini_calls=1)}


@router.get("/{meeting_id}")
def get_meeting(
    meeting_id: str,
    advance: bool = False,
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    meeting = db.get(Meeting, meeting_id)
    if meeting is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="회의를 찾을 수 없습니다.")
    if advance and meeting.status == "running":
        return {"ok": True, "meeting": meeting_service.advance_meeting(db, meeting, max_gemini_calls=1)}
    return {"ok": True, "meeting": meeting_service.meeting_status(db, meeting)}


@router.post("/{meeting_id}/advance")
def advance(
    meeting_id: str,
    steps: int = Query(default=1, ge=1, le=3),
    db: Session = Depends(get_db),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    meeting = db.get(Meeting, meeting_id)
    if meeting is None:
        raise HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail="회의를 찾을 수 없습니다.")
    state: Optional[Dict[str, Any]] = None
    for _ in range(steps):
        state = meeting_service.advance_meeting(db, meeting, max_gemini_calls=1)
        if state.get("status") == "done":
            break
    return {"ok": True, "meeting": state or meeting_service.meeting_status(db, meeting)}
