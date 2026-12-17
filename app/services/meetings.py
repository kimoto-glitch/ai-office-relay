"""자동 회의(4·6·8턴).

턴 순서: 제메이 → (에이전트·클로드) → 제메이 → … (에이전트·클로드가 없으면 전부 제메이)
에이전트 턴은 `pending` 으로 쌓이고, 에이전트가 답하면 다음 턴으로 넘어간다.
클로드(`ANTHROPIC_API_KEY` 설정 시)는 제메이처럼 서버가 직접 호출해 바로 발언한다.
프론트가 25초마다 폴링할 때마다 회의가 한 칸씩 진행되므로, 한 요청이 오래 붙잡히지 않는다.
"""

from __future__ import annotations

import logging
import uuid
from typing import Dict, List, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..models import Agent, Meeting, Message
from . import claude, gemini
from .office import add_message, get_active_agents, speaker_label

log = logging.getLogger("ai_office.meetings")

MEETING_TURN_CHOICES = (4, 6, 8)


def create_meeting(db: Session, topic: str, turns: int, parent_id: Optional[int] = None) -> Meeting:
    if turns not in MEETING_TURN_CHOICES:
        raise ValueError("회의 턴 수는 4, 6, 8 중 하나여야 합니다.")
    meeting = Meeting(id=uuid.uuid4().hex, topic=topic, turns=turns, status="running", parent_id=parent_id)
    db.add(meeting)
    db.commit()
    db.refresh(meeting)
    return meeting


def speaker_order(turns: int, agents: Sequence[Agent], include_claude: bool = False) -> List[str]:
    """발언 순서. 짝수 턴은 제메이, 홀수 턴은 에이전트(없으면 클로드) 순회."""
    others = [agent.name for agent in agents]
    if include_claude and "claude" not in others:
        others.append("claude")
    if not others:
        return ["gemini"] * turns
    order: List[str] = []
    for index in range(turns):
        if index % 2 == 0:
            order.append("gemini")
        else:
            order.append(others[(index // 2) % len(others)])
    return order


def _meeting_rows(db: Session, meeting: Meeting) -> List[Message]:
    return list(
        db.scalars(
            select(Message)
            .where(Message.meeting_id == meeting.id)
            .order_by(Message.turn_index.asc(), Message.id.asc())
        ).all()
    )


def advance_meeting(db: Session, meeting: Meeting, max_gemini_calls: int = 1) -> Dict:
    """회의를 가능한 만큼 진행한다(내장 AI 호출은 요청당 max_gemini_calls 회까지)."""
    agents = get_active_agents(db)
    order = speaker_order(meeting.turns, agents, include_claude=claude.is_configured())
    builtin_calls = 0

    while meeting.status == "running":
        rows = _meeting_rows(db, meeting)
        done_turns = len([row for row in rows if row.turn_index is not None])
        if done_turns >= meeting.turns:
            meeting.status = "done"
            db.commit()
            break

        turn_no = done_turns + 1
        speaker = order[done_turns] if done_turns < len(order) else "gemini"

        if speaker in ("gemini", "claude"):
            if builtin_calls >= max_gemini_calls:
                break
            spoken = [
                f"{speaker_label(row.source)}: {row.reply}"
                for row in rows
                if row.reply and row.status not in ("error",)
            ]
            prompt = (
                f"[자동 회의 {turn_no}/{meeting.turns}턴] 주제: {meeting.topic}\n"
                f"비서실 회의입니다. 앞선 발언을 정리하고, 다음 결정에 필요한 핵심을 한 번만 말해 주세요."
            )
            instruction = (
                f"{settings.user_display_name}의 AI 비서실 자동 회의. "
                "군더더기 없이 회의 발언처럼 2~4문장."
            )
            if speaker == "gemini":
                text = gemini.generate(prompt, transcript=spoken[-6:], instruction=instruction)
                error_key = "gemini_unavailable"
            else:
                text = claude.generate(prompt, transcript=spoken[-6:], instruction=instruction)
                error_key = "claude_unavailable"
            if text:
                add_message(
                    db, source=speaker, reply=text, status="done",
                    meeting_id=meeting.id, turn_index=turn_no, parent_id=meeting.parent_id,
                    meta={"kind": "meeting_turn", "turn": turn_no, "turns": meeting.turns},
                )
            else:
                add_message(
                    db, source=speaker, reply=None, status="error",
                    meeting_id=meeting.id, turn_index=turn_no, parent_id=meeting.parent_id,
                    meta={"kind": "meeting_turn", "turn": turn_no, "turns": meeting.turns,
                          "error": error_key},
                )
            builtin_calls += 1
            continue

        # 에이전트 턴 — 이미 이 턴의 요청이 있으면 답을 기다린다.
        existing = next((row for row in rows if row.turn_index == turn_no), None)
        if existing is not None:
            break
        add_message(
            db,
            source=speaker,
            message=(
                f"[자동 회의 {turn_no}/{meeting.turns}턴] 주제: {meeting.topic}\n"
                "회의 발언을 한 번만 남겨 주세요. 앞선 의견에 동의/보완/반대를 구분해서."
            ),
            status="pending",
            meeting_id=meeting.id,
            turn_index=turn_no,
            target=speaker,
            parent_id=meeting.parent_id,
            meta={"kind": "meeting_turn", "turn": turn_no, "turns": meeting.turns},
        )
        break

    db.refresh(meeting)
    return meeting_status(db, meeting)


def meeting_status(db: Session, meeting: Meeting) -> Dict:
    rows = _meeting_rows(db, meeting)
    done_turns = len([row for row in rows if row.turn_index is not None])
    payload = meeting.to_dict()
    payload.update(
        {
            "done_turns": done_turns,
            "waiting_for": next((row.target for row in rows if row.status == "pending"), None),
            "messages": [row.to_dict() for row in rows],
        }
    )
    return payload


def active_meetings(db: Session, limit: int = 5) -> List[Dict]:
    meetings = list(
        db.scalars(
            select(Meeting).where(Meeting.status == "running").order_by(Meeting.created_at.desc()).limit(limit)
        ).all()
    )
    return [meeting_status(db, meeting) for meeting in meetings]
