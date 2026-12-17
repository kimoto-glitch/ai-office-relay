"""AI 비서실 릴레이 서버 동작 검증.

실행: `cd ai-office/ai-office-relay && PYTHONPATH=. python -m pytest -q`
(SQLite 임시 DB + Gemini/Google 스텁으로 실제 네트워크 없이 검증)
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TMP_DB = Path(tempfile.mkdtemp(prefix="ai-office-test-")) / "test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TMP_DB}"
os.environ["GOOGLE_CLIENT_ID"] = "test-client-id.apps.googleusercontent.com"
os.environ["ALLOWED_EMAIL"] = "heretsk@gmail.com"
os.environ["SESSION_SECRET"] = "test-session-secret-for-pytest-only-0123456789"
os.environ["RELAY_SHARED_KEY"] = "test-relay-key-abc123"
os.environ["GEMINI_API_KEY"] = ""
os.environ["GEMINI_MODEL"] = "gemini-3.5-flash-lite"
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["ANTHROPIC_MODEL"] = "claude-sonnet-5-5"
os.environ["ANTHROPIC_FALLBACK_MODELS"] = "claude-sonnet-4-6,claude-haiku-5-5"
os.environ["CORS_ORIGINS"] = "https://kimmiso.github.io"

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import auth as auth_module  # noqa: E402
from app import db as db_module  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Agent, Base, Meeting, Message  # noqa: E402
from app.routers import auth as auth_router  # noqa: E402
from app.services import claude, gemini  # noqa: E402

AGENT_KEY_HEADERS = {"X-API-Key": "test-relay-key-abc123"}


# --------------------------------------------------------------------------- #
# 픽스처
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def fake_google(monkeypatch):
    def _verify(credential: str):
        if credential in ("bad", ""):
            raise HTTPException(status_code=401, detail="Google 토큰 검증에 실패했습니다.")
        email = "someone@else.com" if credential == "other" else "heretsk@gmail.com"
        return {
            "email": email,
            "sub": "google-sub-1",
            "aud": os.environ["GOOGLE_CLIENT_ID"],
            "exp": int(time.time()) + 600,
            "email_verified": "true",
        }

    monkeypatch.setattr(auth_router, "verify_google_credential", _verify)


@pytest.fixture(autouse=True)
def fake_gemini(monkeypatch):
    calls = {"count": 0, "images": []}

    def _generate(prompt, *, image_data=None, transcript=(), instruction=None):
        calls["count"] += 1
        calls["images"].append(bool(image_data))
        return f"[테스트 제메이 답변 #{calls['count']}] {prompt[:40]}"

    monkeypatch.setattr(gemini, "generate", _generate)
    return calls


@pytest.fixture()
def client():
    engine = db_module.get_engine()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with TestClient(app) as test_client:
        yield test_client


def login(client: TestClient) -> dict:
    resp = client.post("/api/auth/google", json={"credential": "good"})
    assert resp.status_code == 200, resp.text
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}


def register_agent(client: TestClient, name: str = "피클-김미소", tags=("미소", "pickle")) -> dict:
    resp = client.post(
        "/api/agent/register",
        headers=AGENT_KEY_HEADERS,
        json={"name": name, "display_name": name, "tags": list(tags), "capabilities": "비서"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["agent"]


# --------------------------------------------------------------------------- #
# 1. 헬스체크
# --------------------------------------------------------------------------- #
def test_health_reports_db(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["db"] == "ok"
    assert body["model"] == "gemini-3.5-flash-lite"


# --------------------------------------------------------------------------- #
# 2. 로그인 게이트 & 세션 토큰
# --------------------------------------------------------------------------- #
def test_login_allowed_email_gets_30_day_token(client):
    resp = client.post("/api/auth/google", json={"credential": "good"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["email"] == "heretsk@gmail.com"
    assert body["expires_in"] == 30 * 24 * 3600
    assert "ai_office_session" in resp.headers.get("set-cookie", "")
    cookie = resp.headers["set-cookie"].lower()
    assert "httponly" in cookie and "secure" in cookie and "samesite=none" in cookie

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {body['token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == "heretsk@gmail.com"


def test_login_other_email_is_rejected(client):
    resp = client.post("/api/auth/google", json={"credential": "other"})
    assert resp.status_code == 403

    resp = client.post("/api/auth/google", json={"credential": "bad"})
    assert resp.status_code == 401


def test_message_api_requires_session(client):
    assert client.get("/api/messages").status_code == 401
    assert client.post("/api/messages", json={"message": "hi"}).status_code == 401

    bad = {"Authorization": "Bearer not-a-real-token"}
    assert client.get("/api/messages", headers=bad).status_code == 401

    token = client.post("/api/auth/google", json={"credential": "good"}).json()["token"]
    tampered = token[:-3] + "abc"
    assert client.get("/api/messages", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401

    # X-Session-Token 헤더도 동작 (GitHub Pages 크로스도메인용)
    assert client.get("/api/messages", headers={"X-Session-Token": token}).status_code == 200


def test_expired_session_token_rejected(client):
    expired = auth_module.create_session_token("heretsk@gmail.com", days=-1)["token"]
    resp = client.get("/api/messages", headers={"Authorization": f"Bearer {expired}"})
    assert resp.status_code == 401
    assert "만료" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# 3. 에이전트 X-API-Key 인증
# --------------------------------------------------------------------------- #
def test_agent_api_key_required(client):
    assert client.get("/api/agent/messages").status_code == 401
    assert client.get("/api/agent/messages", headers={"X-API-Key": "wrong"}).status_code == 401

    ok = client.get("/api/agent/messages", headers=AGENT_KEY_HEADERS)
    assert ok.status_code == 200
    assert ok.json()["ok"] is True
    assert client.get("/api/agent/tasks", headers=AGENT_KEY_HEADERS).status_code == 200
    assert client.get("/api/agent/pending", headers=AGENT_KEY_HEADERS).status_code == 200


# --------------------------------------------------------------------------- #
# 4. 메시지 등록 · 멘션 라우팅 · 에이전트 답변
# --------------------------------------------------------------------------- #
def test_mention_routes_only_to_mentioned_agent(client):
    headers = login(client)
    register_agent(client)

    resp = client.post(
        "/api/messages",
        headers=headers,
        json={"message": "@미소 이거 오늘 처리 가능해?"},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["targets"] == ["피클-김미소"]
    assert body["replies"] == []          # 제메이는 불리지 않음
    assert len(body["pending"]) == 1
    pending = body["pending"][0]
    assert pending["target"] == "피클-김미소"
    assert pending["status"] == "pending"

    agent_view = client.get(
        "/api/agent/messages", headers=AGENT_KEY_HEADERS, params={"agent": "피클-김미소"}
    ).json()
    assert agent_view["count"] == 1
    assert agent_view["messages"][0]["message"].startswith("@미소")

    reply = client.post(
        "/api/agent/reply",
        headers=AGENT_KEY_HEADERS,
        json={"message_id": pending["id"], "reply": "오늘 오후에 처리할 수 있어요.",
              "status": "done", "agent": "피클-김미소"},
    )
    assert reply.status_code == 200
    assert reply.json()["message"]["status"] == "done"
    assert reply.json()["message"]["reply"] == "오늘 오후에 처리할 수 있어요."

    after = client.get("/api/messages", headers=headers).json()
    replies = [row for row in after["messages"] if row["source"] == "피클-김미소"]
    assert replies and replies[-1]["reply"] == "오늘 오후에 처리할 수 있어요."
    assert client.get("/api/agent/messages", headers=AGENT_KEY_HEADERS).json()["count"] == 0


def test_mention_jemay_routes_to_gemini(client):
    headers = login(client)
    register_agent(client)

    body = client.post(
        "/api/messages", headers=headers, json={"message": "@제메이 오늘 일정 정리해줘"}
    ).json()
    assert body["targets"] == ["gemini"]
    assert body["pending"] == []
    assert len(body["replies"]) == 1
    assert body["replies"][0]["source"] == "gemini"


def test_old_gemini_aliases_still_route_to_gemini(client):
    headers = login(client)
    register_agent(client)

    for alias in ("@제미나이", "@Gemini", "@gemini", "@제미니", "@젬", "@gem"):
        body = client.post(
            "/api/messages", headers=headers, json={"message": f"{alias} 확인해줄래?"}
        ).json()
        assert body["targets"] == ["gemini"], alias
        assert body["replies"][0]["source"] == "gemini", alias


def test_agents_endpoint_reports_jemay_display_name(client):
    headers = login(client)

    body = client.get("/api/agents", headers=headers).json()
    assert body["gemini"]["name"] == "gemini"
    assert body["gemini"]["display_name"] == "제메이"
    assert "제메이" in body["gemini"]["aliases"]


def test_no_mention_asks_every_connected_ai(client):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))

    body = client.post("/api/messages", headers=headers, json={"message": "오늘 일정 정리해줘"}).json()
    sources = [row["source"] for row in body["replies"]]
    assert "gemini" in sources
    assert sorted(row["target"] for row in body["pending"]) == ["피클-김미소"]
    # 멘션 없으면 제메이 + 연결된 에이전트 전부가 1회씩 (클로드는 API 키가 있을 때만)
    assert "gemini" in body["targets"] and "피클-김미소" in body["targets"]
    assert "claude" not in body["targets"]


def test_image_message_goes_to_gemini_vision(client, fake_gemini):
    headers = login(client)
    body = client.post(
        "/api/messages",
        headers=headers,
        json={"message": "이 가방 어때?", "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRg=="},
    ).json()
    assert body["replies"][0]["source"] == "gemini"
    assert "[테스트 제메이 답변" in body["replies"][0]["reply"]
    assert fake_gemini["images"][-1] is True  # inline_data 로 사진이 전달됨


def test_cross_check_creates_review_requests(client):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))
    body = client.post(
        "/api/messages",
        headers=headers,
        json={"message": "@미소 이거 확정해도 될까?", "cross_check": True},
    ).json()
    kinds = [row["meta"].get("kind") for row in body["pending"]]
    assert "question" in kinds and "cross_check" in kinds


# --------------------------------------------------------------------------- #
# 5. 500건 유지
# --------------------------------------------------------------------------- #
def test_recent_500_messages_only(client):
    session = db_module.get_session_factory()()
    try:
        for index in range(520):
            session.add(Message(source="user", message=f"메시지 {index}", status="done"))
        session.commit()
        from app.services import office

        assert office.count_messages(session) == 520
        deleted = office.trim_messages(session)
        assert deleted >= 20
        assert office.count_messages(session) == 500
        kept = office.recent_messages(session, limit=500)
        assert len(kept) == 500
        assert kept[-1].message == "메시지 519"  # 최신은 남고
        assert kept[0].message == "메시지 20"    # 오래된 20건이 정리됨
    finally:
        session.close()


def test_trim_endpoint_keeps_500_after_posting(client):
    headers = login(client)
    session = db_module.get_session_factory()()
    try:
        for index in range(505):
            session.add(Message(source="user", message=f"old {index}", status="done"))
        session.commit()
    finally:
        session.close()

    client.post("/api/messages", headers=headers, json={"message": "@미소 마지막"})
    body = client.get("/api/messages?limit=500", headers=headers).json()
    assert body["total"] == 500
    texts = [row["message"] for row in body["messages"] if row["message"]]
    assert "@미소 마지막" in texts          # 방금 한 말은 남아 있고
    assert "old 0" not in texts            # 가장 오래된 것은 정리됨
    assert len(body["messages"]) == 500


# --------------------------------------------------------------------------- #
# 6. 자동 회의 4·6·8턴
# --------------------------------------------------------------------------- #
def _run_meeting(client, headers, agent_name, meeting_id, max_rounds=12):
    for _ in range(max_rounds):
        state = client.get(f"/api/meetings/{meeting_id}", headers=headers, params={"advance": "true"}).json()["meeting"]
        if state["status"] == "done":
            return state
        pending = [row for row in state["messages"] if row["status"] == "pending"]
        for row in pending:
            client.post(
                "/api/agent/reply",
                headers=AGENT_KEY_HEADERS,
                json={"message_id": row["id"], "reply": f"{row['source']} 회의 의견입니다.",
                      "status": "done", "agent": agent_name},
            )
        # 에이전트 답변이 없거나 대기 항목이 없으면 다음 턴을 위해 한 번 더 폴링
        client.get("/api/messages", headers=headers)
    raise AssertionError("회의가 끝나지 않았습니다.")


@pytest.mark.parametrize("turns", [4, 6, 8])
def test_auto_meeting_turns(client, turns):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))

    body = client.post(
        "/api/messages",
        headers=headers,
        json={"message": "내일 견적 검토 회의하자", "meeting_turns": turns},
    ).json()
    meeting = body["meeting"]
    assert meeting["turns"] == turns
    assert meeting["status"] in ("running", "done")
    assert meeting["messages"][0]["source"] == "gemini"

    state = _run_meeting(client, headers, "피클-김미소", meeting["id"])
    assert state["status"] == "done"
    assert len(state["messages"]) == turns
    assert state["done_turns"] == turns
    assert [row["turn_index"] for row in state["messages"]] == list(range(1, turns + 1))
    # 제메이/에이전트가 번갈아 발언
    assert state["messages"][0]["source"] == "gemini"
    assert state["messages"][1]["source"] == "피클-김미소"


def test_meeting_turns_validation(client):
    headers = login(client)
    resp = client.post("/api/messages", headers=headers, json={"message": "회의", "meeting_turns": 5})
    assert resp.status_code == 422


def test_meeting_without_agents_runs_all_gemini(client):
    headers = login(client)
    body = client.post(
        "/api/messages", headers=headers, json={"message": "혼자 검토", "meeting_turns": 4}
    ).json()
    meeting_id = body["meeting"]["id"]
    state = client.get(f"/api/meetings/{meeting_id}", headers=headers, params={"advance": "true"}).json()["meeting"]
    for _ in range(6):
        if state["status"] == "done":
            break
        state = client.get(f"/api/meetings/{meeting_id}", headers=headers, params={"advance": "true"}).json()["meeting"]
    assert state["status"] == "done"
    assert all(row["source"] == "gemini" for row in state["messages"])


# --------------------------------------------------------------------------- #
# 7. 결재 흐름 (draft → ㅇㅋ → approved → 실행)
# --------------------------------------------------------------------------- #
def test_approval_flow(client):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))
    agent_headers = {**AGENT_KEY_HEADERS}

    # 에이전트가 초안 보고
    created = client.post(
        "/api/agent/message",
        headers=agent_headers,
        json={"message": "경매 등록 초안입니다. 이대로 진행할까요?", "status": "draft",
              "agent": "피클-김미소"},
    ).json()["message"]

    room = client.get("/api/messages", headers=headers).json()["messages"]
    draft = next(row for row in room if row["id"] == created["id"])
    assert draft["status"] == "draft"

    # 사용자가 'ㅇㅋ' → approved
    approved = client.patch(
        f"/api/messages/{created['id']}/status", headers=headers, json={"status": "approved", "note": "ㅇㅋ"}
    ).json()
    assert approved["message"]["status"] == "approved"
    assert approved["message"]["meta"]["status_history"][-1]["to"] == "approved"

    # 에이전트가 결재된 실행 지시를 폴링해서 가져간다
    tasks = client.get("/api/agent/tasks", headers=agent_headers, params={"agent": "피클-김미소"}).json()
    assert any(task["id"] == created["id"] for task in tasks["tasks"])

    done = client.post(
        "/api/agent/reply",
        headers=agent_headers,
        json={"message_id": created["id"], "reply": "등록 완료했습니다.", "status": "done",
              "agent": "피클-김미소"},
    ).json()
    assert done["message"]["status"] == "done"
    assert client.get("/api/agent/tasks", headers=agent_headers, params={"agent": "피클-김미소"}).json()["count"] == 0


# --------------------------------------------------------------------------- #
# 8. 상태/에이전트 목록
# --------------------------------------------------------------------------- #
def test_agent_state_and_public_config(client):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소", "pickle"))
    state = client.get("/api/agent/state", headers=AGENT_KEY_HEADERS).json()
    assert state["total_messages"] == 0
    assert state["agents"][0]["name"] == "피클-김미소"

    agents = client.get("/api/agents", headers=headers).json()
    assert agents["agents"][0]["name"] == "피클-김미소"

    config = client.get("/api/auth/config").json()
    assert config["google_client_id"] and config["configured"] is True
    assert config["user_display_name"] == "방장님"


# --------------------------------------------------------------------------- #
# 9. 유틸리티 — URL 변환, 세션 토큰, DB 재시도
# --------------------------------------------------------------------------- #
def test_database_url_normalization():
    assert db_module.normalize_database_url("postgres://u:p@h:5432/db") == "postgresql+psycopg://u:p@h:5432/db"
    assert db_module.normalize_database_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert (
        db_module.normalize_database_url("postgresql+psycopg://u:p@h/db")
        == "postgresql+psycopg://u:p@h/db"
    )
    assert db_module.normalize_database_url("sqlite:///./local.db") == "sqlite:///./local.db"


def test_session_token_roundtrip_and_tamper():
    issued = auth_module.create_session_token("heretsk@gmail.com")
    payload = auth_module.verify_session_token(issued["token"])
    assert payload["email"] == "heretsk@gmail.com"
    assert payload["exp"] - payload["iat"] == 30 * 24 * 3600

    with pytest.raises(auth_module.SessionError):
        auth_module.verify_session_token(issued["token"] + "x")
    with pytest.raises(auth_module.SessionError):
        auth_module.verify_session_token("garbage")


def test_init_db_retries_until_db_ready(monkeypatch):
    from sqlalchemy.exc import OperationalError

    real_get_engine = db_module.get_engine
    calls = {"n": 0}

    def flaky_engine():
        calls["n"] += 1
        if calls["n"] < 3:  # 첫 2회는 콜드 스타트로 실패
            raise OperationalError("SELECT 1", {}, Exception("starting up"))
        return real_get_engine()

    monkeypatch.setattr(db_module, "get_engine", flaky_engine)
    db_module.init_db(retries=5, base_delay=0)
    assert calls["n"] == 3


def test_init_db_gives_up_after_retries(monkeypatch):
    from sqlalchemy.exc import OperationalError

    def always_fail():
        raise OperationalError("SELECT 1", {}, Exception("down"))

    monkeypatch.setattr(db_module, "get_engine", always_fail)
    with pytest.raises(RuntimeError):
        db_module.init_db(retries=3, base_delay=0)


def test_agent_name_can_be_url_encoded_in_header(client):
    """한글 이름은 헤더에 그대로 못 실어서 URL 인코딩을 허용한다."""
    from urllib.parse import quote

    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))
    client.post("/api/messages", headers=headers, json={"message": "@미소 확인해줘"})

    encoded = {**AGENT_KEY_HEADERS, "X-Agent-Name": quote("피클-김미소")}
    view = client.get("/api/agent/messages", headers=encoded)
    assert view.status_code == 200
    assert view.json()["agent"] == "피클-김미소"
    assert view.json()["count"] == 1


# --------------------------------------------------------------------------- #
# 10. 웹 앱이 기대하는 응답 필드 계약
# --------------------------------------------------------------------------- #
def test_web_contract_fields(client):
    headers = login(client)
    body = client.post("/api/messages", headers=headers, json={"message": "계약 확인"}).json()

    message_keys = {
        "id", "source", "message", "reply", "status", "created_at",
        "image_data", "parent_id", "meeting_id", "turn_index", "target", "mentions", "meta",
    }
    assert message_keys <= set(body["message"].keys())
    # 시간은 tz-aware ISO (앱이 로컬 시간으로 바꿔 표시)
    assert body["message"]["created_at"].endswith("+00:00")

    listing = client.get("/api/messages", headers=headers).json()
    assert {"ok", "messages", "meetings", "agents", "status_counts", "total", "server_time"} <= set(listing)

    meeting = client.post("/api/messages", headers=headers, json={"message": "회의", "meeting_turns": 4}).json()["meeting"]
    assert {"id", "turns", "status", "done_turns", "waiting_for", "messages"} <= set(meeting)


def test_health_reports_503_when_db_down(client, monkeypatch):
    monkeypatch.setattr(db_module, "check_db", lambda: False)
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["db"] == "error"


def test_cors_allows_github_pages_origin(client):
    resp = client.options(
        "/api/messages",
        headers={
            "Origin": "https://kimmiso.github.io",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )
    assert resp.status_code in (200, 204)
    assert resp.headers.get("access-control-allow-origin") == "https://kimmiso.github.io"
    assert resp.headers.get("access-control-allow-credentials") == "true"


# --------------------------------------------------------------------------- #
# 11. Claude(Anthropic) 연동
# --------------------------------------------------------------------------- #
def test_health_reports_claude_settings(client):
    body = client.get("/health").json()
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["claude_model"] == "claude-sonnet-5-5"
    assert body["claude_configured"] is False


def test_agents_endpoint_reports_claude(client):
    headers = login(client)
    body = client.get("/api/agents", headers=headers).json()
    assert body["claude"]["name"] == "claude"
    assert body["claude"]["display_name"] == "클로드"
    assert {"claude", "클로드", "클"} <= set(body["claude"]["aliases"])
    assert body["claude"]["active"] is False

    listing = client.get("/api/messages", headers=headers).json()
    assert [item["name"] for item in listing["assistants"]] == ["gemini", "claude"]
    assert listing["claude_model"] == "claude-sonnet-5-5"
    assert listing["claude_configured"] is False


@pytest.mark.parametrize("alias", ["@클로드", "@claude", "@Claude", "@CLAUDE", "@클"])
def test_claude_mention_without_key_returns_friendly_notice(client, alias):
    headers = login(client)
    body = client.post(
        "/api/messages", headers=headers, json={"message": f"{alias} 오늘 일정 정리해줘"}
    ).json()
    assert body["targets"] == ["claude"]
    assert body["pending"] == []
    assert len(body["replies"]) == 1
    reply = body["replies"][0]
    assert reply["source"] == "claude"
    assert "클로드 API 키가 아직 설정되지 않았어요" in reply["reply"]
    assert "ANTHROPIC_API_KEY" in reply["reply"]
    assert reply["status"] == "done"
    assert reply["meta"]["notice"] == "claude_not_configured"


def test_claude_mention_replies_when_configured(client, monkeypatch):
    headers = login(client)
    calls = {"count": 0, "images": []}

    def _generate(prompt, *, image_data=None, transcript=(), instruction=None):
        calls["count"] += 1
        calls["images"].append(bool(image_data))
        return f"[테스트 클로드 답변 #{calls['count']}] {prompt[:40]}"

    monkeypatch.setattr(claude, "is_configured", lambda: True)
    monkeypatch.setattr(claude, "generate", _generate)

    body = client.post(
        "/api/messages",
        headers=headers,
        json={
            "message": "@클로드 이 가방 어때?",
            "image_data": "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
        },
    ).json()
    assert body["targets"] == ["claude"]
    assert body["pending"] == []
    reply = body["replies"][0]
    assert reply["source"] == "claude"
    assert "[테스트 클로드 답변 #1]" in reply["reply"]
    assert reply["status"] == "done"
    assert calls["images"][-1] is True


def test_no_mention_includes_claude_when_configured(client, monkeypatch):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))
    monkeypatch.setattr(claude, "is_configured", lambda: True)
    monkeypatch.setattr(claude, "generate", lambda prompt, **kwargs: "[테스트 클로드 답변]")

    body = client.post("/api/messages", headers=headers, json={"message": "오늘 일정 정리해줘"}).json()
    assert body["targets"] == ["gemini", "claude", "피클-김미소"]
    assert [row["source"] for row in body["replies"]] == ["gemini", "claude"]
    assert [row["target"] for row in body["pending"]] == ["피클-김미소"]


def test_speaker_label_shows_claude(client):
    from app.services import office

    assert office.CLAUDE_DISPLAY_NAME == "클로드"
    assert office.speaker_label("claude") == "클로드"
    assert office.speaker_label("클로드") == "클로드"
    assert office.speaker_label("클") == "클로드"
    assert office.speaker_label("user") == "방장님"
    assert office.speaker_label(None) == "방장님"


def test_system_prompts_address_user_as_chairman(client):
    from app.services import claude as claude_service
    from app.services import gemini as gemini_service

    assert gemini_service._system_text().startswith(
        "너는 방장님의 전용 AI 비서실에서 일하는 '제메이(Gemini)'야."
    )
    assert claude_service._system_text().startswith(
        "너는 방장님의 전용 AI 비서실에서 일하는 '클로드(Claude)'야."
    )


def test_meeting_includes_claude_when_configured(client, monkeypatch):
    headers = login(client)
    register_agent(client, name="피클-김미소", tags=("미소",))
    monkeypatch.setattr(claude, "is_configured", lambda: True)
    monkeypatch.setattr(
        claude, "generate", lambda prompt, **kwargs: f"[테스트 클로드 회의 발언] {prompt[:20]}"
    )

    body = client.post(
        "/api/messages", headers=headers, json={"message": "회의하자", "meeting_turns": 4}
    ).json()
    state = _run_meeting(client, headers, "피클-김미소", body["meeting"]["id"])
    assert state["status"] == "done"
    assert [row["source"] for row in state["messages"]] == [
        "gemini",
        "피클-김미소",
        "gemini",
        "claude",
    ]


def _fake_claude_settings(monkeypatch, **overrides):
    from types import SimpleNamespace

    values = {
        "anthropic_api_key": "sk-ant-test-key",
        "anthropic_model": "claude-sonnet-5-5",
        "anthropic_fallback_models": ["claude-sonnet-4-6", "claude-haiku-5-5"],
        "anthropic_max_tokens": 1200,
        "anthropic_timeout": 30.0,
        "user_display_name": "방장님",
    }
    values.update(overrides)
    monkeypatch.setattr(claude, "settings", SimpleNamespace(**values))


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, responses, captured):
        self._responses = responses
        self._captured = captured

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, json=None, headers=None):
        self._captured.append({"url": url, "json": json, "headers": headers})
        if self._responses:
            return self._responses.pop(0)
        return _FakeResponse(200, {"content": []})


def test_claude_generate_calls_anthropic_messages_api(monkeypatch):
    _fake_claude_settings(monkeypatch)
    captured = []
    response = _FakeResponse(
        200,
        {
            "content": [{"type": "text", "text": "안녕하세요, 클로드예요."}],
            "stop_reason": "end_turn",
        },
    )
    monkeypatch.setattr(claude.httpx, "Client", lambda timeout=None: _FakeClient([response], captured))

    text = claude.generate(
        "안녕",
        image_data="data:image/jpeg;base64,AAAA",
        transcript=["또또순이: 지난 질문"],
    )
    assert text == "안녕하세요, 클로드예요."

    request = captured[0]
    assert request["url"] == "https://api.anthropic.com/v1/messages"
    assert request["headers"]["x-api-key"] == "sk-ant-test-key"
    assert request["headers"]["anthropic-version"] == "2026-10-21"
    body = request["json"]
    assert body["model"] == "claude-sonnet-5-5"
    assert body["max_tokens"] == 1200
    assert body["system"].startswith("너는 방장님의 전용 AI 비서실에서 일하는 '클로드(Claude)'야.")
    # 2026-10-21 버전부터 sampling 파라미터는 400 이므로 보내지 않는다
    assert "temperature" not in body and "top_p" not in body and "top_k" not in body
    content = body["messages"][0]["content"]
    assert content[0]["type"] == "text"
    assert "지난 질문" in content[0]["text"] and "안녕" in content[0]["text"]
    assert content[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"},
    }


def test_claude_generate_falls_back_to_next_model_on_404(monkeypatch):
    _fake_claude_settings(monkeypatch)
    captured = []
    responses = [
        _FakeResponse(404, {"type": "error", "error": {"message": "model: not found"}}),
        _FakeResponse(
            200,
            {"content": [{"type": "text", "text": "대체 모델 답변"}], "stop_reason": "end_turn"},
        ),
    ]
    monkeypatch.setattr(claude.httpx, "Client", lambda timeout=None: _FakeClient(responses, captured))

    text = claude.generate("확인")
    assert text == "대체 모델 답변"
    assert [request["json"]["model"] for request in captured] == ["claude-sonnet-5-5", "claude-sonnet-4-6"]


def test_claude_generate_returns_none_without_key(monkeypatch):
    _fake_claude_settings(monkeypatch, anthropic_api_key="")
    assert claude.is_configured() is False
    assert claude.generate("확인") is None


def test_claude_generate_returns_none_on_http_error(monkeypatch):
    _fake_claude_settings(monkeypatch)
    captured = []
    response = _FakeResponse(401, {"type": "error", "error": {"message": "invalid x-api-key"}})
    monkeypatch.setattr(
        claude.httpx, "Client", lambda timeout=None: _FakeClient([response] * 3, captured)
    )

    assert claude.generate("확인") is None
    # 401 은 모델을 바꿔도 소용없으므로 한 번만 시도한다
    assert len(captured) == 1
