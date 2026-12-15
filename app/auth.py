"""인증.

1) 웹 사용자 : Google Sign-In ID 토큰 검증 → 허용 이메일 확인 → 30일 HMAC 세션 토큰 발급
   - 쿠키(HttpOnly, SameSite=None; Secure) + `Authorization: Bearer` + `X-Session-Token` 모두 지원
     (GitHub Pages → Render 크로스도메인에서 쿠키가 막혀도 헤더로 동작)
2) AI 에이전트 : `X-API-Key` 헤더 = RELAY_SHARED_KEY
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from typing import Any, Dict, Optional

import httpx
from fastapi import Depends, Header, HTTPException, Request, status

from .config import settings

log = logging.getLogger("ai_office.auth")

TOKEN_VERSION = 1
GOOGLE_TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"


# --------------------------------------------------------------------------- #
# 세션 토큰 (HMAC-SHA256)
# --------------------------------------------------------------------------- #
def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _sign(payload_part: str) -> str:
    digest = hmac.new(settings.session_secret.encode("utf-8"), payload_part.encode("ascii"), hashlib.sha256)
    return _b64e(digest.digest())


class SessionError(Exception):
    pass


def create_session_token(email: str, subject: str = "", days: Optional[int] = None) -> Dict[str, Any]:
    """30일 유효 세션 토큰 생성."""
    if not settings.session_secret:
        raise SessionError("SESSION_SECRET 이 설정되지 않았습니다.")
    lifetime_days = settings.session_days if days is None else days
    now = int(time.time())
    exp = now + lifetime_days * 24 * 3600
    payload = {
        "v": TOKEN_VERSION,
        "sub": subject or email,
        "email": email.lower(),
        "iat": now,
        "exp": exp,
        "jti": secrets.token_hex(8),
    }
    payload_part = _b64e(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    token = f"{payload_part}.{_sign(payload_part)}"
    return {"token": token, "expires_at": exp, "expires_in": exp - now, "email": payload["email"]}


def verify_session_token(token: str) -> Dict[str, Any]:
    if not token or "." not in token:
        raise SessionError("토큰 형식이 잘못되었습니다.")
    payload_part, signature = token.rsplit(".", 1)
    expected = _sign(payload_part)
    if not hmac.compare_digest(expected, signature):
        raise SessionError("토큰 서명이 올바르지 않습니다.")
    try:
        payload = json.loads(_b64d(payload_part))
    except Exception as exc:
        raise SessionError("토큰을 해석할 수 없습니다.") from exc
    if int(payload.get("exp", 0)) < int(time.time()):
        raise SessionError("세션이 만료되었습니다. 다시 로그인해 주세요.")
    if payload.get("v") != TOKEN_VERSION:
        raise SessionError("지원하지 않는 토큰 버전입니다.")
    if settings.allowed_email and str(payload.get("email", "")).lower() != settings.allowed_email:
        raise SessionError("허용되지 않은 계정입니다.")
    return payload


# --------------------------------------------------------------------------- #
# Google ID 토큰 검증
# --------------------------------------------------------------------------- #
def verify_google_credential(credential: str) -> Dict[str, Any]:
    """Google ID 토큰을 검증하고 payload 를 돌려준다.

    1차: OAuth2 tokeninfo 엔드포인트(별도 의존성 없음)
    2차: google.oauth2.id_token (google-auth 설치 시)
    """
    if not credential:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="credential 이 비어 있습니다.")
    if not settings.google_client_id:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="서버에 GOOGLE_CLIENT_ID 가 설정되지 않았습니다.",
        )

    payload: Optional[Dict[str, Any]] = None
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(GOOGLE_TOKENINFO_URL, params={"id_token": credential})
        if resp.status_code == 200:
            payload = resp.json()
        else:
            log.info("Google tokeninfo 응답 %s", resp.status_code)
    except Exception as exc:  # 네트워크 문제 → 다음 방법
        log.warning("Google tokeninfo 호출 실패: %s", exc)

    if payload is None:
        try:  # google-auth 가 있으면 로컬 서명 검증
            from google.oauth2 import id_token as google_id_token
            from google.auth.transport import requests as google_requests

            payload = google_id_token.verify_oauth2_token(
                credential, google_requests.Request(), settings.google_client_id
            )
        except Exception as exc:
            log.warning("Google ID 토큰 검증 실패: %s", exc)
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Google 토큰 검증에 실패했습니다.")

    aud = payload.get("aud") or payload.get("issued_to") or ""
    if settings.google_client_id and aud and aud != settings.google_client_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="이 앱의 Client ID 토큰이 아닙니다.")
    email = str(payload.get("email", "")).lower()
    if not email:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="이메일 정보가 없는 토큰입니다.")
    if str(payload.get("email_verified", "true")).lower() == "false":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="이메일 인증이 되지 않은 계정입니다.")
    if not payload.get("exp") or int(payload["exp"]) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="만료된 Google 토큰입니다.")
    return payload


# --------------------------------------------------------------------------- #
# 의존성
# --------------------------------------------------------------------------- #
def _extract_session_token(
    request: Request,
    authorization: Optional[str],
    x_session_token: Optional[str],
) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if x_session_token:
        return x_session_token.strip()
    cookie = request.cookies.get(settings.cookie_name)
    if cookie:
        return cookie.strip()
    return None


def get_current_user(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_session_token: Optional[str] = Header(default=None, alias="X-Session-Token"),
) -> Dict[str, Any]:
    token = _extract_session_token(request, authorization, x_session_token)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="로그인이 필요합니다.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return verify_session_token(token)
    except SessionError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_agent_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> str:
    if not settings.relay_shared_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="서버에 RELAY_SHARED_KEY 가 설정되지 않았습니다.",
        )
    if not x_api_key or not hmac.compare_digest(x_api_key, settings.relay_shared_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-API-Key 가 올바르지 않습니다.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return x_api_key


CurrentUser = Depends(get_current_user)
AgentKey = Depends(require_agent_key)
