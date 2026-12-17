"""웹 사용자 인증 라우터 (Google Sign-In + 세션 토큰)."""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from ..auth import (
    SessionError,
    create_session_token,
    get_current_user,
    verify_google_credential,
    verify_session_token,
)
from ..config import settings
from ..schemas import GoogleAuthRequest, TokenResponse

log = logging.getLogger("ai_office.routes.auth")

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/config")
def auth_config() -> Dict[str, Any]:
    """프론트가 로그인 버튼을 그릴 때 필요한 공개 정보(비밀 아님)."""
    return {
        "ok": True,
        "google_client_id": settings.google_client_id,
        "office_name": settings.office_name,
        "user_display_name": settings.user_display_name,
        "session_days": settings.session_days,
        "configured": not settings.missing_critical(),
    }


@router.post("/google", response_model=TokenResponse)
def login_with_google(payload: GoogleAuthRequest, request: Request, response: Response) -> TokenResponse:
    if not settings.allowed_email:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="서버에 ALLOWED_EMAIL 이 설정되지 않았습니다.",
        )
    info = verify_google_credential(payload.credential)
    email = str(info.get("email", "")).lower()
    if email != settings.allowed_email:
        log.warning("허용되지 않은 로그인 시도: %s", email)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="허용되지 않은 계정입니다.")

    try:
        token = create_session_token(email=email, subject=str(info.get("sub", "")))
    except SessionError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    response.set_cookie(
        key=settings.cookie_name,
        value=token["token"],
        max_age=token["expires_in"],
        httponly=True,
        secure=True,
        samesite="none",  # GitHub Pages → Render 크로스도메인
        path="/",
    )
    return TokenResponse(
        token=token["token"],
        email=token["email"],
        expires_at=token["expires_at"],
        expires_in=token["expires_in"],
        session_days=settings.session_days,
    )


@router.get("/me")
def me(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    return {
        "ok": True,
        "email": user.get("email"),
        "sub": user.get("sub"),
        "expires_at": user.get("exp"),
        "office_name": settings.office_name,
        "user_display_name": settings.user_display_name,
    }


@router.get("/verify")
def verify(token: str) -> Dict[str, Any]:
    """토큰 유효성만 확인(프론트 부팅 시). 세션 없이도 호출 가능."""
    try:
        payload = verify_session_token(token)
    except SessionError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))
    return {"ok": True, "email": payload.get("email"), "expires_at": payload.get("exp")}


@router.post("/logout")
def logout(response: Response) -> Dict[str, Any]:
    response.delete_cookie(settings.cookie_name, path="/")
    return {"ok": True}
