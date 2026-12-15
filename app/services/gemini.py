"""Gemini 서버 직접 호출 (GEMINI_API_KEY).

- 기본 모델: `GEMINI_MODEL` (기본 gemini-3.5-flash-lite)
- 모델이 없거나 404 이면 `GEMINI_FALLBACK_MODELS` 순서로 재시도
- `image_data`(Base64 JPEG)가 오면 multimodal(inline_data) 로 사진 속 내용을 함께 본다
- 실패해도 예외를 밖으로 던지지 않고 None 을 돌려준다(대화가 멈추지 않도록 → 에이전트 대기열로 넘어감)
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Sequence, Tuple

import httpx

from ..config import settings

log = logging.getLogger("ai_office.gemini")

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"

SYSTEM_PROMPT = """너는 {user}님의 전용 AI 비서실에서 일하는 '제미나이(Gemini)'야.
말투 규칙:
- 친근한 한국어 존댓말. 비서실 동료처럼 다정하고 또렷하게.
- 결론부터 짧게. 인사말·군더더기 없이 바로 본론.
- 숫자·금액·날짜·링크는 정확히. 모르면 모른다고 말하고 추측은 추측이라고 표시.
- 사용자가 'ㅇㅋ' 같은 짧은 말로 결재하면 실행 단계로 넘어간다는 걸 알고, 초안을 낼 때는
  '이대로 진행할까요?' 처럼 한 줄로 확인을 구해.
- 다른 AI(피클·클로드 등)의 의견을 교차검증할 때는 동의/보완/반대를 구분해서 말해.
- 답변은 기본 3~6문장, 필요하면 불릿 3개까지."""


def _system_text() -> str:
    return SYSTEM_PROMPT.format(user=settings.user_display_name)


def is_configured() -> bool:
    return bool(settings.gemini_api_key)


def _clean_b64(image_data: Optional[str]) -> Optional[str]:
    if not image_data:
        return None
    data = image_data.strip()
    data = re.sub(r"^data:image/[a-zA-Z0-9.+-]+;base64,", "", data)
    return data or None


def _models() -> List[str]:
    models = [settings.gemini_model] if settings.gemini_model else []
    for name in settings.gemini_fallback_models:
        if name and name not in models:
            models.append(name)
    return models


def _call_model(model: str, parts: List[dict]) -> Tuple[Optional[str], Optional[str]]:
    """(텍스트, 오류사유)."""
    url = f"{API_ROOT}/{model}:generateContent"
    body = {
        "system_instruction": {"parts": [{"text": _system_text()}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.85, "topP": 0.95, "maxOutputTokens": 1200},
    }
    try:
        with httpx.Client(timeout=settings.gemini_timeout) as client:
            resp = client.post(
                url,
                params={"key": settings.gemini_api_key},
                json=body,
                headers={"Content-Type": "application/json"},
            )
    except Exception as exc:
        return None, f"network: {exc.__class__.__name__}"

    if resp.status_code != 200:
        detail = ""
        try:
            detail = str(resp.json().get("error", {}).get("message", ""))[:200]
        except Exception:
            detail = resp.text[:200]
        return None, f"http {resp.status_code}: {detail}"

    try:
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            blocked = (data.get("promptFeedback") or {}).get("blockReason")
            return None, f"no candidate ({blocked or 'unknown'})"
        parts_out = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text", "")) for part in parts_out).strip()
        if not text:
            return None, f"empty text (finishReason={candidates[0].get('finishReason')})"
        return text, None
    except Exception as exc:
        return None, f"parse: {exc.__class__.__name__}"


def generate(
    prompt: str,
    *,
    image_data: Optional[str] = None,
    transcript: Sequence[str] = (),
    instruction: Optional[str] = None,
) -> Optional[str]:
    """Gemini 텍스트 생성. 실패 시 None."""
    if not is_configured():
        log.info("GEMINI_API_KEY 없음 — Gemini 호출 건너뜀")
        return None

    chunks: List[str] = []
    if instruction:
        chunks.append(instruction.strip())
    for line in transcript:
        if line and line.strip():
            chunks.append(line.strip())
    if prompt and prompt.strip():
        chunks.append(prompt.strip())
    text_prompt = "\n\n".join(chunks) or "안녕하세요, 비서실 근무 시작합니다."

    parts: List[dict] = [{"text": text_prompt}]
    cleaned = _clean_b64(image_data)
    if cleaned:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": cleaned}})
        parts[0] = {
            "text": text_prompt
            + "\n\n[첨부 사진] 사진 속 제품·물건·상황이 무엇인지 먼저 확인하고, 정확한 제품명·색상·특징을 짚어 준 뒤 답해 줘."
        }

    last_error = None
    for model in _models():
        text, error = _call_model(model, parts)
        if text:
            return text
        last_error = f"{model}: {error}"
        log.warning("Gemini 호출 실패 — %s", last_error)
        if error and error.startswith("http 400"):
            break  # 요청 자체가 잘못된 경우 모델 바꿔도 소용없음
    return None


def describe_image(image_data: str, prompt: str = "이 사진에 뭐가 있는지 알려줘.") -> Optional[str]:
    return generate(prompt, image_data=image_data)
