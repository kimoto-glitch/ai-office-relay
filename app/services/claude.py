"""Claude(Anthropic Messages API) 서버 직접 호출 (ANTHROPIC_API_KEY).

- 기본 모델: `ANTHROPIC_MODEL` (기본 claude-sonnet-5-5)
- 모델이 없거나 404 이면 `ANTHROPIC_FALLBACK_MODELS` 순서로 재시도
- `image_data`(Base64 JPEG)가 오면 image content block 으로 사진 속 내용을 함께 본다
- 실패해도 예외를 밖으로 던지지 않고 None 을 돌려준다(대화가 멈추지 않도록 → 에이전트 대기열로 넘어감)

참고: Anthropic API 버전 2026-10-21 부터 `temperature`·`top_p`·`top_k` 를 보내면 400 이므로 보내지 않는다.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Sequence, Tuple

import httpx

from ..config import settings

log = logging.getLogger("ai_office.claude")

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"

NOT_CONFIGURED_MESSAGE = (
    "클로드 API 키가 아직 설정되지 않았어요. "
    "Render 환경변수에 ANTHROPIC_API_KEY를 넣고 다시 배포하면 @클로드에게 바로 말을 걸 수 있어요."
)

SYSTEM_PROMPT = """너는 {user}의 전용 AI 비서실에서 일하는 '클로드(Claude)'야.
말투 규칙:
- 친근한 한국어 존댓말. 비서실 동료처럼 다정하고 또렷하게.
- 결론부터 짧게. 인사말·군더더기 없이 바로 본론.
- 숫자·금액·날짜·링크는 정확히. 모르면 모른다고 말하고 추측은 추측이라고 표시.
- 사용자가 'ㅇㅋ' 같은 짧은 말로 결재하면 실행 단계로 넘어간다는 걸 알고, 초안을 낼 때는
  '이대로 진행할까요?' 처럼 한 줄로 확인을 구해.
- 다른 AI(제메이·피클 등)의 의견을 교차검증할 때는 동의/보완/반대를 구분해서 말해.
- 답변은 기본 3~6문장, 필요하면 불릿 3개까지."""


def _system_text() -> str:
    return SYSTEM_PROMPT.format(user=settings.user_display_name)


def is_configured() -> bool:
    return bool(settings.anthropic_api_key)


def _clean_b64(image_data: Optional[str]) -> Optional[str]:
    if not image_data:
        return None
    data = image_data.strip()
    data = re.sub(r"^data:image/[a-zA-Z0-9.+-]+;base64,", "", data)
    return data or None


def _models() -> List[str]:
    models = [settings.anthropic_model] if settings.anthropic_model else []
    for name in settings.anthropic_fallback_models:
        if name and name not in models:
            models.append(name)
    return models


def _call_model(model: str, content: List[dict]) -> Tuple[Optional[str], Optional[str]]:
    """(텍스트, 오류사유)."""
    body = {
        "model": model,
        "max_tokens": settings.anthropic_max_tokens,
        "system": _system_text(),
        "messages": [{"role": "user", "content": content}],
    }
    headers = {
        "x-api-key": settings.anthropic_api_key,
        "anthropic-version": API_VERSION,
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=settings.anthropic_timeout) as client:
            resp = client.post(API_URL, json=body, headers=headers)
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
        blocks = data.get("content") or []
        text = "".join(
            str(block.get("text", "")) for block in blocks if block.get("type") == "text"
        ).strip()
        if not text:
            return None, f"empty text (stop_reason={data.get('stop_reason')})"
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
    """Claude 텍스트 생성. 실패 시 None."""
    if not is_configured():
        log.info("ANTHROPIC_API_KEY 없음 — Claude 호출 건너뜀")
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

    content: List[dict] = [{"type": "text", "text": text_prompt}]
    cleaned = _clean_b64(image_data)
    if cleaned:
        content[0]["text"] = (
            text_prompt
            + "\n\n[첨부 사진] 사진 속 제품·물건·상황이 무엇인지 먼저 확인하고, 정확한 제품명·색상·특징을 짚어 준 뒤 답해 줘."
        )
        content.append(
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": cleaned}}
        )

    last_error = None
    for model in _models():
        text, error = _call_model(model, content)
        if text:
            return text
        last_error = f"{model}: {error}"
        log.warning("Claude 호출 실패 — %s", last_error)
        if error and any(
            error.startswith(prefix) for prefix in ("http 400", "http 401", "http 403")
        ):
            break  # 요청·키 자체가 잘못된 경우 모델을 바꿔도 소용없음
    return None


def describe_image(image_data: str, prompt: str = "이 사진에 뭐가 있는지 알려줘.") -> Optional[str]:
    return generate(prompt, image_data=image_data)
