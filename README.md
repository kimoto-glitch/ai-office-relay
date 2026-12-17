# AI 비서실 Relay 서버

또순이(피클) 전용 「AI 비서실」의 백엔드(FastAPI)입니다. 웹 UI(Google 로그인)와 AI 에이전트(`X-API-Key`)를 중계하고, 내장 AI **제메이(Gemini)**·**클로드(Claude)**에게 `@멘션`으로 바로 질문할 수 있습니다.

- 운영 주소: https://ai-office-relay-nofb.onrender.com (`/health`, `/docs`)
- 웹 UI: https://kimoto-glitch.github.io/ai-office-web/

## 내장 AI 멘션

| 대상 | 타겟 키 | 멘션 예시 | 필요한 환경변수 |
| --- | --- | --- | --- |
| 제메이 (Gemini) | `gemini` | `@제메이`, `@gemini` | `GEMINI_API_KEY` |
| 클로드 (Claude) | `claude` | `@클로드`, `@claude`, `@클` | `ANTHROPIC_API_KEY` |

- `@클로드`를 불렀는데 `ANTHROPIC_API_KEY`가 비어 있으면 대화록에 설정 안내 문구만 답합니다(서버는 정상 동작).
- 멘션이 없으면 제메이 + (키가 설정된 경우) 클로드 + 등록된 활성 에이전트가 각각 1회씩 답합니다.
- 자동 회의(4·6·8턴)는 제메이 → 에이전트·클로드 → 제메이 … 순으로 발언합니다.

## 환경변수 (Claude 관련)

| 이름 | 기본값 | 설명 |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | (없음) | Anthropic API 키 (`sk-ant-...`). Render 대시보드에서 입력 |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | 기본 모델 |
| `ANTHROPIC_FALLBACK_MODELS` | `claude-sonnet-4-6,claude-haiku-5-5` | 기본 모델이 404 일 때 순서대로 재시도 |
| `ANTHROPIC_MAX_TOKENS` | `1200` | 최대 출력 토큰 |
| `ANTHROPIC_TIMEOUT` | `30` | 초 단위 타임아웃 |
| `USER_DISPLAY_NAME` | `방장님` | 시스템 프롬프트·대화록에서 사용자를 부르는 호칭 |

Anthropic Messages API 버전은 `2026-10-21`을 사용하며, 이 버전에서 제거된 `temperature`·`top_p`·`top_k` 파라미터는 보내지 않습니다.

## 테스트

```bash
cd ai-office-relay
PYTHONPATH=. python -m pytest -q
```
