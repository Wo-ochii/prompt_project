# prompt_service.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import requests

Tone = Literal["neutral", "casual", "formal"]


@dataclass
class PromptConfig:
    """프롬프트 생성에 필요한 기본 설정값."""
    max_length: int = 500
    default_tone: Tone = "neutral"


class PromptService:
    """
    간단한 프롬프트 서비스 예제.

    - build_prompt: 사용자 입력 + 톤 정보를 바탕으로 LLM에 넘길 프롬프트 문자열 생성
    - call_llm_api: 외부 LLM HTTP API를 호출해서 결과를 받아옴 (테스트에서는 mock 대상)
    """

    def __init__(
        self,
        api_base_url: str,
        api_key: Optional[str] = None,
        config: Optional[PromptConfig] = None,
    ) -> None:
        if not api_base_url:
            raise ValueError("api_base_url must not be empty")

        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.config = config or PromptConfig()

    # -----------------------------
    # 순수 로직 (mock 필요 없음)
    # -----------------------------
    def build_prompt(self, user_input: str, tone: str | Tone = "neutral") -> str:
        """
        사용자 입력과 톤 정보를 바탕으로 구조화된 프롬프트를 생성한다.

        - user_input 이 비어있으면 ValueError 발생
        - 지원하지 않는 tone 이 들어오면 default_tone 으로 대체
        - 너무 길면 max_length 기준으로 잘라줌
        """
        text = (user_input or "").strip()
        if not text:
            raise ValueError("user_input must not be empty")

        if tone not in ("neutral", "casual", "formal"):
            tone = self.config.default_tone

        # 길이 제한
        if len(text) > self.config.max_length:
            text = text[: self.config.max_length]

        system_messages = {
            "neutral": "You are a helpful assistant. Answer clearly and concisely.",
            "casual": "You are a friendly assistant. Use casual, conversational language.",
            "formal": "You are a professional assistant. Use polite and formal language.",
        }

        system = system_messages[tone]

        prompt = (
            f"[tone={tone}]\n"
            f"[system]\n{system}\n"
            f"[user]\n{text}"
        )
        return prompt

    # --------------------------------
    # 외부 의존성 (HTTP) → mock 대상
    # --------------------------------
    def call_llm_api(self, prompt: str, timeout: float = 5.0) -> str:
        """
        외부 LLM HTTP API를 호출해서 결과를 받아온다.

        실제로는 예시용 endpoint 이고,
        unittest.mock 으로 requests.post 를 막아서 테스트할 수 있도록 설계했다.
        """
        p = (prompt or "").strip()
        if not p:
            raise ValueError("prompt must not be empty")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": "fake-model",
            "prompt": p,
        }

        url = f"{self.api_base_url}/v1/completions"

        try:
            resp = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            # 네트워크 에러, 타임아웃 등
            raise RuntimeError(f"Request to LLM API failed: {exc}") from exc

        if resp.status_code != 200:
            raise RuntimeError(f"LLM API returned error status: {resp.status_code}")

        data = resp.json()
        # 예시 스펙: {"result": "모델이 생성한 텍스트"}
        result = (data.get("result") or "").strip()
        if not result:
            raise RuntimeError("LLM API returned empty result")

        return result
