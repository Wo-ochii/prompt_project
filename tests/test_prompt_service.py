# tests/test_prompt_service.py
import unittest
from unittest.mock import patch, MagicMock

import requests

from prompt_service import PromptService, PromptConfig


class TestBuildPrompt(unittest.TestCase):
    def setUp(self) -> None:
        self.service = PromptService(api_base_url="http://example.com")

    def test_build_prompt_neutral_basic(self):
        user_input = "오늘 날씨 어때?"
        prompt = self.service.build_prompt(user_input, tone="neutral")

        self.assertIn("[tone=neutral]", prompt)
        self.assertIn("오늘 날씨 어때?", prompt)
        self.assertIn("You are a helpful assistant", prompt)

    def test_build_prompt_casual_tone(self):
        user_input = "밥 뭐 먹을까?"
        prompt = self.service.build_prompt(user_input, tone="casual")

        self.assertIn("[tone=casual]", prompt)
        self.assertIn("밥 뭐 먹을까?", prompt)
        self.assertIn("friendly assistant", prompt)

    def test_build_prompt_formal_tone(self):
        user_input = "회의 일정을 조율해 주세요."
        prompt = self.service.build_prompt(user_input, tone="formal")

        self.assertIn("[tone=formal]", prompt)
        self.assertIn("회의 일정을 조율해 주세요.", prompt)
        self.assertIn("professional assistant", prompt)

    def test_build_prompt_invalid_tone_falls_back_to_default(self):
        cfg = PromptConfig(default_tone="neutral")
        service = PromptService(api_base_url="http://example.com", config=cfg)

        user_input = "톤이 이상하게 들어왔을 때"
        # 지원하지 않는 tone
        prompt = service.build_prompt(user_input, tone="weird-tone")

        # default_tone 인 neutral 로 떨어지는지 확인
        self.assertIn("[tone=neutral]", prompt)
        self.assertIn("톤이 이상하게 들어왔을 때", prompt)

    def test_build_prompt_empty_input_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.service.build_prompt("", tone="neutral")

        with self.assertRaises(ValueError):
            self.service.build_prompt("   ", tone="casual")


class TestCallLLMApi(unittest.TestCase):
    def setUp(self) -> None:
        self.service = PromptService(api_base_url="http://example.com", api_key="test-key")

    def test_call_llm_api_empty_prompt_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.service.call_llm_api("")

        with self.assertRaises(ValueError):
            self.service.call_llm_api("   ")

    @patch("prompt_service.requests.post")
    def test_call_llm_api_success(self, mock_post: MagicMock):
        # 1) mock 응답 객체 설정
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"result": "  Hello, world!  "}
        mock_post.return_value = mock_response

        # 2) 실제 함수 호출
        result = self.service.call_llm_api("test prompt")

        # 3) 결과 확인
        self.assertEqual(result, "Hello, world!")  # strip 된 결과
        mock_post.assert_called_once()

        # 호출 시 전달된 URL / headers / payload 도 검사 가능
        args, kwargs = mock_post.call_args
        self.assertIn("/v1/completions", args[0])  # url
        self.assertEqual(kwargs["json"]["prompt"], "test prompt")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")

    @patch("prompt_service.requests.post")
    def test_call_llm_api_http_error_status(self, mock_post: MagicMock):
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.json.return_value = {"result": "server error"}
        mock_post.return_value = mock_response

        with self.assertRaises(RuntimeError) as cm:
            self.service.call_llm_api("test prompt")

        self.assertIn("LLM API returned error status", str(cm.exception))

    @patch("prompt_service.requests.post")
    def test_call_llm_api_network_error(self, mock_post: MagicMock):
        # requests.post 가 네트워크 예외를 던지는 상황을 가정
        mock_post.side_effect = requests.RequestException("connection failed")

        with self.assertRaises(RuntimeError) as cm:
            self.service.call_llm_api("test prompt")

        self.assertIn("Request to LLM API failed", str(cm.exception))

    @patch("prompt_service.requests.post")
    def test_call_llm_api_empty_result_raises(self, mock_post: MagicMock):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"result": "   "}
        mock_post.return_value = mock_response

        with self.assertRaises(RuntimeError) as cm:
            self.service.call_llm_api("test prompt")

        self.assertIn("empty result", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)