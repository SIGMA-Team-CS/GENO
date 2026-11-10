"""Tests for the LLM intent parser (requests is mocked)."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from geno.agent.langchain_agent import GenoLangChainAgent
from geno.config import LLMConfig, OPENROUTER_BASE_URL, load_config
from geno.nlu.intent import Intent
from geno.nlu.parser import LLMIntentParser


class _FakeResponse:
    def __init__(self, status_code, content_str):
        self.status_code = status_code
        self.text = json.dumps({"choices": [{"message": {"content": content_str}}]})

    def json(self):
        return json.loads(self.text)


def _llm_payload(content_str: str) -> str:
    return json.dumps({"choices": [{"message": {"content": content_str}}]})


class TestLLMIntentParser(unittest.TestCase):
    def _parser(self, responses):
        session = MagicMock()
        session.post.side_effect = [_FakeResponse(200, r) for r in responses]
        return LLMIntentParser(LLMConfig(api_key="test-key"), session=session), session

    def test_app_open(self):
        parser, _ = self._parser(['{"name": "app.open", "entities": {"app_name": "firefox"}, "confidence": 0.9}'])
        intent = parser.parse("open firefox")
        self.assertEqual(intent.name, "app.open")
        self.assertEqual(intent.entities, {"app_name": "firefox"})
        self.assertFalse(intent.requires_confirmation)

    def test_unknown_when_unsure(self):
        parser, _ = self._parser(['{"name": "unknown", "entities": {}, "confidence": 0.3}'])
        intent = parser.parse("blah blah xyzzy")
        self.assertEqual(intent.name, "unknown")

    def test_bad_json_falls_back_to_unknown(self):
        parser, _ = self._parser(["not json at all"])
        intent = parser.parse("whatever")
        self.assertEqual(intent.name, "unknown")

    def test_disallowed_name_becomes_unknown(self):
        parser, _ = self._parser(['{"name": "delete everything", "entities": {}, "confidence": 0.9}'])
        intent = parser.parse("delete everything")
        self.assertEqual(intent.name, "unknown")
        self.assertLessEqual(intent.confidence, 0.2)

    def test_no_api_key_returns_unknown(self):
        parser = LLMIntentParser(LLMConfig(api_key=""))
        # Gibberish that matches no fallback pattern -> unknown
        intent = parser.parse("xqzzt plover fnord")
        self.assertEqual(intent.name, "unknown")

    def test_no_api_key_uses_fallback(self):
        parser = LLMIntentParser(LLMConfig(api_key=""))
        intent = parser.parse("open firefox")
        self.assertEqual(intent.name, "app.open")
        self.assertEqual(intent.entities, {"app_name": "firefox"})

    def test_volume_set_entities(self):
        parser, _ = self._parser(['{"name": "volume.set", "entities": {"level": 50}, "confidence": 0.95}'])
        intent = parser.parse("set volume to 50 percent")
        self.assertEqual(intent.name, "volume.set")
        self.assertEqual(intent.entities["level"], 50)
        self.assertFalse(intent.requires_confirmation)

    def test_code_fence_tolerated(self):
        parser, _ = self._parser(['```json\n{"name": "media.play", "entities": {}, "confidence": 0.9}\n```'])
        intent = parser.parse("play music")
        self.assertEqual(intent.name, "media.play")

    def test_langchain_runnable_json_output(self):
        fake_llm = RunnableLambda(
            lambda _prompt: AIMessage(content='{"name": "app.open", "entities": {"app_name": "terminal"}, "confidence": 0.92}')
        )
        parser = LLMIntentParser(LLMConfig(api_key="test-key"), llm=fake_llm, bind_tools=False)
        intent = parser.parse("open terminal")
        self.assertEqual(intent.name, "app.open")
        self.assertEqual(intent.entities, {"app_name": "terminal"})

    def test_langchain_tool_call_output(self):
        fake_llm = RunnableLambda(
            lambda _prompt: AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "close_app",
                        "args": {"app_name": "firefox"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        )
        agent = GenoLangChainAgent(LLMConfig(api_key="test-key"), llm=fake_llm)
        parser = LLMIntentParser(LLMConfig(api_key="test-key"), agent=agent)
        intent = parser.parse("close firefox")
        self.assertEqual(intent.name, "app.close")
        self.assertEqual(intent.entities, {"app_name": "firefox"})
        self.assertTrue(intent.requires_confirmation)

    def test_openrouter_key_auto_detects_base_url(self):
        cfg = load_config({"GENO_LLM_API_KEY": "sk-or-v1-test123"})
        self.assertEqual(cfg.llm.base_url, OPENROUTER_BASE_URL)


if __name__ == "__main__":
    unittest.main()
