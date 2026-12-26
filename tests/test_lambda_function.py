"""Unit tests for the Alexa Gemini skill Lambda handler and interaction model."""

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
LAMBDA_DIR = REPO_ROOT / "lambda"
INTERACTION_MODEL_PATH = REPO_ROOT / "interactionModels" / "custom" / "en-US.json"

if str(LAMBDA_DIR) not in sys.path:
    sys.path.insert(0, str(LAMBDA_DIR))

import lambda_function  # noqa: E402


def make_alexa_event(request: dict, session_attributes: dict = None) -> dict:
    """Build a minimal valid Alexa request envelope for end-to-end lambda_handler calls."""
    return {
        "version": "1.0",
        "session": {
            "new": request.get("type") == "LaunchRequest",
            "sessionId": "amzn1.echo-api.session.test-session",
            "application": {"applicationId": "amzn1.ask.skill.test-skill"},
            "attributes": dict(session_attributes or {}),
            "user": {"userId": "amzn1.ask.account.test-user"},
        },
        "context": {
            "System": {
                "application": {"applicationId": "amzn1.ask.skill.test-skill"},
                "user": {"userId": "amzn1.ask.account.test-user"},
                "device": {"deviceId": "amzn1.ask.device.test-device", "supportedInterfaces": {}},
            }
        },
        "request": {
            "requestId": "amzn1.echo-api.request.test-request",
            "timestamp": "2026-12-26T12:00:00Z",
            "locale": "en-US",
            **request,
        },
    }


def make_chat_event(query, session_attributes: dict = None) -> dict:
    slot = {"name": "query"}
    if query is not None:
        slot["value"] = query
    return make_alexa_event(
        {
            "type": "IntentRequest",
            "intent": {
                "name": "ChatIntent",
                "confirmationStatus": "NONE",
                "slots": {"query": slot},
            },
        },
        session_attributes=session_attributes,
    )


def make_intent_event(intent_name: str, session_attributes: dict = None) -> dict:
    return make_alexa_event(
        {
            "type": "IntentRequest",
            "intent": {"name": intent_name, "confirmationStatus": "NONE"},
        },
        session_attributes=session_attributes,
    )


def mock_http_response(status_code: int = 200, json_data=None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    if isinstance(json_data, Exception):
        resp.json.side_effect = json_data
    else:
        resp.json.return_value = json_data
    return resp


def gemini_ok_payload(text: str, extra_parts: list = None) -> dict:
    parts = list(extra_parts or []) + [{"text": text}]
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]}


class TestInteractionModel(unittest.TestCase):
    """Verify the en-US interaction model follows option 7a rules."""

    def test_search_query_and_carrier_phrases(self):
        data = json.loads(INTERACTION_MODEL_PATH.read_text(encoding="utf-8"))
        intents = {i["name"]: i for i in data["interactionModel"]["languageModel"]["intents"]}

        for required in (
            "AMAZON.CancelIntent",
            "AMAZON.HelpIntent",
            "AMAZON.StopIntent",
            "AMAZON.NavigateHomeIntent",
            "AMAZON.FallbackIntent",
            "ResetChatIntent",
            "ChatIntent",
        ):
            self.assertIn(required, intents)

        chat_intent = intents["ChatIntent"]
        slots = {s["name"]: s["type"] for s in chat_intent["slots"]}
        self.assertEqual(slots.get("query"), "AMAZON.SearchQuery")

        samples = chat_intent["samples"]
        self.assertTrue(samples)
        for sample in samples:
            self.assertIn("{query}", sample)
            carrier = sample.replace("{query}", "").strip()
            self.assertTrue(carrier, f"Sample {sample!r} must include a carrier phrase")

        self.assertTrue(intents["ResetChatIntent"]["samples"])


class TestSanitizationAndHelpers(unittest.TestCase):
    """Unit tests for Markdown stripping, SSML escaping, truncation, and history trimming."""

    def test_strip_markdown_and_ssml_escape(self):
        raw = (
            "## Summary\n"
            "- **AT&T** uses `5G_network` & fiber.\n"
            "- Check [the docs](https://example.com) where x < 5 and y > 2.\n"
            "```python\nprint('hi')\n```"
        )
        speech = lambda_function.sanitize_for_speech(raw)
        self.assertNotIn("**", speech)
        self.assertNotIn("##", speech)
        self.assertNotIn("https://example.com", speech)
        self.assertNotIn("```", speech)
        self.assertIn("5G_network", speech)
        self.assertIn("AT&amp;T", speech)
        self.assertIn("x &lt; 5 and y &gt; 2", speech)

    def test_truncation_happens_before_xml_escaping(self):
        raw = "A & B. " * 30
        speech = lambda_function.sanitize_for_speech(raw, max_chars=50)
        self.assertNotRegex(speech, r"&(?!amp;|lt;|gt;)")
        self.assertTrue(speech.endswith("."))

    def test_empty_after_markdown_strip_returns_fallback(self):
        self.assertIn("did not receive a readable response", lambda_function.sanitize_for_speech("***"))

    def test_trim_history_turn_and_byte_limits(self):
        history = []
        for idx in range(5):
            history.append({"role": "user", "parts": [{"text": f"question {idx}"}]})
            history.append({"role": "model", "parts": [{"text": f"answer {idx}"}]})

        trimmed = lambda_function.trim_history(history, max_turns=2)
        self.assertEqual(len(trimmed), 4)
        self.assertEqual(trimmed[0]["role"], "user")
        self.assertEqual(trimmed[0]["parts"][0]["text"], "question 3")
        self.assertEqual(trimmed[-1]["parts"][0]["text"], "answer 4")

        byte_trimmed = lambda_function.trim_history(history, max_turns=5, max_bytes=120)
        self.assertLessEqual(len(json.dumps(byte_trimmed).encode("utf-8")), 120)
        if byte_trimmed:
            self.assertEqual(byte_trimmed[0]["role"], "user")


class TestLambdaHandlers(unittest.TestCase):
    """End-to-end handler tests with mocked Gemini HTTP responses."""

    BASE_ENV = {
        "GOOGLE_API_KEY": "test-secret-key",
        "GEMINI_MODEL": "gemini-3.8-flash",
        "GEMINI_THINKING_LEVEL": "low",
        "GEMINI_MAX_OUTPUT_TOKENS": "300",
        "GEMINI_TIMEOUT_SECONDS": "6.5",
        "MAX_HISTORY_TURNS": "2",
        "ENABLE_GOOGLE_SEARCH": "false",
    }

    def test_launch_does_not_call_gemini_and_resets_history(self):
        event = make_alexa_event(
            {"type": "LaunchRequest"},
            session_attributes={"history": [{"role": "user", "parts": [{"text": "stale"}]}]},
        )
        with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
            lambda_function.http_session, "post"
        ) as mock_post:
            result = lambda_function.lambda_handler(event, {})

        mock_post.assert_not_called()
        self.assertEqual(result["sessionAttributes"]["history"], [])
        self.assertIn("Gemini assistant", result["response"]["outputSpeech"]["ssml"])
        self.assertIn("reprompt", result["response"])

    def test_multi_turn_session_isolation_and_window_cap(self):
        with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
            lambda_function.http_session, "post"
        ) as mock_post:
            mock_post.side_effect = [
                mock_http_response(200, gemini_ok_payload("Paris is the capital of France.")),
                mock_http_response(200, gemini_ok_payload("About 2.1 million people live there.")),
                mock_http_response(200, gemini_ok_payload("The Seine river runs through it.")),
                mock_http_response(200, gemini_ok_payload("Tokyo is in Japan.")),
            ]

            # Turn 1 (Session A)
            res1 = lambda_function.lambda_handler(make_chat_event("capital of France"), {})
            url, kwargs = mock_post.call_args_list[0].args[0], mock_post.call_args_list[0].kwargs
            self.assertEqual(
                url,
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent",
            )
            self.assertNotIn("test-secret-key", url)
            self.assertEqual(kwargs["headers"]["x-goog-api-key"], "test-secret-key")
            self.assertEqual(kwargs["timeout"], 6.5)
            self.assertIn("systemInstruction", kwargs["json"])
            self.assertEqual(
                kwargs["json"]["generationConfig"],
                {"maxOutputTokens": 300, "thinkingConfig": {"thinkingLevel": "low"}},
            )
            self.assertNotIn("tools", kwargs["json"])
            self.assertEqual(len(kwargs["json"]["contents"]), 1)
            self.assertIn("Paris", res1["response"]["outputSpeech"]["ssml"])

            # Turn 2 (Session A) carries Turn 1 history
            res2 = lambda_function.lambda_handler(
                make_chat_event("what is its population", res1["sessionAttributes"]), {}
            )
            turn2_contents = mock_post.call_args_list[1].kwargs["json"]["contents"]
            self.assertEqual(len(turn2_contents), 3)
            self.assertEqual(turn2_contents[0]["parts"][0]["text"], "capital of France")
            self.assertEqual(turn2_contents[2]["parts"][0]["text"], "what is its population")
            self.assertEqual(len(res2["sessionAttributes"]["history"]), 4)

            # Turn 3 (Session A) caps history at MAX_HISTORY_TURNS=2 (4 messages)
            res3 = lambda_function.lambda_handler(
                make_chat_event("what river runs through it", res2["sessionAttributes"]), {}
            )
            saved_history = res3["sessionAttributes"]["history"]
            self.assertEqual(len(saved_history), 4)
            self.assertEqual(saved_history[0]["parts"][0]["text"], "what is its population")
            self.assertEqual(saved_history[-1]["parts"][0]["text"], "The Seine river runs through it.")

            # Separate Session B starts completely isolated (empty history)
            lambda_function.lambda_handler(make_chat_event("where is Tokyo"), {})
            session_b_contents = mock_post.call_args_list[3].kwargs["json"]["contents"]
            self.assertEqual(len(session_b_contents), 1)
            self.assertEqual(session_b_contents[0]["parts"][0]["text"], "where is Tokyo")

    def test_google_search_grounding_and_thinking_disabled(self):
        env = {
            **self.BASE_ENV,
            "ENABLE_GOOGLE_SEARCH": "true",
            "GEMINI_THINKING_LEVEL": "none",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
        }
        with patch.dict(os.environ, env, clear=True), patch.object(
            lambda_function.http_session, "post", return_value=mock_http_response(200, gemini_ok_payload("Sunny."))
        ) as mock_post:
            lambda_function.lambda_handler(make_chat_event("weather in Seattle"), {})

        call_url = mock_post.call_args.args[0]
        payload = mock_post.call_args.kwargs["json"]
        self.assertIn("gemini-3.5-flash-lite:generateContent", call_url)
        self.assertEqual(payload["tools"], [{"googleSearch": {}}])
        self.assertNotIn("thinkingConfig", payload["generationConfig"])

    def test_thought_parts_ignored_and_ssml_escaped(self):
        response_payload = gemini_ok_payload(
            "**AT&T** is <great>!",
            extra_parts=[{"thought": True, "text": "internal chain of thought"}],
        )
        with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
            lambda_function.http_session, "post", return_value=mock_http_response(200, response_payload)
        ):
            res = lambda_function.lambda_handler(make_chat_event("tell me about AT&T"), {})

        ssml = res["response"]["outputSpeech"]["ssml"]
        self.assertNotIn("internal chain of thought", ssml)
        self.assertIn("AT&amp;T is &lt;great&gt;!", ssml)

    def test_failed_call_does_not_corrupt_history(self):
        initial_history = [
            {"role": "user", "parts": [{"text": "hi"}]},
            {"role": "model", "parts": [{"text": "hello"}]},
        ]
        with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
            lambda_function.http_session, "post", side_effect=requests.exceptions.Timeout()
        ):
            res = lambda_function.lambda_handler(
                make_chat_event("slow question", {"history": initial_history}), {}
            )

        self.assertIn("took too long", res["response"]["outputSpeech"]["ssml"])
        self.assertEqual(res["sessionAttributes"]["history"], initial_history)

    def test_http_errors_and_safety_blocks(self):
        cases = [
            (mock_http_response(429, text="quota"), "busy right now"),
            (mock_http_response(403, text="forbidden"), "API key configuration"),
            (mock_http_response(500, text="server error"), "error from Gemini"),
            (mock_http_response(200, ValueError("bad json")), "unreadable response"),
            (mock_http_response(200, {"promptFeedback": {"blockReason": "SAFETY"}}), "can't answer"),
            (
                mock_http_response(200, {"candidates": [{"finishReason": "SAFETY", "content": {"parts": []}}]}),
                "can't answer",
            ),
            (mock_http_response(200, {"candidates": []}), "did not receive a response"),
        ]
        for mock_resp, expected_phrase in cases:
            with self.subTest(expected=expected_phrase):
                with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
                    lambda_function.http_session, "post", return_value=mock_resp
                ):
                    res = lambda_function.lambda_handler(make_chat_event("test"), {})
                self.assertIn(expected_phrase, res["response"]["outputSpeech"]["ssml"])

    def test_missing_api_key_does_not_call_network(self):
        env = {**self.BASE_ENV, "GOOGLE_API_KEY": ""}
        with patch.dict(os.environ, env, clear=True), patch.object(
            lambda_function.http_session, "post"
        ) as mock_post:
            res = lambda_function.lambda_handler(make_chat_event("hello"), {})

        mock_post.assert_not_called()
        self.assertIn("not configured", res["response"]["outputSpeech"]["ssml"])

    def test_empty_query_slot_reprompts_without_calling_gemini(self):
        with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
            lambda_function.http_session, "post"
        ) as mock_post:
            res = lambda_function.lambda_handler(make_chat_event(None), {})

        mock_post.assert_not_called()
        self.assertIn("didn't catch your question", res["response"]["outputSpeech"]["ssml"])
        self.assertIn("reprompt", res["response"])

    def test_reset_help_fallback_stop_and_session_ended(self):
        history = {"history": [{"role": "user", "parts": [{"text": "old"}]}]}

        reset_res = lambda_function.lambda_handler(make_intent_event("ResetChatIntent", history), {})
        self.assertEqual(reset_res["sessionAttributes"]["history"], [])
        self.assertIn("cleared our conversation", reset_res["response"]["outputSpeech"]["ssml"])
        self.assertIn("reprompt", reset_res["response"])

        help_res = lambda_function.lambda_handler(make_intent_event("AMAZON.HelpIntent"), {})
        self.assertIn("start over", help_res["response"]["outputSpeech"]["ssml"])
        self.assertIn("reprompt", help_res["response"])

        fallback_res = lambda_function.lambda_handler(make_intent_event("AMAZON.FallbackIntent"), {})
        self.assertIn("didn't catch that", fallback_res["response"]["outputSpeech"]["ssml"])
        self.assertIn("reprompt", fallback_res["response"])

        for exit_intent in ("AMAZON.StopIntent", "AMAZON.CancelIntent", "AMAZON.NavigateHomeIntent"):
            exit_res = lambda_function.lambda_handler(make_intent_event(exit_intent), {})
            self.assertIn("Goodbye!", exit_res["response"]["outputSpeech"]["ssml"])
            self.assertNotIn("reprompt", exit_res["response"])
            self.assertTrue(exit_res["response"]["shouldEndSession"])

        ended_res = lambda_function.lambda_handler(
            make_alexa_event({"type": "SessionEndedRequest", "reason": "USER_INITIATED"}), {}
        )
        self.assertNotIn("outputSpeech", ended_res["response"])
        self.assertNotIn("reprompt", ended_res["response"])

    def test_network_error_and_invalid_env_defaults(self):
        env = {
            **self.BASE_ENV,
            "GEMINI_MAX_OUTPUT_TOKENS": "not-an-int",
            "GEMINI_TIMEOUT_SECONDS": "bad-float",
        }
        with patch.dict(os.environ, env, clear=True), patch.object(
            lambda_function.http_session, "post", side_effect=requests.exceptions.ConnectionError("offline")
        ) as mock_post:
            res = lambda_function.lambda_handler(make_chat_event("hello"), {})

        self.assertEqual(mock_post.call_args.kwargs["timeout"], lambda_function.DEFAULT_TIMEOUT_SECONDS)
        self.assertEqual(
            mock_post.call_args.kwargs["json"]["generationConfig"]["maxOutputTokens"],
            lambda_function.DEFAULT_MAX_OUTPUT_TOKENS,
        )
        self.assertIn("trouble reaching Gemini", res["response"]["outputSpeech"]["ssml"])

    def test_slot_value_v2_and_catch_all_exception(self):
        event = make_alexa_event(
            {
                "type": "IntentRequest",
                "intent": {
                    "name": "ChatIntent",
                    "confirmationStatus": "NONE",
                    "slots": {
                        "query": {
                            "name": "query",
                            "slotValue": {"type": "Simple", "value": "how rainbows form"},
                        }
                    },
                },
            }
        )
        with patch.dict(os.environ, self.BASE_ENV, clear=True), patch.object(
            lambda_function.http_session, "post", return_value=mock_http_response(200, gemini_ok_payload("Sunlight refracts in raindrops."))
        ) as mock_post:
            res = lambda_function.lambda_handler(event, {})

        self.assertEqual(mock_post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"], "how rainbows form")
        self.assertIn("Sunlight refracts", res["response"]["outputSpeech"]["ssml"])

        # Trigger CatchAllExceptionHandler via an unhandled intent name
        err_res = lambda_function.lambda_handler(make_intent_event("UnknownCustomIntent"), {})
        self.assertIn("had trouble", err_res["response"]["outputSpeech"]["ssml"])
        self.assertIn("reprompt", err_res["response"])


if __name__ == "__main__":
    unittest.main()
