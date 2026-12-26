# -*- coding: utf-8 -*-

"""Alexa Skill Lambda handler integrating Amazon Alexa with the Google Gemini REST API."""

from dataclasses import dataclass
import json
import logging
import os
import re
from xml.sax.saxutils import escape as xml_escape

import ask_sdk_core.utils as ask_utils
from ask_sdk_core.dispatch_components import (
    AbstractExceptionHandler,
    AbstractRequestHandler,
)
from ask_sdk_core.handler_input import HandlerInput
from ask_sdk_core.skill_builder import SkillBuilder
from ask_sdk_model import Response
from dotenv import load_dotenv
import requests

# Load environment variables from lambda/.env (Alexa-hosted layout) and fallback CWD.
_LAMBDA_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_LAMBDA_ENV_PATH)
load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
HISTORY_KEY = "history"

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_MAX_OUTPUT_TOKENS = 300
DEFAULT_TIMEOUT_SECONDS = 6.5
DEFAULT_MAX_HISTORY_TURNS = 10
DEFAULT_MAX_SPEECH_CHARS = 1200
MAX_HISTORY_BYTES = 12000

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant on Amazon Alexa. "
    "Respond in clear, natural spoken English. "
    "Keep answers concise (1 to 3 short sentences unless asked for more detail). "
    "Do not use Markdown, bullet points, numbered lists, asterisks, emojis, code blocks, or URLs."
)

BLOCKED_FINISH_REASONS = {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII", "BLOCKLIST"}

# Reuse a single HTTP session across warm Lambda invocations for TLS connection pooling.
http_session = requests.Session()
http_session.headers.update({"Content-Type": "application/json"})


@dataclass(frozen=True)
class GeminiConfig:
    """Runtime configuration loaded from environment variables."""

    api_key: str
    model: str
    thinking_level: str
    max_output_tokens: int
    timeout_seconds: float
    max_history_turns: int
    max_speech_chars: int
    enable_google_search: bool
    system_prompt: str


class GeminiError(Exception):
    """Raised when a Gemini API call fails with a user-facing spoken message."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


def _get_env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d", name, raw, default)
        return default
    return max(minimum, value)


def _get_env_float(name: str, default: float, minimum: float = 0.1) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %.1f", name, raw, default)
        return default
    return max(minimum, value)


def _get_env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config() -> GeminiConfig:
    """Build current runtime configuration from environment variables."""
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    thinking_level = (
        os.getenv("GEMINI_THINKING_LEVEL")
        if os.getenv("GEMINI_THINKING_LEVEL") is not None
        else DEFAULT_THINKING_LEVEL
    ).strip().lower()
    system_prompt = (os.getenv("SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT).strip() or DEFAULT_SYSTEM_PROMPT

    return GeminiConfig(
        api_key=api_key,
        model=model,
        thinking_level=thinking_level,
        max_output_tokens=_get_env_int("GEMINI_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS),
        timeout_seconds=_get_env_float("GEMINI_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS),
        max_history_turns=_get_env_int("MAX_HISTORY_TURNS", DEFAULT_MAX_HISTORY_TURNS),
        max_speech_chars=_get_env_int("MAX_SPEECH_CHARS", DEFAULT_MAX_SPEECH_CHARS, minimum=100),
        enable_google_search=_get_env_bool("ENABLE_GOOGLE_SEARCH", False),
        system_prompt=system_prompt,
    )


def build_gemini_payload(contents: list, config: GeminiConfig) -> dict:
    """Construct a Gemini v1beta generateContent request payload."""
    generation_config = {
        "maxOutputTokens": config.max_output_tokens,
    }
    if config.thinking_level and config.thinking_level not in {"none", "off"}:
        generation_config["thinkingConfig"] = {
            "thinkingLevel": config.thinking_level,
        }

    payload = {
        "systemInstruction": {
            "parts": [{"text": config.system_prompt}],
        },
        "contents": contents,
        "generationConfig": generation_config,
    }
    if config.enable_google_search:
        payload["tools"] = [{"googleSearch": {}}]
    return payload


def extract_reply_text(response_data: dict):
    """Extract spoken reply text from Gemini's JSON response.

    Returns a tuple of (text, error_kind), where error_kind is None on success
    or one of "blocked" / "empty".
    """
    if not isinstance(response_data, dict):
        return None, "empty"

    prompt_feedback = response_data.get("promptFeedback")
    if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
        return None, "blocked"

    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return None, "empty"

    candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    content = candidate.get("content") if isinstance(candidate.get("content"), dict) else {}
    parts = content.get("parts") if isinstance(content.get("parts"), list) else []

    text_chunks = [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and not part.get("thought")
        and isinstance(part.get("text"), str)
        and part["text"].strip()
    ]
    if text_chunks:
        return "\n".join(text_chunks).strip(), None

    finish_reason = candidate.get("finishReason")
    if finish_reason in BLOCKED_FINISH_REASONS:
        return None, "blocked"

    return None, "empty"


def call_gemini(contents: list, config: GeminiConfig) -> str:
    """Send conversation contents to the Gemini REST API and return raw reply text."""
    if not config.api_key:
        logger.error("GOOGLE_API_KEY is not configured")
        raise GeminiError(
            "Gemini is not configured yet. Please set your Google API key in the skill settings."
        )

    url = f"{GEMINI_API_BASE_URL}/{config.model}:generateContent"
    payload = build_gemini_payload(contents, config)

    try:
        response = http_session.post(
            url,
            json=payload,
            headers={"x-goog-api-key": config.api_key},
            timeout=config.timeout_seconds,
        )
    except requests.exceptions.Timeout:
        logger.warning("Gemini API request timed out after %.1fs", config.timeout_seconds)
        raise GeminiError(
            "That took too long to answer. Please try asking again or ask a shorter question."
        )
    except requests.exceptions.RequestException as exc:
        logger.error("Gemini API network error: %s", type(exc).__name__)
        raise GeminiError("I had trouble reaching Gemini. Please try again in a moment.")

    if response.status_code != 200:
        logger.error(
            "Gemini API returned HTTP %d: %s",
            response.status_code,
            (response.text or "")[:300],
        )
        if response.status_code == 429:
            raise GeminiError("Gemini is busy right now. Please try again in a moment.")
        if response.status_code in {401, 403}:
            raise GeminiError("There is an issue with the Gemini API key configuration.")
        raise GeminiError("I received an error from Gemini. Please try again.")

    try:
        response_data = response.json()
    except ValueError:
        logger.error("Gemini API returned invalid JSON")
        raise GeminiError("I received an unreadable response from Gemini. Please try again.")

    text, error_kind = extract_reply_text(response_data)
    if error_kind == "blocked":
        raise GeminiError("I can't answer that question. Please try asking something else.")
    if not text:
        raise GeminiError("I did not receive a response to your request. Please try again.")
    return text


def strip_markdown(text: str) -> str:
    """Remove common Markdown formatting so text sounds natural when spoken."""
    # Unwrap fenced code blocks (keeping inner content).
    cleaned = re.sub(r"```[^\n`]*\n?(.*?)```", r" \1 ", text, flags=re.DOTALL)
    # Unwrap inline code spans.
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    # Replace Markdown images ![alt](url) and links [label](url) with readable text.
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    # Remove headings, blockquotes, and bullet/list markers at line starts.
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s?", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*+•]\s+", "", cleaned)
    # Unwrap bold, italic, and strikethrough spans.
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*\n]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"~~([^~]+)~~", r"\1", cleaned)
    # Remove any leftover stray formatting asterisks.
    cleaned = cleaned.replace("*", "")
    # Collapse newlines and repeated whitespace into clean single spaces.
    return re.sub(r"\s+", " ", cleaned).strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly at a sentence or word boundary."""
    if len(text) <= max_chars:
        return text

    window = text[:max_chars]
    # Prefer cutting at the end of a completed sentence if we keep at least half the limit.
    sentence_matches = list(re.finditer(r"[.!?](?:\s|$)", window))
    if sentence_matches and sentence_matches[-1].end() >= max_chars // 2:
        return window[: sentence_matches[-1].start() + 1].strip()

    # Otherwise cut at the last word boundary and add an ellipsis.
    budget = max(1, max_chars - 3)
    cut = text[:budget]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def sanitize_for_speech(text: str, max_chars: int = DEFAULT_MAX_SPEECH_CHARS) -> str:
    """Prepare model text for safe Alexa SSML speech output."""
    plain = strip_markdown(text or "")
    if not plain:
        return "I did not receive a readable response. Please try again."
    clipped = truncate_text(plain, max_chars)
    return xml_escape(clipped)


def get_session_history(handler_input: HandlerInput) -> list:
    """Read validated multi-turn history from Alexa session attributes."""
    session_attr = handler_input.attributes_manager.session_attributes
    raw_history = session_attr.get(HISTORY_KEY)
    if not isinstance(raw_history, list):
        return []
    return [
        entry
        for entry in raw_history
        if isinstance(entry, dict)
        and entry.get("role") in {"user", "model"}
        and isinstance(entry.get("parts"), list)
    ]


def trim_history(
    history: list,
    max_turns: int,
    max_bytes: int = MAX_HISTORY_BYTES,
) -> list:
    """Keep the most recent user/model turns within turn and byte limits."""
    max_messages = max(2, max_turns * 2)
    trimmed = list(history[-max_messages:])

    # Ensure history always starts on a user turn.
    while trimmed and trimmed[0].get("role") != "user":
        trimmed.pop(0)

    # Trim oldest pairs if serialized session attributes would get too large.
    while len(trimmed) >= 2:
        encoded_size = len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8"))
        if encoded_size <= max_bytes:
            break
        trimmed = trimmed[2:]

    return trimmed


def save_session_history(
    handler_input: HandlerInput,
    history: list,
    max_turns: int,
    max_bytes: int = MAX_HISTORY_BYTES,
) -> None:
    """Persist trimmed conversation history in Alexa session attributes."""
    handler_input.attributes_manager.session_attributes[HISTORY_KEY] = trim_history(
        history, max_turns=max_turns, max_bytes=max_bytes
    )


class LaunchRequestHandler(AbstractRequestHandler):
    """Handler for Skill Launch."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return ask_utils.is_request_type("LaunchRequest")(handler_input)

    def handle(self, handler_input: HandlerInput) -> Response:
        handler_input.attributes_manager.session_attributes[HISTORY_KEY] = []
        speak_output = (
            "Hello, I'm your Gemini assistant. "
            "Ask me anything by saying, ask, followed by your question. How can I help?"
        )
        reprompt = "How can I help? Try saying, ask, followed by your question."

        return (
            handler_input.response_builder
            .speak(speak_output)
            .ask(reprompt)
            .response
        )


def _extract_query_slot(handler_input: HandlerInput) -> str:
    """Safely extract the spoken query text from the ChatIntent slot."""
    slot = ask_utils.get_slot(handler_input, "query")
    if slot is None:
        return ""
    if getattr(slot, "slot_value", None) is not None:
        values = [
            sv.value.strip()
            for sv in ask_utils.get_simple_slot_values(slot.slot_value)
            if isinstance(getattr(sv, "value", None), str) and sv.value.strip()
        ]
        if values:
            return " ".join(values)
    if isinstance(slot.value, str):
        return slot.value.strip()
    return ""


class ChatIntentHandler(AbstractRequestHandler):
    """Handler for ChatIntent."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return ask_utils.is_intent_name("ChatIntent")(handler_input)

    def handle(self, handler_input: HandlerInput) -> Response:
        query = _extract_query_slot(handler_input)
        if not query:
            speak_output = (
                "I didn't catch your question. "
                "Try saying, ask, followed by what you want to know."
            )
            return (
                handler_input.response_builder
                .speak(speak_output)
                .ask("Try saying, ask, followed by your question.")
                .response
            )

        config = load_config()
        history = get_session_history(handler_input)
        user_message = {"role": "user", "parts": [{"text": query}]}

        try:
            reply_text = call_gemini(history + [user_message], config)
        except GeminiError as err:
            return (
                handler_input.response_builder
                .speak(sanitize_for_speech(err.user_message, config.max_speech_chars))
                .ask("What else would you like to ask?")
                .response
            )

        model_message = {"role": "model", "parts": [{"text": reply_text}]}
        save_session_history(
            handler_input,
            history + [user_message, model_message],
            max_turns=config.max_history_turns,
        )

        speak_output = sanitize_for_speech(reply_text, config.max_speech_chars)
        return (
            handler_input.response_builder
            .speak(speak_output)
            .ask("What else would you like to ask?")
            .response
        )


class ResetChatIntentHandler(AbstractRequestHandler):
    """Handler for clearing the current conversation history."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return ask_utils.is_intent_name("ResetChatIntent")(handler_input)

    def handle(self, handler_input: HandlerInput) -> Response:
        handler_input.attributes_manager.session_attributes[HISTORY_KEY] = []
        speak_output = "Okay, I've cleared our conversation. What would you like to ask?"
        return (
            handler_input.response_builder
            .speak(speak_output)
            .ask("What would you like to ask?")
            .response
        )


class HelpIntentHandler(AbstractRequestHandler):
    """Handler for AMAZON.HelpIntent."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return ask_utils.is_intent_name("AMAZON.HelpIntent")(handler_input)

    def handle(self, handler_input: HandlerInput) -> Response:
        speak_output = (
            "You can ask Gemini any question by starting with ask, tell me, or explain. "
            "For example, say, ask why is the sky blue. "
            "You can also say start over to clear our chat, or stop to exit. "
            "What would you like to ask?"
        )
        return (
            handler_input.response_builder
            .speak(speak_output)
            .ask("Try saying, ask, followed by your question.")
            .response
        )


class CancelOrStopIntentHandler(AbstractRequestHandler):
    """Single handler for Cancel, Stop, and NavigateHome intents."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return (
            ask_utils.is_intent_name("AMAZON.CancelIntent")(handler_input)
            or ask_utils.is_intent_name("AMAZON.StopIntent")(handler_input)
            or ask_utils.is_intent_name("AMAZON.NavigateHomeIntent")(handler_input)
        )

    def handle(self, handler_input: HandlerInput) -> Response:
        return (
            handler_input.response_builder
            .speak("Goodbye!")
            .set_should_end_session(True)
            .response
        )


class FallbackIntentHandler(AbstractRequestHandler):
    """Handler for AMAZON.FallbackIntent when speech does not match a known intent."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return ask_utils.is_intent_name("AMAZON.FallbackIntent")(handler_input)

    def handle(self, handler_input: HandlerInput) -> Response:
        speak_output = (
            "I didn't catch that. Try starting your question with ask or tell me, "
            "like, ask why is the sky blue."
        )
        return (
            handler_input.response_builder
            .speak(speak_output)
            .ask("Try saying, ask, followed by your question.")
            .response
        )


class SessionEndedRequestHandler(AbstractRequestHandler):
    """Handler for SessionEndedRequest (must not return speech or reprompt)."""

    def can_handle(self, handler_input: HandlerInput) -> bool:
        return ask_utils.is_request_type("SessionEndedRequest")(handler_input)

    def handle(self, handler_input: HandlerInput) -> Response:
        request = getattr(handler_input.request_envelope, "request", None)
        reason = getattr(request, "reason", None)
        logger.info("Session ended with reason: %s", reason)
        return handler_input.response_builder.response


class CatchAllExceptionHandler(AbstractExceptionHandler):
    """Generic error handler to capture routing or unexpected runtime errors."""

    def can_handle(self, handler_input: HandlerInput, exception: Exception) -> bool:
        return True

    def handle(self, handler_input: HandlerInput, exception: Exception) -> Response:
        logger.error(exception, exc_info=True)

        if ask_utils.is_request_type("SessionEndedRequest")(handler_input):
            return handler_input.response_builder.response

        speak_output = "Sorry, I had trouble doing what you asked. Please try again."
        return (
            handler_input.response_builder
            .speak(speak_output)
            .ask(speak_output)
            .response
        )


sb = SkillBuilder()

sb.add_request_handler(LaunchRequestHandler())
sb.add_request_handler(ChatIntentHandler())
sb.add_request_handler(ResetChatIntentHandler())
sb.add_request_handler(HelpIntentHandler())
sb.add_request_handler(CancelOrStopIntentHandler())
sb.add_request_handler(FallbackIntentHandler())
sb.add_request_handler(SessionEndedRequestHandler())
sb.add_exception_handler(CatchAllExceptionHandler())

lambda_handler = sb.lambda_handler()
