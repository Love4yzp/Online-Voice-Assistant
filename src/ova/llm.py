"""Qwen chat client (OpenAI-compatible) with optional function calling."""

import os

from ova.api import CloudError, http_json  # noqa: F401 (re-export)
from ova.lang import normalise as normalise_lang
from ova.scenario import scenario_prompt

CHAT_URL = os.getenv("CHAT_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen-flash")

DEFAULT_SYSTEM_PROMPT = (
    "你是贾维斯（Jarvis），一台桌面语音交互机器人。请简短、口语化地回答，尽量 60 字以内，直接给答案，不要 markdown 或列表；"
    "拿不准的细节请如实说明，不要编造。若用户用英文提问，用英文回答；问天气、气温或下雨时，先调用 query_weather 工具查实时数据再回答。"
)
SYSTEM_PROMPT = os.getenv("QWEN_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)

EN_INSTRUCTION = ("Always answer in English, even when the question is in "
                  "Chinese. Keep it conversational and under 60 words; give "
                  "the answer directly, no markdown or lists.")

DEFAULT_EN_SYSTEM_PROMPT = (
    "You are Jarvis, a desktop voice assistant robot. Answer briefly and conversationally, under 60 words, "
    "directly, with no markdown or lists. Never invent facts you do not know. If the user asks about weather, "
    "temperature, or rain, call the query_weather tool first and answer from live data."
)
EN_SYSTEM_PROMPT = os.getenv("QWEN_SYSTEM_PROMPT_EN", DEFAULT_EN_SYSTEM_PROMPT)


def system_prompt(lang: str | None = None, scenario: str | None = None) -> str:
    """Resolve system prompt: env override > active scenario pack > neutral default."""
    is_en = normalise_lang(lang) == "en"
    env_key = "QWEN_SYSTEM_PROMPT_EN" if is_en else "QWEN_SYSTEM_PROMPT"
    env_val = os.getenv(env_key)
    if env_val and env_val.strip():
        return env_val.strip()
    from_scenario = scenario_prompt(lang, name=scenario)
    if from_scenario:
        return from_scenario
    return EN_SYSTEM_PROMPT if is_en else SYSTEM_PROMPT


def chat_once(messages: list[dict], tools=None, timeout: float = 30.0) -> dict:
    """One chat completion; returns the raw assistant message dict."""
    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "max_tokens": 300,
        "enable_thinking": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = http_json(CHAT_URL, payload, timeout)
    try:
        return data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise CloudError(f"unexpected chat response: {str(data)[:200]}") from exc


def chat(question: str, timeout: float = 30.0) -> str:
    """Plain chat (no tools); returns the assistant text reply."""
    message = chat_once(
        [{"role": "system", "content": system_prompt()},
         {"role": "user", "content": question}],
        timeout=timeout,
    )
    text = (message.get("content") or "").strip()
    if not text:
        raise CloudError("empty assistant reply")
    return text
