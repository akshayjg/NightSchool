"""One way to ask either model.

ask(model, job, message) sends the job's system prompt and JSON schema to Gemini or to Ollama
(picked by the model name), at temperature 0, and returns (parsed answer or None, raw text).
"""

import json
import time

from src import config, desk

_gemini_client = None
_last_gemini_call = 0.0


def is_gemini(model: str) -> bool:
    return model.startswith("gemini")


def ask(model: str, job: str, message: str) -> tuple[dict | None, str]:
    raw = _ask_gemini(model, job, message) if is_gemini(model) else _ask_ollama(model, job, message)
    try:
        answer = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        answer = None
    return answer, raw


# --- Gemini ------------------------------------------------------------------------
def _gemini():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=config.gemini_api_key())
    return _gemini_client


def _throttle():
    """Stay under the free tier's requests-per-minute limit."""
    global _last_gemini_call
    gap = 60.0 / config.GEMINI_RPM
    wait = _last_gemini_call + gap - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_gemini_call = time.monotonic()


def _ask_gemini(model: str, job: str, message: str) -> str:
    from google.genai import errors, types

    cfg = types.GenerateContentConfig(
        system_instruction=desk.SYSTEM_PROMPTS[job] + desk.TEACHER_NOTES.get(job, ""),
        temperature=0,
        response_mime_type="application/json",
        response_json_schema=desk.SCHEMAS[job],
    )
    for attempt in range(config.GEMINI_MAX_RETRIES):
        _throttle()
        try:
            response = _gemini().models.generate_content(model=model, contents=message, config=cfg)
            return response.text or ""
        except errors.APIError as e:
            retryable = e.code in (429, 500, 503)
            if not retryable or attempt == config.GEMINI_MAX_RETRIES - 1:
                raise
            wait = min(60, 5 * 2 ** attempt)
            print(f"    gemini said {e.code}, waiting {wait}s and trying again")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# --- Ollama ------------------------------------------------------------------------
_no_thinking_switch: set[str] = set()   # models that refuse the think option


def _ask_ollama(model: str, job: str, message: str) -> str:
    import ollama

    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": desk.SYSTEM_PROMPTS[job]},
            {"role": "user", "content": message},
        ],
        format=desk.SCHEMAS[job],
        # Greedy and plain: same answer every time, no penalties bending short JSON.
        options={"temperature": 0, "presence_penalty": 0},
    )
    try:
        if model in _no_thinking_switch:
            response = ollama.chat(**kwargs)
        else:
            try:
                # Qwen3.5 thinks before answering by default in Ollama; a one-line JSON answer needs none.
                response = ollama.chat(**kwargs, think=False)
            except ollama.ResponseError as e:
                if "think" not in str(e).lower():
                    raise
                _no_thinking_switch.add(model)
                response = ollama.chat(**kwargs)
    except ConnectionError as e:
        raise SystemExit("Ollama is not running. Start the Ollama app, then try again.") from e
    return response.message.content or ""
