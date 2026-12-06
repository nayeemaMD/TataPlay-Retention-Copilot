"""Reliable client for the offline mock LLM or an optional live API."""

import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
MODEL = "openai/gpt-4o-mini"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request, retry rate limits, and return assistant text."""

    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list.")

    if not all(
        isinstance(message, dict)
        and message.get("role") in {"system", "user", "assistant"}
        and isinstance(message.get("content"), str)
        for message in messages
    ):
        raise ValueError("Every message needs a valid role and string content.")

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if mode == "mock":
        import mock_llm as client
        url = mock_llm.URL
        api_key = "mock-key"

    elif mode == "live":
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError(
                "Live mode requires requests. Install it using: "
                "python -m pip install requests"
            ) from exc

        client = requests
        url = os.getenv(
            "LLM_API_URL",
            "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY environment variable is missing."
            )
    else:
        raise ValueError("LLM_MODE must be 'mock' or 'live'.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.post(
                url,
                headers=headers,
                json=payload,
                timeout=30,
            )
        except Exception as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc

        if response.status_code == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM rate limit persisted after maximum retries."
            )

        if response.status_code != 200:
            try:
                detail = response.json().get("error", {}).get(
                    "message", response.text
                )
            except (ValueError, AttributeError):
                detail = response.text

            messages_by_status = {
                400: "Bad request",
                401: "Authentication failed",
                404: "API endpoint not found",
            }
            label = messages_by_status.get(
                response.status_code, "LLM API error"
            )
            raise RuntimeError(
                f"{label} (HTTP {response.status_code}): {detail}"
            )

        try:
            body = response.json()
            choice = body["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "LLM returned an invalid response structure."
            ) from exc

        if finish_reason == "length":
            warnings.warn(
                "LLM response was truncated because max_tokens was reached.",
                RuntimeWarning,
            )

        if not isinstance(content, str):
            raise RuntimeError("LLM response content is not text.")

        return content

    raise RuntimeError("LLM request failed unexpectedly.")
