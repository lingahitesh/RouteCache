"""
Provider adapters with usage accounting, response recording and bounded retries.

Replay requires a compatible recorded request. Failed or incomplete provider
responses are rejected before they can be used as successful answers.
"""

import os
import json
import time
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Protocol
import httpx
from app.cost import compute_cost
from app.utils.paths import get_data_dir
from app.errors import IncompleteResponseError, ProviderError, ProviderRateLimitError, ProviderTimeoutError
from app.adapters.deadline import bounded_call, effective_deadline, remaining, request_timeout
from app.adapters.generation import DEFAULT_MAX_OUTPUT_TOKENS, openai_generation_settings



# Data Structures

@dataclass
class ProviderResponse:
    """Complete record of a single LLM API call."""
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    model_name: str
    tokens_estimated: bool = False
    replayed: bool = False
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class ProviderAdapterProtocol(Protocol):
    """
    Shared interface for providers selected by configuration (FR-5.1).
    """
    def call(self, messages: list[dict], temperature: float = 0.0) -> ProviderResponse: ...


# Disk Cache for NFR-8

class ResponseDiskCache:
    """
    Writes every API call to disk as a JSON file, keyed by a hash of
    (schema version, provider endpoint, effective payload, model, messages,
    temperature). On replay, returns the cached
    response instead of calling the API.

    This is NOT the semantic cache (that's app/cache/). This is the
    response cache for reproducible experiments:
    "cache every single model output to disk from the very first API call."

    """

    def __init__(self, cache_dir: Path | None = None):
        if cache_dir is None:
            cache_dir = get_data_dir() / "recorded_outputs"
        self.cache_dir = cache_dir if isinstance(cache_dir, Path) else Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, model: str, messages: list[dict], temperature: float, *, request: dict | None = None) -> str:
        """v2 keys never reuse recordings whose generation settings are unknown."""
        payload = json.dumps({"schema": "routecache-replay-v2", "request": request, "model": model,
                              "messages": messages,
                              "temperature": temperature},
                             sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, model: str, messages: list[dict], temperature: float, *, request: dict | None = None) -> ProviderResponse | None:
        """
        Return cached response if it exists, else None.
        Only replay if ROUTECACHE_REPLAY=1 and temperature=0.

        """
        import os

        # Only replay in explicit replay mode
        if os.environ.get("ROUTECACHE_REPLAY") != "1":
            return None

        # Only replay deterministic calls (temperature=0)
        if temperature != 0.0:
            return None

        key = self._key(model, messages, temperature, request=request)
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                # A replay has zero incremental billing, but experimental
                # comparisons must retain the originally recorded model cost.
                response = ProviderResponse(**data)
                response.replayed = True
                return response
            except json.JSONDecodeError:
                # Corrupted file - ignore and proceed to real call
                return None
        return None

    def put(self, model: str, messages: list[dict], temperature: float,
            response: ProviderResponse, *, request: dict | None = None) -> None:
        """
        Write response to disk. Called IMMEDIATELY after every API call.
        Atomic write via temp file + rename.

        """
        import tempfile

        key = self._key(model, messages, temperature, request=request)
        path = self.cache_dir / f"{key}.json"

        # Write to temp file first, then atomic rename
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.cache_dir, delete=False, suffix=".tmp"
            ) as f:
                temp_path = f.name
                json.dump(asdict(response), f, indent=2)

            # Atomic rename (overwrites if exists)
            import os
            os.replace(temp_path, path)
        except Exception:
            # Clean up temp file on error
            if "temp_path" in locals():
                try:
                    os.unlink(temp_path)
                except:
                    pass


# Module-level singleton — created once, shared by all adapters
_disk_cache = ResponseDiskCache()


# Groq / OpenAI-Compatible Adapter

class GeminiAdapter:
    """
    Adapter for Google Gemini API.

    Gemini DOES support role field ("user" or "model"), and uses system_instruction
    for system prompts. This implementation correctly preserves conversation structure.

    API structure:
    - URL: {base_url}/models/{model}:generateContent (key in header)
    - Headers: x-goog-api-key
    - Request: { system_instruction, contents: [{role, parts}], generationConfig }
    - Response: { candidates, usageMetadata }
    """

    def __init__(self, model_config, disk_cache: ResponseDiskCache | None = None, timeout_ms: int = 60000):
        self.model_config = model_config
        self.disk_cache = disk_cache or _disk_cache
        self.timeout_ms = timeout_ms

        # Validate API key at startup
        if model_config.api_key_env:
            api_key = os.environ.get(model_config.api_key_env)
            if not api_key:
                raise ProviderError(
                    f"Missing API key: {model_config.api_key_env}. "
                    f"Set it in your .env file."
                )

        self.client = httpx.Client(base_url=model_config.base_url, timeout=timeout_ms / 1000.0)

    def _headers(self) -> dict:
        """Gemini uses x-goog-api-key header."""
        api_key = os.environ.get(self.model_config.api_key_env)
        # Already validated in __init__
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

    @staticmethod
    def _to_gemini(messages: list[dict]) -> tuple[list[dict], list[dict]]:
        """
        Convert OpenAI-style messages to Gemini format.
        Returns (system_parts, contents).

        Gemini uses:
        - system_instruction: { parts: [{text}] } for system prompts
        - contents: [{ role: "user"|"model", parts: [{text}] }] for conversation
        - "assistant" role maps to "model"
        """
        system_parts = []
        contents = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                system_parts.append({"text": content})
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                # Map OpenAI "assistant" to Gemini "model"
                contents.append({"role": "model", "parts": [{"text": content}]})

        return system_parts, contents

    def call(self, messages: list[dict], temperature: float = 0.0) -> ProviderResponse:
        """Call Gemini API with OpenAI-style messages."""
        model_name = self.model_config.name

        # Convert to Gemini format
        system_parts, contents = self._to_gemini(messages)

        # Build payload
        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
            }
        }

        # Add system_instruction if present
        if system_parts:
            payload["system_instruction"] = {"parts": system_parts}

        request_identity = {
            "provider": "gemini",
            "response_policy": "complete-text-v1",
            "endpoint": self.model_config.base_url.rstrip("/") + f"/models/{model_name}:generateContent",
            "payload": payload,
        }
        cached = self.disk_cache.get(model_name, messages, temperature, request=request_identity)
        if cached is not None:
            return cached

        start = time.time()
        try:
            resp = self.client.post(
                f"/models/{model_name}:generateContent",
                json=payload,
                headers=self._headers(),
                timeout=request_timeout(self.timeout_ms / 1000),
            )
            resp.raise_for_status()
            data = resp.json()
            latency_ms = (time.time() - start) * 1000

            # Extract response text (join all parts)
            candidate = data["candidates"][0]
            finish_reason = candidate.get("finishReason")
            if finish_reason != "STOP":
                raise IncompleteResponseError(
                    f"{model_name} did not complete its answer (finishReason={finish_reason!r})."
                )
            parts = candidate["content"]["parts"]
            answer_text = "".join(part.get("text", "") for part in parts)
            if not answer_text.strip():
                raise IncompleteResponseError(f"{model_name} returned an empty answer.")

            # Extract token counts (include thoughtsTokenCount if present)
            usage = data.get("usageMetadata", {})
            tokens_in = usage.get("promptTokenCount", 0)
            tokens_out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)

            # Compute cost
            cost = compute_cost(
                tokens_in, tokens_out,
                self.model_config.price_in,
                self.model_config.price_out
            )

            result = ProviderResponse(
                text=answer_text,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                tokens_estimated=False,
                cost_usd=cost,
                latency_ms=latency_ms,
                model_name=model_name,
            )

            # Write to disk IMMEDIATELY (NFR-8)
            self.disk_cache.put(model_name, messages, temperature, result, request=request_identity)
            return result

        except httpx.HTTPStatusError:
            raise
        except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(f"Malformed Gemini response from {model_name}.") from exc


class GroqAdapter:
    """
    Adapter for any OpenAI-compatible API (Groq, OpenAI, etc.).
    Uses provider-reported token counts — they're authoritative for Groq.

    Usage:
        adapter = GroqAdapter(config.models["large"])
        response = adapter.call([{"role": "user", "content": "Hello"}])
    """

    def __init__(self, model_config, disk_cache: ResponseDiskCache | None = None):
        self.model_config = model_config
        self.disk_cache = disk_cache or _disk_cache
        self.client = httpx.Client(
            base_url=model_config.base_url,
            timeout=60.0,    # generous timeout — Groq can be slow under load
        )

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.model_config.api_key_env:
            api_key = os.environ.get(self.model_config.api_key_env)
            # Already validated in __init__, but check again for safety
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def call(self, messages: list[dict], temperature: float = 0.0) -> ProviderResponse:
        """
        Call the model and return a ProviderResponse.
        Checks disk cache first (NFR-8 replay). On a real call,
        writes to disk BEFORE returning.
        """
        model_name = self.model_config.name

        # Real API call
        payload = {
            **openai_generation_settings(self.model_config),
            "messages": messages,
            "temperature": temperature,
        }
        request_identity = {
            "provider": "openai-compatible",
            "endpoint": self.model_config.base_url.rstrip("/") + "/chat/completions",
            "payload": payload,
        }
        cached = self.disk_cache.get(model_name, messages, temperature, request=request_identity)
        if cached is not None:
            return cached
        start = time.time()
        resp = self.client.post(
            "/chat/completions",
            json=payload,
            headers=self._headers(),
            timeout=request_timeout(60.0),
        )
        resp.raise_for_status()
        data = resp.json()
        latency_ms = (time.time() - start) * 1000

        # Extract response fields
        choice = data["choices"][0]
        text = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length" or text is None or not str(text).strip():
            # Not written to the disk cache, not returned: the caller sees a failed call (and the API tries the other model).
            raise IncompleteResponseError(
                f"{model_name} returned an incomplete answer (finish_reason={finish_reason!r}, "
                f"{'empty' if not text or not str(text).strip() else len(text)} chars). "
                f"Raise models.*.max_tokens or lower reasoning_effort."
            )
        usage = data.get("usage", {})
        tokens_in = usage.get("prompt_tokens", 0)
        tokens_out = usage.get("completion_tokens", 0)

        # Cost computed here, at the adapter level — not by the caller
        from app.cost import compute_cost
        cost_usd = compute_cost(
            tokens_in, tokens_out,
            self.model_config.price_in, self.model_config.price_out,
        )

        response = ProviderResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            model_name=model_name,
            tokens_estimated=False,    # Groq reports real counts
        )

        # Write to disk IMMEDIATELY (NFR-8)
        self.disk_cache.put(model_name, messages, temperature, response, request=request_identity)

        return response


# Retrying Wrapper

class RetryingAdapter:
    """
Wrap a provider adapter with bounded retries and a shared timeout budget.

Raise ProviderError when retries are exhausted.
    """

    def __init__(self, inner: ProviderAdapterProtocol, max_retries: int = 3,
                 timeout_ms: int = 30000):
        self.inner = inner
        if timeout_ms <= 0 or max_retries < 1:
            raise ValueError("timeout_ms and max_retries must be positive")
        self.max_retries = max_retries
        self.timeout_ms = timeout_ms

    def call(self, messages: list[dict], temperature: float = 0.0) -> ProviderResponse:
        """Retry transient failures and normalize expected provider faults."""
        last_error: Exception | None = None
        last_status: int | None = None
        deadline = effective_deadline(self.timeout_ms)
        for attempt in range(1, self.max_retries + 1):
            try:
                return bounded_call(lambda: self.inner.call(messages, temperature), deadline)
            except ProviderError:
                # Concrete adapters already normalized malformed responses.
                raise
            except httpx.HTTPStatusError as exc:
                last_error = exc
                last_status = exc.response.status_code
                retryable = last_status == 429 or 500 <= last_status < 600
                if not retryable:
                    raise ProviderError(
                        f"{self.inner.model_config.name} returned non-retryable HTTP {last_status}."
                    ) from exc
            except httpx.TimeoutException as exc:
                last_error = exc
            except httpx.RequestError as exc:
                last_error = exc
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
                raise ProviderError(
                    f"Malformed response from {self.inner.model_config.name}."
                ) from exc

            if attempt < self.max_retries:
                delay = min(2 ** attempt, 10)
                if delay >= remaining(deadline):
                    raise ProviderTimeoutError("Insufficient deadline budget for another provider retry.") from last_error
                time.sleep(delay)

        if isinstance(last_error, httpx.TimeoutException):
            raise ProviderTimeoutError(
                f"All {self.max_retries} attempts timed out for {self.inner.model_config.name}."
            ) from last_error
        if last_status == 429:
            raise ProviderRateLimitError(
                f"{self.inner.model_config.name} remained rate limited after {self.max_retries} attempts."
            ) from last_error
        raise ProviderError(
            f"All {self.max_retries} attempts failed for {self.inner.model_config.name}: {last_error}"
        ) from last_error
