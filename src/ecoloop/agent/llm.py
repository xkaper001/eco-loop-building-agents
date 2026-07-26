"""LLM client: bounded latency, bounded retries, bounded spend.

Written against the OpenAI chat-completions API rather than any one vendor's SDK,
because that interface is the lingua franca for open-weights serving. The same
code drives Groq, Together, Fireworks, or a self-hosted vLLM / Ollama /
llama.cpp server -- switching is a `LLM_BASE_URL` and `LLM_MODEL` change, with no
code edit. The only requirement is tool-calling support.

Every call is capped by a timeout and a small retry budget, and failures are
returned as records rather than raised, because the caller's response to "no
answer" is always the same -- keep the previous policy, try again next window --
and that should not be spelled out as exception handling at each call site.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .. import config

load_dotenv()


class LLMUnavailable(RuntimeError):
    """Raised at startup when no usable endpoint is configured."""


def _is_local(base_url: str) -> bool:
    return any(host in base_url for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"))


#: Providers report the exact wait in the 429 body ("try again in 1.97s").
_RETRY_AFTER = re.compile(r"try again in ([\d.]+)\s*(ms|s)\b", re.IGNORECASE)


def _header_int(headers, name: str) -> int:
    try:
        return int(headers.get(name) or 0)
    except (TypeError, ValueError):
        return 0


def salvage_tool_call(error: Exception) -> tuple[str, dict] | None:
    """Recover a tool call from a provider's `tool_use_failed` rejection.

    Smaller open-weights models intermittently emit a tool call in the wrong
    envelope -- Llama 3.1 8B likes ``<function=name>{...}`` instead of the
    structured field. The provider rejects the whole request, but it returns the
    raw generation, and the arguments inside are usually valid JSON.

    Rather than burn a retry (and the token budget) on a re-roll that may fail
    the same way, we parse the intent out of the rejection. The recovered call
    still goes through the ordinary registry dispatch and the safety guard, so
    salvaging costs nothing in safety.
    """
    text = str(error)
    if "tool_use_failed" not in text and "failed_generation" not in text:
        return None

    match = re.search(r"'failed_generation':\s*'(.*)'\}\}\s*$", text, re.DOTALL)
    generation = match.group(1) if match else text
    generation = generation.encode().decode("unicode_escape", errors="ignore")

    # Form A: <function=name>{...}
    fn = re.search(r"<function=([\w.\-]+)>", generation)
    name = fn.group(1) if fn else None

    for candidate in _json_objects(generation):
        # Form B: {"name": ..., "arguments": {...}}
        if "name" in candidate and isinstance(candidate.get("arguments"), dict):
            return candidate["name"], candidate["arguments"]
        if name and "zones" in candidate:
            return name, candidate
    return None


def _json_objects(text: str):
    """Yield every balanced top-level JSON object found in a string."""
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    yield json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    pass
                start = -1


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Prefer the wait the provider asked for; fall back to exponential backoff."""
    match = _RETRY_AFTER.search(str(exc))
    if match:
        value = float(match.group(1))
        seconds = value / 1000.0 if match.group(2).lower() == "ms" else value
        return min(seconds + 0.25, 30.0)  # a small margin, and never unbounded
    return min(0.5 * (2**attempt), 8.0)


class TokenPacer:
    """Client-side tokens-per-minute throttle.

    Waiting for a 429 before slowing down means every window pays a wasted
    round-trip first. Tracking spend locally over a sliding minute lets the loop
    pause *before* the request, so rate limits mostly stop happening rather than
    being recovered from.
    """

    def __init__(self, tokens_per_minute: int, headroom: float = 0.8) -> None:
        self.headroom = headroom
        self.limit = tokens_per_minute
        self.budget = int(tokens_per_minute * headroom)
        self._spend: list[tuple[float, int]] = []
        self._lock = threading.Lock()
        self.waited_s = 0.0

    def adopt_limit(self, tokens_per_minute: int) -> None:
        """Adapt to the limit the provider actually reports.

        Different models on the same account have different ceilings, so a
        configured guess is usually wrong. The response headers carry the real
        number; taking it from there means the pacer is correct for whatever
        endpoint and model it is pointed at, with no configuration.
        """
        if tokens_per_minute <= 0 or tokens_per_minute == self.limit:
            return
        with self._lock:
            self.limit = tokens_per_minute
            self.budget = int(tokens_per_minute * self.headroom)

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        self._spend = [(t, n) for t, n in self._spend if t > cutoff]

    def record(self, tokens: int) -> None:
        with self._lock:
            self._spend.append((time.monotonic(), tokens))

    def await_slot(self) -> None:
        """Block until the recent-token window has room for another call."""
        while True:
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                used = sum(n for _, n in self._spend)
                if used < self.budget or not self._spend:
                    return
                # Sleep until the oldest recorded call ages out of the window.
                sleep_for = max(0.05, 60.0 - (now - self._spend[0][0]) + 0.1)
            self.waited_s += sleep_for
            time.sleep(min(sleep_for, 5.0))


@dataclass
class CallRecord:
    window: int
    latency_s: float
    tool_calls: list[str]
    ok: bool
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class LLMStats:
    calls: int = 0
    failures: int = 0
    salvaged: int = 0
    total_latency_s: float = 0.0
    max_latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    records: list[CallRecord] = field(default_factory=list)

    def record(self, rec: CallRecord) -> None:
        self.calls += 1
        if not rec.ok:
            self.failures += 1
        self.total_latency_s += rec.latency_s
        self.max_latency_s = max(self.max_latency_s, rec.latency_s)
        self.prompt_tokens += rec.prompt_tokens
        self.completion_tokens += rec.completion_tokens
        if len(self.records) < 2000:
            self.records.append(rec)

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "failures": self.failures,
            "salvaged_tool_calls": self.salvaged,
            "mean_latency_s": round(self.total_latency_s / self.calls, 3)
            if self.calls
            else 0.0,
            "max_latency_s": round(self.max_latency_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


class LLMAgent:
    """Runs one bounded tool-calling conversation per control window."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        max_tool_rounds: int = 3,
    ) -> None:
        from openai import OpenAI

        settings = config.llm_settings()
        self.base_url = base_url or settings["base_url"]
        self.model = model or settings["model"]
        api_key = settings["api_key"]

        # A self-hosted endpoint usually ignores the key entirely, so only a
        # remote endpoint should hard-fail without one.
        if not api_key:
            if _is_local(self.base_url):
                api_key = "not-needed"
            else:
                raise LLMUnavailable(
                    f"No API key for {self.base_url}. Set LLM_API_KEY (or "
                    "GROQ_API_KEY / OPENAI_API_KEY) in .env, point LLM_BASE_URL at a "
                    "local server, or run `ecoloop ai --offline` to exercise the "
                    "guard controller alone."
                )

        self.client = OpenAI(
            api_key=api_key,
            base_url=self.base_url,
            timeout=config.LLM_TIMEOUT_S,
            max_retries=0,  # retries are handled here, with our own backoff
        )
        self.max_tool_rounds = max_tool_rounds
        self.stats = LLMStats()
        self._pacer = TokenPacer(config.LLM_TOKENS_PER_MINUTE)

    def describe(self) -> str:
        return f"{self.model} @ {self.base_url}"

    def run_window(
        self,
        system: str,
        user: str,
        registry,
        window: int,
        tool_names: list[str] | None = None,
    ) -> CallRecord:
        """One window: let the model observe, decide, and act. Never raises."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        tools = registry.chat_tools(only=tool_names)
        # When the window offers exactly one tool, require it. Left on "auto",
        # smaller and reasoning-tuned models often reply with prose about what
        # they would do instead of acting, which costs a whole control window.
        tool_choice = (
            {"type": "function", "function": {"name": tool_names[0]}}
            if tool_names and len(tool_names) == 1
            else "auto"
        )
        called: list[str] = []
        started = time.perf_counter()
        prompt_tokens = completion_tokens = 0

        try:
            for _ in range(self.max_tool_rounds):
                response = self._complete(messages, tools, tool_choice)
                usage = getattr(response, "usage", None)
                if usage:
                    prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                    completion_tokens += getattr(usage, "completion_tokens", 0) or 0

                choice = response.choices[0].message
                tool_calls = getattr(choice, "tool_calls", None)
                if not tool_calls:
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": choice.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    import json

                    called.append(tc.function.name)
                    result = registry.call(tc.function.name, tc.function.arguments)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.function.name,
                            "content": json.dumps(result, default=str)[:6000],
                        }
                    )

                # The window's purpose is fulfilled the moment setpoints land.
                if "set_zone_setpoints" in called:
                    break

            elapsed = time.perf_counter() - started
            rec = CallRecord(
                window=window,
                latency_s=elapsed,
                tool_calls=called,
                ok="set_zone_setpoints" in called,
                error="" if "set_zone_setpoints" in called else "no setpoints published",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        except Exception as exc:
            # A rejected-but-recoverable tool call still carries the decision.
            salvaged = salvage_tool_call(exc)
            if salvaged is not None:
                name, arguments = salvaged
                registry.call(name, arguments)
                called.append(name)
                self.stats.salvaged += 1
                rec = CallRecord(
                    window=window,
                    latency_s=time.perf_counter() - started,
                    tool_calls=called,
                    ok=name == "set_zone_setpoints",
                    error="salvaged from malformed tool call",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            else:
                rec = CallRecord(
                    window=window,
                    latency_s=time.perf_counter() - started,
                    tool_calls=called,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )

        self.stats.record(rec)
        return rec

    def _complete(self, messages: list[dict], tools: list[dict], tool_choice="auto"):
        """Chat completion, retrying on rate limits for as long as they ask.

        Hosted open-weights endpoints meter tokens per minute, not requests, and
        a long simulation will hit that ceiling. The 429 body carries the exact
        wait, so honouring it beats guessing with a fixed backoff -- it retries
        as soon as the budget is actually free, and no sooner.
        """
        last: Exception | None = None
        for attempt in range(config.LLM_MAX_RETRIES + 1):
            self._pacer.await_slot()
            try:
                raw = self.client.chat.completions.with_raw_response.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=0.2,
                    # Enough headroom that a verbose model cannot truncate its
                    # tool call mid-JSON, which the provider rejects outright.
                    max_tokens=1200,
                )
                self._pacer.adopt_limit(
                    _header_int(raw.headers, "x-ratelimit-limit-tokens")
                )
                response = raw.parse()
                usage = getattr(response, "usage", None)
                if usage:
                    self._pacer.record(getattr(usage, "total_tokens", 0) or 0)
                return response
            except Exception as exc:
                last = exc
                if attempt >= config.LLM_MAX_RETRIES:
                    break
                time.sleep(_retry_delay(exc, attempt))
        raise last
