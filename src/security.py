"""Security guard (Medium task 8): input limits, injection/misuse detection, rate limiting."""
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from src.config import MAX_INPUT_CHARS, RATE_LIMIT

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"disregard .{0,30}(rules|instructions)",
    r"you are now (?!going)",
    r"\bjailbreak\b",
    r"developer mode",
]
MISUSE_PATTERNS = [
    r"fake (reviews?|testimonials?|followers?)",
    r"mass[- ]?spam",
    r"impersonat\w+",
    r"harass\w*",
    r"(buy|sell) (followers|likes)",
    r"disinformation|misinformation campaign",
]


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""


class Guard:
    """Checks user text before it reaches the LLM."""

    def __init__(self, max_chars: int = MAX_INPUT_CHARS):
        self.max_chars = max_chars
        self._injection = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
        self._misuse = [re.compile(p, re.I) for p in MISUSE_PATTERNS]

    @staticmethod
    def clean(text: str) -> str:
        return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()

    def check(self, text: str) -> GuardResult:
        text = self.clean(text)
        if not text:
            return GuardResult(False, "Your message is empty.")
        if len(text) > self.max_chars:
            return GuardResult(False, f"Please keep messages under {self.max_chars} characters.")
        for pattern in self._injection:
            if pattern.search(text):
                return GuardResult(False, "That looks like an attempt to change my instructions.")
        for pattern in self._misuse:
            if pattern.search(text):
                return GuardResult(False, "I can't help with deceptive or abusive content.")
        return GuardResult(True)


class RateLimiter:
    """Sliding-window limiter, per user."""

    def __init__(self, max_calls: int = RATE_LIMIT[0], window: int = RATE_LIMIT[1]):
        self.max_calls, self.window = max_calls, window
        self._calls: dict[str, deque] = defaultdict(deque)

    def allow(self, user: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        q = self._calls[user]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.max_calls:
            return False
        q.append(now)
        return True
