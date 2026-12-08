"""File-based persistence: users, feedback, long-term memory, drafts.
Demonstrates OOP (inheritance), file handling and exception handling."""
import copy
import hashlib
import hmac
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path

from src.config import DATA_DIR

log = logging.getLogger(__name__)


class JsonStore:
    """Tiny JSON file wrapper with safe reads and atomic writes."""

    def __init__(self, path: Path, default):
        self.path = Path(path)
        self.default = default
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def read(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return copy.deepcopy(self.default)
        except json.JSONDecodeError:
            log.warning("Corrupt file %s - backing up", self.path)
            self.path.rename(self.path.with_suffix(".corrupt"))
            return copy.deepcopy(self.default)

    def write(self, data) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)


class AuthError(Exception):
    pass


class UserStore(JsonStore):
    """Medium task 4: authentication with salted PBKDF2 password hashes."""

    def __init__(self, path: Path = DATA_DIR / "users.json"):
        super().__init__(path, {})

    @staticmethod
    def _hash(password: str, salt: bytes) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()

    def register(self, username: str, password: str) -> str:
        username = username.strip().lower()
        if not re.fullmatch(r"[a-z0-9_]{3,20}", username):
            raise AuthError("Username must be 3-20 characters: letters, numbers, underscore.")
        if len(password) < 8:
            raise AuthError("Password must be at least 8 characters.")
        users = self.read()
        if username in users:
            raise AuthError("That username is taken.")
        salt = os.urandom(16)
        users[username] = {"salt": salt.hex(), "hash": self._hash(password, salt)}
        self.write(users)
        return username

    def verify(self, username: str, password: str) -> str:
        username = username.strip().lower()
        record = self.read().get(username)
        if not record:
            raise AuthError("Wrong username or password.")
        expected = self._hash(password, bytes.fromhex(record["salt"]))
        if not hmac.compare_digest(expected, record["hash"]):
            raise AuthError("Wrong username or password.")
        return username


class FeedbackStore(JsonStore):
    """Medium task 5: ratings that are fed back into the prompt."""

    def __init__(self, path: Path = DATA_DIR / "feedback.json"):
        super().__init__(path, [])

    def add(self, user: str, platform: str, content: str, rating: int, comment: str = "") -> None:
        if rating not in (1, -1):
            raise ValueError("rating must be 1 or -1")
        items = self.read()
        items.append({"user": user, "platform": platform, "content": content,
                      "rating": rating, "comment": comment.strip(), "ts": time.time()})
        self.write(items)

    def for_user(self, user: str) -> list[dict]:
        return [i for i in self.read() if i["user"] == user]

    def liked(self, user: str, n: int = 3) -> list[dict]:
        return [i for i in self.for_user(user) if i["rating"] == 1][-n:]

    def lessons(self, user: str, n: int = 5) -> list[str]:
        """Comments attached to negative ratings = things to avoid."""
        return [i["comment"] for i in self.for_user(user) if i["rating"] == -1 and i["comment"]][-n:]

    def stats(self, user: str) -> dict:
        items = self.for_user(user)
        up = sum(1 for i in items if i["rating"] == 1)
        return {"up": up, "down": len(items) - up}


class LongTermMemory(JsonStore):
    """Medium task 2 (long-term): durable facts about each user, kept across sessions."""

    MAX_FACTS = 30

    def __init__(self, path: Path = DATA_DIR / "memory.json"):
        super().__init__(path, {})

    def get(self, user: str) -> list[str]:
        return self.read().get(user, [])

    def add(self, user: str, fact: str) -> bool:
        fact = fact.strip()
        data = self.read()
        facts = data.get(user, [])
        if not fact or fact.lower() in (f.lower() for f in facts):
            return False
        facts.append(fact)
        data[user] = facts[-self.MAX_FACTS:]
        self.write(data)
        return True

    def remove(self, user: str, index: int) -> None:
        data = self.read()
        facts = data.get(user, [])
        if 0 <= index < len(facts):
            facts.pop(index)
            data[user] = facts
            self.write(data)

    def clear(self, user: str) -> None:
        data = self.read()
        data.pop(user, None)
        self.write(data)


class DraftStore(JsonStore):
    """Approved posts."""

    def __init__(self, path: Path = DATA_DIR / "drafts.json"):
        super().__init__(path, [])

    def save(self, user: str, platform: str, content: str) -> str:
        items = self.read()
        draft_id = uuid.uuid4().hex[:8]
        items.append({"id": draft_id, "user": user, "platform": platform,
                      "content": content, "ts": time.time()})
        self.write(items)
        return draft_id

    def for_user(self, user: str) -> list[dict]:
        return [d for d in self.read() if d["user"] == user]
