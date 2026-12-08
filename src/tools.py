"""Agent tools. Pure helpers first (easy to unit-test), LangChain wrappers after."""
import logging
import re

import requests
from langchain_core.tools import tool

from src.config import PLATFORM_LIMITS

log = logging.getLogger(__name__)
STOPWORDS = {"the", "a", "an", "and", "of", "for", "to", "in", "on", "with", "how", "why",
             "what", "is", "are", "my", "your", "our", "new", "about", "at", "from", "by",
             "it", "this", "that", "be", "i", "we", "you"}


# ---------- pure helpers ----------
def limit_check(platform: str, text: str) -> dict:
    if platform not in PLATFORM_LIMITS:
        raise ValueError(f"Unknown platform '{platform}'. Choose from {list(PLATFORM_LIMITS)}")
    limit = PLATFORM_LIMITS[platform]
    return {"platform": platform, "length": len(text), "limit": limit,
            "ok": len(text) <= limit, "remaining": limit - len(text)}


def make_hashtags(topic: str, count: int = 5) -> list[str]:
    words = [w for w in re.findall(r"[A-Za-z0-9]+", topic) if w.lower() not in STOPWORDS]
    tags: list[str] = []
    if len(words) > 1:
        tags.append("#" + "".join(w.capitalize() for w in words[:3]))
    for w in words:
        tag = "#" + w.capitalize()
        if tag not in tags:
            tags.append(tag)
    return tags[:max(1, min(count, 15))]


def fetch_trending(topic: str, limit: int = 5) -> list[dict]:
    """External API (Medium task 3): Hacker News search via Algolia. No key needed."""
    resp = requests.get("https://hn.algolia.com/api/v1/search",
                        params={"query": topic, "tags": "story", "hitsPerPage": limit}, timeout=8)
    resp.raise_for_status()
    return [{"title": h.get("title"), "points": h.get("points"), "url": h.get("url")}
            for h in resp.json().get("hits", []) if h.get("title")]


# ---------- LangChain tools ----------
@tool
def propose_post(platform: str, content: str) -> str:
    """Submit a FINISHED post to the user for approval. The user can approve, edit, request
    changes or reject. Always use this to deliver final post text."""
    return "handled by review node"  # never executed directly; see agent.review


def build_tools(user: str, kb, memory) -> list:
    """Tools bound to one user's knowledge base and memory."""

    @tool
    def trending_topics(topic: str) -> str:
        """Get currently trending stories about a topic (Hacker News) to inspire post hooks."""
        try:
            items = fetch_trending(topic)
        except requests.RequestException as e:
            log.warning("trending API failed: %s", e)
            return "Trending API unavailable right now. Continue without it."
        if not items:
            return "No trending stories found."
        return "\n".join(f"- {i['title']} ({i['points']} points)" for i in items)

    @tool
    def generate_hashtags(topic: str, count: int = 5) -> str:
        """Generate relevant hashtags for a topic."""
        return " ".join(make_hashtags(topic, count))

    @tool
    def check_post_length(platform: str, text: str) -> str:
        """Check a draft against a platform's character limit. Platforms: X (Twitter),
        LinkedIn, Instagram, Facebook, TikTok."""
        try:
            return str(limit_check(platform, text))
        except ValueError as e:
            return str(e)

    @tool
    def search_brand_guidelines(query: str) -> str:
        """Search the user's uploaded brand guidelines (voice, product facts, rules)."""
        try:
            hits = kb.search(query)
        except Exception as e:  # missing API key, network, etc.
            log.warning("RAG failed: %s", e)
            return "Brand guidelines unavailable right now."
        return "\n---\n".join(hits) if hits else "No brand guidelines uploaded or nothing relevant found."

    @tool
    def remember_preference(fact: str) -> str:
        """Save one durable fact about the user (brand, audience, style preference) for future sessions."""
        return "Saved." if memory.add(user, fact) else "Already known."

    return [trending_topics, generate_hashtags, check_post_length,
            search_brand_guidelines, remember_preference]
