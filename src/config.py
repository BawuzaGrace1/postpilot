"""Central configuration: constants only, no logic."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

PLATFORM_LIMITS = {          # max characters per post
    "X (Twitter)": 280,
    "LinkedIn": 3000,
    "Instagram": 2200,
    "Facebook": 63206,
    "TikTok": 2200,
}

# Easy task 2: personalities
TONES = {
    "Friendly": "Warm and conversational. Simple words, an occasional emoji.",
    "Formal": "Professional and polished. No slang, no emojis.",
    "Concise": "Short, punchy sentences. Cut every unnecessary word.",
    "Witty": "Playful and clever, light humour, never at anyone's expense.",
}

# Easy task 3 / Medium task 7: model choices (provider -> models)
MODELS = {
    "openai": ["openai/gpt-4o-mini", "openai/gpt-4o"],
    "anthropic": ["claude-sonnet-4-5", "claude-haiku-4-5"],
    "google_genai": ["gemini-2.0-flash"],
}

# Medium task 1: USD per 1M tokens (input, output). Approximate - edit as prices change.
PRICING = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "gemini-2.0-flash": (0.10, 0.40),
}

# Medium task 8: guard settings
MAX_INPUT_CHARS = 1500
RATE_LIMIT = (10, 60)        # 10 requests per 60 seconds per user
MAX_HISTORY_MESSAGES = 30    # short-term memory window sent to the LLM
