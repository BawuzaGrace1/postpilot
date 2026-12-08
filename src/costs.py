"""Token usage and cost tracking (Medium task 1)."""
from langchain_core.messages import AIMessage
from src.config import PRICING


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    model = model.split("/")[-1]
    if model not in PRICING:
        return 0.0
    price_in, price_out = PRICING[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def usage_from_messages(messages) -> tuple[int, int]:
    """Sum input/output tokens over all AI messages."""
    total_in = total_out = 0
    for m in messages:
        if isinstance(m, AIMessage) and m.usage_metadata:
            total_in += m.usage_metadata.get("input_tokens", 0)
            total_out += m.usage_metadata.get("output_tokens", 0)
    return total_in, total_out


class CostTracker:
    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost += cost_usd(model, input_tokens, output_tokens)
