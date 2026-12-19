"""Performance specialist agent."""

from app.agents.base import run_specialist_agent
from app.prompts import PERFORMANCE_PROMPT
from app.state import ReviewState


def perf_agent(state: ReviewState) -> dict:
    """Inspect PR diffs for performance bottlenecks and blocking async calls."""
    return run_specialist_agent("performance", PERFORMANCE_PROMPT, state)
