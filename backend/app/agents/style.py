"""Style and best-practices specialist agent."""

from app.agents.base import run_specialist_agent
from app.prompts import STYLE_PROMPT
from app.state import ReviewState


def style_agent(state: ReviewState) -> dict:
    """Inspect PR diffs for maintainability, clarity, and SOLID best practices."""
    return run_specialist_agent("style", STYLE_PROMPT, state)
