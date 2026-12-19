"""Security specialist agent."""

from app.agents.base import run_specialist_agent
from app.prompts import SECURITY_PROMPT
from app.state import ReviewState


def security_agent(state: ReviewState) -> dict:
    """Inspect PR diffs for security vulnerabilities."""
    return run_specialist_agent("security", SECURITY_PROMPT, state)
