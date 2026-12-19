"""Test coverage specialist agent."""

from app.agents.base import run_specialist_agent
from app.prompts import TESTS_PROMPT
from app.state import ReviewState


def test_agent(state: ReviewState) -> dict:
    """Inspect PR diffs for missing tests and untested edge cases."""
    return run_specialist_agent("tests", TESTS_PROMPT, state)
