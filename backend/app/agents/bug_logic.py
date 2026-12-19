"""Bug and logic specialist agent."""

from app.agents.base import run_specialist_agent
from app.prompts import BUG_LOGIC_PROMPT
from app.state import ReviewState


def bug_agent(state: ReviewState) -> dict:
    """Inspect PR diffs for logic errors, null dereferences, and unhandled exceptions."""
    return run_specialist_agent("bug_logic", BUG_LOGIC_PROMPT, state)
