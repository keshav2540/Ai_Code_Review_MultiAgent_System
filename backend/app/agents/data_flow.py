"""Cross-file data-flow specialist agent (Task 10)."""

from app.agents.base import run_specialist_agent
from app.prompts import DATA_FLOW_PROMPT
from app.state import ReviewState


def data_flow_agent(state: ReviewState) -> dict:
    """Inspect controllers, models, DB schema/utils, and sampled data/*.json for cross-file bugs."""
    return run_specialist_agent("data_flow", DATA_FLOW_PROMPT, state)
