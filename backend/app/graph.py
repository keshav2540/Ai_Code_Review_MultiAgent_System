"""LangGraph workflow definitions for PR Review and Full Code Review."""

from langgraph.graph import END, START, StateGraph

from app.agents.aggregator import aggregate, summarize
from app.agents.bug_logic import bug_agent
from app.agents.data_flow import data_flow_agent
from app.agents.groups import run_specialist_groups
from app.agents.performance import perf_agent
from app.agents.quality import coverage_and_recheck_agent, fix_verifier_agent
from app.agents.security import security_agent
from app.agents.style import style_agent
from app.agents.tests import test_agent
from app.deterministic_checks import deterministic_checks_node
from app.github_client import fetch_diff, fetch_repo_files, post_review
from app.state import ReviewState

AGENTS = {
    "security": security_agent,
    "bug_logic": bug_agent,
    "data_flow": data_flow_agent,
    "performance": perf_agent,
    "style": style_agent,
    "tests": test_agent,
}


def _wire_shared_pipeline(graph: StateGraph, fetch_node_name: str) -> None:
    """Wire fetch -> merged specialist_groups (bounded concurrency + per-model TPM limiter) -> coverage/recheck -> aggregate -> fix_verifier -> summarize."""
    graph.add_node("specialist_groups", run_specialist_groups)
    graph.add_node("coverage_recheck", coverage_and_recheck_agent)
    graph.add_node("aggregate", aggregate)
    graph.add_node("fix_verifier", fix_verifier_agent)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, fetch_node_name)
    graph.add_edge(fetch_node_name, "specialist_groups")
    graph.add_edge("specialist_groups", "coverage_recheck")
    graph.add_edge("coverage_recheck", "aggregate")
    graph.add_edge("aggregate", "fix_verifier")
    graph.add_edge("fix_verifier", "summarize")


def build_review_graph():
    """Compile and return the PR code review LangGraph application (includes post_review)."""
    graph = StateGraph(ReviewState)
    graph.add_node("fetch_diff", fetch_diff)
    _wire_shared_pipeline(graph, "fetch_diff")
    graph.add_node("post_review", post_review)
    graph.add_edge("summarize", "post_review")
    graph.add_edge("post_review", END)
    return graph.compile()


def build_full_review_graph():
    """Compile and return the Full Code Review graph (includes deterministic checks, never calls post_review)."""
    graph = StateGraph(ReviewState)
    graph.add_node("fetch_repo_files", fetch_repo_files)
    graph.add_node("deterministic_checks", deterministic_checks_node)
    graph.add_node("specialist_groups", run_specialist_groups)
    graph.add_node("coverage_recheck", coverage_and_recheck_agent)
    graph.add_node("aggregate", aggregate)
    graph.add_node("fix_verifier", fix_verifier_agent)
    graph.add_node("summarize", summarize)

    graph.add_edge(START, "fetch_repo_files")
    graph.add_edge("fetch_repo_files", "deterministic_checks")
    graph.add_edge("deterministic_checks", "specialist_groups")
    graph.add_edge("specialist_groups", "coverage_recheck")
    graph.add_edge("coverage_recheck", "aggregate")
    graph.add_edge("aggregate", "fix_verifier")
    graph.add_edge("fix_verifier", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


review_app = build_review_graph()
full_review_app = build_full_review_graph()
