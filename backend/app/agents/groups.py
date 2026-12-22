"""Merged specialist agent groups with per-model TokenLimiter, bounded async concurrency, incremental caching, and timing logs."""

import asyncio
import logging
import time
from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException

from app.agents import base as agents_base
from app.agents.quality import resolve_original_agent
from app.config import get_model_for_agent, get_settings, resolve_max_concurrency
from app.errors import (
    MissingUserKeyError,
    ReviewPipelineException,
    is_groq_rate_limit_or_timeout,
    make_error,
    truncate_word_boundary,
)
from app.key_pool import KeyPool
from app.log_filter import redact_secrets
from app.prompts import (
    BUG_LOGIC_PROMPT,
    DATA_FLOW_PROMPT,
    PERFORMANCE_PROMPT,
    SECURITY_PROMPT,
    STYLE_PROMPT,
    TESTS_PROMPT,
    build_group_prompt,
)
from app.request_keys import bind_run_keys, get_request_groq_model
from app.state import AGENT_ALLOWED_CATEGORIES, AGENT_DEFAULT_CATEGORY, ReviewState
from app.token_limiter import get_incremental_repo_cache

logger = logging.getLogger(__name__)

_AGENT_PROMPTS: dict[str, str] = {
    "security": SECURITY_PROMPT,
    "bug_logic": BUG_LOGIC_PROMPT,
    "performance": PERFORMANCE_PROMPT,
    "style": STYLE_PROMPT,
    "tests": TESTS_PROMPT,
    "data_flow": DATA_FLOW_PROMPT,
}

# Group 1: security + bug_logic + data_flow; Group 2: performance + style + tests
AGENT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("security_bug_group", ("security", "bug_logic", "data_flow")),
    ("perf_style_tests_group", ("performance", "style", "tests")),
)

_CAT_TO_AGENT: dict[str, str] = {
    "security": "security",
    "bug": "bug_logic",
    "error-handling": "bug_logic",
    "data-integrity": "data_flow",
    "configuration": "bug_logic",
    "performance": "performance",
    "style": "style",
    "code-quality": "style",
    "tests": "tests",
}

# Cap parallel specialist agent calls at 2-3 to prevent Groq rate-limit bursts (Task 2).
MAX_SPECIALIST_CONCURRENCY = 3


def _filter_files_for_group(group_agents: list[str], diff_files: list[dict]) -> list[dict]:
    """Keep union of files relevant to at least one enabled agent in the group."""
    seen: set[str] = set()
    kept: list[dict] = []
    for agent_name in group_agents:
        for item in agents_base.filter_files_for_agent(agent_name, diff_files):
            fname = item.get("filename", "")
            if fname not in seen:
                seen.add(fname)
                kept.append(item)
    return kept


def _map_finding_agent(raw_category: str | None, group_agents: list[str]) -> str:
    cat = (raw_category or "").strip().lower()
    mapped = _CAT_TO_AGENT.get(cat)
    if mapped and mapped in group_agents:
        return mapped
    if mapped:
        return resolve_original_agent("recheck", cat)
    return group_agents[0]


def _run_one_group_sync(
    group_name: str,
    group_agents: list[str],
    state: ReviewState,
    *,
    key_pool: KeyPool | None = None,
    start_key_index: int | None = None,
    single_prompt: str | None = None,
) -> dict:
    """Execute one merged agent group (or single specialist agent) with incremental caching & optional LLMRouter."""
    started = time.perf_counter()
    with bind_run_keys(state):
        settings = get_settings()
        default_model = get_request_groq_model()
        # Pick the first configured per-agent model for this group
        model = get_model_for_agent(group_agents[0], default_model)
        prompt = single_prompt or build_group_prompt(group_agents)
        diff_files = _filter_files_for_group(group_agents, state.get("diff_files", []))
        repo_context = state.get("repo_context", "")
        configured_budget = state.get("token_budget") or settings.max_pr_token_budget
        budget = (
            min(configured_budget, settings.max_prompt_tokens)
            if state.get("token_budget") is None
            else configured_budget
        )

        cache_scope = state.get("_cache_scope") or ""
        repo = state.get("repo") or ""
        branch = state.get("branch") or (f"pr-{state.get('pr_number')}" if state.get("pr_number") else "")
        inc_cache = get_incremental_repo_cache()

        collected: list[dict] = []
        errors: list[dict] = []
        uncached_files: list[dict] = []
        cache_hits = 0

        if cache_scope and repo:
            for item in diff_files:
                fname = item.get("filename", "")
                cached = inc_cache.get_file(
                    cache_scope, repo, branch, model, group_name, fname, item.get("patch") or ""
                )
                if cached is not None:
                    cache_hits += 1
                    collected.extend(cached)
                else:
                    uncached_files.append(item)
        else:
            uncached_files = diff_files

        batches, capped_context, _, _ = agents_base.build_token_batches(
            uncached_files,
            budget,
            repo_context,
            system_prompt_tokens=agents_base.estimate_tokens(prompt),
        )
        context_block = (
            f"<untrusted_repo_context>\n{capped_context}\n</untrusted_repo_context>\n\n"
            if capped_context
            else ""
        )

        new_findings: list[dict] = []
        router_ctx_cm = (
            agents_base.use_router_context(
                agent_name=group_agents[0],
                key_pool=key_pool,
                start_key_index=start_key_index,
                owner_user_id=cache_scope or None,
                override_model=get_model_for_agent(group_agents[0], "") or None,
            )
            if (key_pool is not None and key_pool.active_entries)
            else agents_base.use_call_model(model)
        )
        with agents_base.use_call_model(model), router_ctx_cm:
            for batch_idx, batch_items in enumerate(batches, start=1):
                logger.info(
                    "Group %s (%s) model=%s batch %d/%d (%d part(s))",
                    group_name,
                    ",".join(group_agents),
                    model,
                    batch_idx,
                    len(batches),
                    len(batch_items),
                )
                try:
                    b_found, b_errs = agents_base._run_batch_with_413_split(
                        group_agents[0],
                        prompt,
                        context_block,
                        batch_items,
                        enforce_category=(len(group_agents) == 1),
                    )
                    for item in b_found:
                        if len(group_agents) == 1:
                            mapped_agent = group_agents[0]
                        else:
                            mapped_agent = _map_finding_agent(item.get("category"), group_agents)
                        item["agent"] = mapped_agent
                        if not item.get("category"):
                            item["category"] = AGENT_DEFAULT_CATEGORY.get(mapped_agent, "bug")
                    new_findings.extend(b_found)
                    errors.extend(b_errs)
                except (ReviewPipelineException, MissingUserKeyError):
                    raise
                except (ValidationError, ValueError, OutputParserException) as exc:
                    err_text = redact_secrets(str(exc))
                    logger.warning("Group %s returned invalid output: %s", group_name, err_text)
                    errors.append(
                        make_error(
                            "INVALID_LLM_SCHEMA",
                            stage=f"agent:{group_agents[0]}",
                            root_cause=(
                                f"Group '{group_name}' emitted invalid structured output: "
                                f"{truncate_word_boundary(err_text, 400)}"
                            ),
                        ).model_dump()
                    )
                except Exception as exc:
                    code = (
                        "GROQ_RATE_LIMIT_OR_TIMEOUT"
                        if is_groq_rate_limit_or_timeout(exc)
                        else "INTERNAL_REVIEW_ERROR"
                    )
                    logger.warning("Group %s failed (%s)", group_name, type(exc).__name__)
                    errors.append(
                        make_error(
                            code,
                            stage=f"agent:{group_agents[0]}",
                            severity="warning",
                            summary=f"Agent group '{group_name}' did not complete.",
                            root_cause=f"{type(exc).__name__}: {truncate_word_boundary(redact_secrets(str(exc)), 400)}",
                        ).model_dump()
                    )

        collected.extend(new_findings)
        if cache_scope and repo and not errors:
            by_file: dict[str, list[dict]] = {}
            for fd in new_findings:
                by_file.setdefault(fd.get("file", ""), []).append(fd)
            for item in uncached_files:
                fname = item.get("filename", "")
                inc_cache.set_file(
                    cache_scope,
                    repo,
                    branch,
                    model,
                    group_name,
                    fname,
                    item.get("patch") or "",
                    by_file.get(fname, []),
                )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 1)
        has_hard_err = any(
            e.get("code") in ("INTERNAL_REVIEW_ERROR", "GROQ_RATE_LIMIT_OR_TIMEOUT")
            for e in errors
        )
        status = (
            "failed"
            if (has_hard_err and not collected)
            else ("warning" if errors else "completed")
        )
        logger.info(
            "Group %s finished status=%s model=%s duration_ms=%.1f files_sent=%d cache_hits=%d findings=%d",
            group_name,
            status,
            model,
            duration_ms,
            len(uncached_files),
            cache_hits,
            len(collected),
        )
        return {
            "group": group_name,
            "agents": group_agents,
            "model": model,
            "status": status,
            "findings": collected,
            "errors": errors,
            "duration_ms": duration_ms,
            "files_sent": len(uncached_files),
            "cache_hits": cache_hits,
        }


async def _run_groups_bounded(
    state: ReviewState,
    tasks: list[tuple[str, list[str], str | None, int]],
    *,
    key_pool: KeyPool | None,
    max_concurrency: int,
) -> list[dict]:
    """Run active groups or specialist agents in parallel under asyncio.Semaphore(MAX_CONCURRENCY)."""
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def _worker(g_name: str, g_agents: list[str], single_prompt: str | None, start_idx: int) -> dict:
        async with sem:
            return await asyncio.to_thread(
                _run_one_group_sync,
                g_name,
                g_agents,
                state,
                key_pool=key_pool,
                start_key_index=start_idx,
                single_prompt=single_prompt,
            )

    return await asyncio.gather(*(_worker(n, a, p, idx) for n, a, p, idx in tasks))


def run_parallel_specialist_agents(
    state: ReviewState,
    key_pool: KeyPool,
    enabled_agents: list[str] | None = None,
) -> dict:
    """Run all enabled specialist agents in parallel across round-robin start keys via LLMRouter."""
    names = [
        n
        for n in ("security", "bug_logic", "data_flow", "performance", "style", "tests")
        if enabled_agents is None or n in enabled_agents
    ]
    if not names:
        return {"findings": []}
    tasks: list[tuple[str, list[str], str | None, int]] = [
        (name, [name], _AGENT_PROMPTS[name], idx) for idx, name in enumerate(names)
    ]
    max_conc = min(MAX_SPECIALIST_CONCURRENCY, max(1, resolve_max_concurrency(len(key_pool.active_entries))))
    results = asyncio.run(_run_groups_bounded(state, tasks, key_pool=key_pool, max_concurrency=max_conc))
    exec_mode = "parallel" if (len(tasks) > 1 and max_conc > 1) else "sequential"
    return _aggregate_group_results(
        results,
        started=time.perf_counter(),
        execution_mode=exec_mode,
        active_keys=len(key_pool.active_entries),
        max_concurrency=max_conc,
    )


def _aggregate_group_results(
    results: list[dict],
    *,
    started: float,
    execution_mode: str = "sequential",
    active_keys: int = 1,
    max_concurrency: int = 1,
) -> dict:
    all_findings: list[dict] = []
    all_errors: list[dict] = []
    agent_statuses: dict[str, str] = {}
    durations_ms: dict[str, float] = {}
    total_cache_hits = 0
    total_files_sent = 0

    for res in results:
        all_findings.extend(res["findings"])
        all_errors.extend(res["errors"])
        total_cache_hits += res["cache_hits"]
        total_files_sent += res["files_sent"]
        for ag in res["agents"]:
            agent_statuses[ag] = res["status"]
            durations_ms[ag] = res["duration_ms"]

    total_ms = round((time.perf_counter() - started) * 1000.0, 1)
    logger.info(
        "All specialist tasks finished mode=%s active_keys=%d max_concurrency=%d total_ms=%.1f tasks=%d files_sent=%d cache_hits=%d findings=%d errors=%d",
        execution_mode,
        active_keys,
        max_concurrency,
        total_ms,
        len(results),
        total_files_sent,
        total_cache_hits,
        len(all_findings),
        len(all_errors),
    )

    out: dict = {
        "findings": all_findings,
        "group_agent_statuses": agent_statuses,
        "metrics": {
            "execution_mode": execution_mode,
            "active_keys": active_keys,
            "max_concurrency": max_concurrency,
            "agent_durations_ms": durations_ms,
            "groups_total_ms": total_ms,
            "cache_hits": total_cache_hits,
            "files_sent_to_llm": total_files_sent,
        },
    }
    if all_errors:
        out["errors"] = all_errors
    return out


def run_specialist_groups(state: ReviewState) -> dict:
    """LangGraph node: fans out all 5 specialist agents in parallel when 2+ pooled keys exist, else 2 merged groups."""
    started = time.perf_counter()
    enabled = state.get("enabled_agents")
    enabled_set = set(enabled) if enabled is not None else None
    cache_scope = state.get("_cache_scope") or ""

    key_pool: KeyPool | None = None
    if cache_scope:
        try:
            key_pool = KeyPool.load_for_user(cache_scope)
        except Exception:
            key_pool = None

    try:
        active_count = len(key_pool.active_entries) if key_pool is not None else 0
        # 2+ active keys (separate Groq orgs): run all enabled specialist agents in parallel round-robin
        if key_pool is not None and active_count >= 2:
            chosen_names = [
                n
                for n in ("security", "bug_logic", "data_flow", "performance", "style", "tests")
                if enabled_set is None or n in enabled_set
            ]
            if not chosen_names:
                return {"findings": []}
            tasks: list[tuple[str, list[str], str | None, int]] = [
                (name, [name], _AGENT_PROMPTS[name], idx) for idx, name in enumerate(chosen_names)
            ]
            max_conc = min(MAX_SPECIALIST_CONCURRENCY, max(1, resolve_max_concurrency(active_count)))
            results = asyncio.run(_run_groups_bounded(state, tasks, key_pool=key_pool, max_concurrency=max_conc))
            exec_mode = "parallel" if (len(tasks) > 1 and max_conc > 1) else "sequential"
            return _aggregate_group_results(
                results,
                started=started,
                execution_mode=exec_mode,
                active_keys=active_count,
                max_concurrency=max_conc,
            )

        # 0-1 active keys: run 2 merged groups to cut single-account TPM usage
        active_groups: list[tuple[str, list[str], str | None, int]] = []
        for idx, (g_name, g_agents) in enumerate(AGENT_GROUPS):
            chosen = [a for a in g_agents if enabled_set is None or a in enabled_set]
            if chosen:
                active_groups.append((g_name, chosen, None, idx))

        if not active_groups:
            return {"findings": []}

        max_conc = min(MAX_SPECIALIST_CONCURRENCY, max(1, resolve_max_concurrency(max(1, active_count))))
        results = asyncio.run(_run_groups_bounded(state, active_groups, key_pool=key_pool, max_concurrency=max_conc))
        exec_mode = "parallel" if (active_count >= 2 and len(active_groups) > 1 and max_conc > 1) else "sequential"
        return _aggregate_group_results(
            results,
            started=started,
            execution_mode=exec_mode,
            active_keys=max(1, active_count),
            max_concurrency=max_conc,
        )
    finally:
        if key_pool is not None:
            key_pool.wipe()
