"""Independent simplicity / anti-over-engineering review pass (fork feature).

Runs in parallel with the main and security passes when ``review.simplicity_pass``
is enabled, checking added code for dead branches, duplicated repo helpers,
single-caller wrappers, unasked options, and unnecessary dependencies.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from mira.config import load_config
from mira.core.passes import (
    DEFAULT_AGENTIC_MAX_HOPS,
    PassResult,
    _agentic_result,
    _chunk_failure,
    _response_excerpt,
    agentic_review_loop,
)
from mira.exceptions import ResponseParseError
from mira.llm.base import LLMProviderProtocol
from mira.llm.prompts.operator import with_operator_instructions
from mira.llm.prompts.review import (
    _get_template_env,
    _resolved_threads_block,
    build_file_context_string,
    split_system_prompt,
)
from mira.llm.response_parser import convert_to_review_comments, parse_llm_response
from mira.llm.tool_schemas import SUBMIT_REVIEW_TOOL
from mira.models import ChunkFailure, FileDiff, ReviewComment, Severity

logger = logging.getLogger(__name__)

_SKIP_FILENAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "cargo.lock",
        "go.sum",
        "gemfile.lock",
        "composer.lock",
        "flake.lock",
    }
)
_SKIP_SUFFIXES = (".lock", ".min.js", ".min.css", ".map", ".snap", ".svg", ".md", ".txt")


@dataclass
class _SimplicityScanOutcome:
    comments: list[ReviewComment] = field(default_factory=list)
    failure: ChunkFailure | None = None


def simplicity_relevant_files(files: list[FileDiff]) -> list[FileDiff]:
    """Filter out binary, lockfile, generated, and pure prose files."""
    out: list[FileDiff] = []
    for f in files:
        if f.is_binary or f.added_lines <= 0:
            continue
        low = f.path.lower()
        name = low.rsplit("/", 1)[-1]
        if name in _SKIP_FILENAMES or low.endswith(_SKIP_SUFFIXES):
            continue
        out.append(f)
    return out


def build_simplicity_review_prompt(
    files: list[FileDiff],
    pr_title: str = "",
    resolved_threads: list[dict] | None = None,
    custom_instructions: str = "",
) -> list[dict[str, str]]:
    """Build the simplicity-focused review prompt messages for the LLM."""
    env = _get_template_env()
    template = env.get_template("simplicity_review.jinja2")
    file_contexts = [build_file_context_string(f) for f in files]
    file_paths = [f.path for f in files]
    resolved_tag, resolved_block = _resolved_threads_block(resolved_threads)
    system_content = template.render(
        pr_title=pr_title,
        file_paths=file_paths,
        resolved_threads=resolved_threads,
        resolved_threads_tag=resolved_tag,
    )
    messages = [
        *split_system_prompt(system_content),
        {
            "role": "user",
            "content": "\n\n".join(([resolved_block] if resolved_block else []) + file_contexts),
        },
    ]
    return with_operator_instructions(messages, custom_instructions)


async def _simplicity_scan_once(
    simp_llm: LLMProviderProtocol,
    fallback_llm: LLMProviderProtocol,
    files: list[FileDiff],
    pr_title: str,
    executor: object | None = None,
    max_hops: int = DEFAULT_AGENTIC_MAX_HOPS,
    resolved_threads: list[dict] | None = None,
    custom_instructions: str = "",
) -> _SimplicityScanOutcome:
    messages = build_simplicity_review_prompt(
        files=files,
        pr_title=pr_title,
        resolved_threads=resolved_threads,
        custom_instructions=custom_instructions,
    )
    raw = ""
    hops: int | None = None
    loop_error = ""
    if executor is not None:
        try:
            result = _agentic_result(
                await agentic_review_loop(simp_llm, messages, executor, max_hops=max_hops)
            )
            raw = result.raw_arguments
            hops = result.hops or None
            loop_error = result.error or ""
        except Exception as exc:
            logger.warning(
                "Simplicity pass agentic loop failed (%s); falling back to one-shot",
                exc,
            )
            loop_error = f"{type(exc).__name__}: {_response_excerpt(str(exc))}"
            raw = ""

    try:
        if not raw:
            raw = await simp_llm.complete_with_tools(
                messages=messages,
                tools=[SUBMIT_REVIEW_TOOL],
                temperature=0.0,
                force_tool="submit_review",
            )
    except Exception as exc:
        if simp_llm is not fallback_llm:
            logger.warning(
                "Simplicity pass on simplicity tier failed (%s); retrying on review LLM",
                exc,
            )
            try:
                raw = await fallback_llm.complete_with_tools(
                    messages=messages,
                    tools=[SUBMIT_REVIEW_TOOL],
                    temperature=0.0,
                    force_tool="submit_review",
                )
            except Exception as exc2:
                logger.warning("Simplicity review pass failed: %s", exc2)
                return _SimplicityScanOutcome(
                    failure=_chunk_failure(
                        files,
                        "simplicity pass failed",
                        hops=hops,
                        excerpt=f"{exc2} {loop_error}".strip(),
                    )
                )
        else:
            logger.warning("Simplicity review pass failed: %s", exc)
            return _SimplicityScanOutcome(
                failure=_chunk_failure(
                    files,
                    "simplicity pass failed",
                    hops=hops,
                    excerpt=f"{exc} {loop_error}".strip(),
                )
            )

    try:
        parsed = parse_llm_response(raw)
        comments = convert_to_review_comments(parsed, diff_files=files)
    except ResponseParseError as exc:
        logger.warning("Simplicity review pass parse error: %s", exc)
        return _SimplicityScanOutcome(
            failure=_chunk_failure(
                files,
                "simplicity response parse error",
                hops=hops,
                excerpt=raw,
            )
        )
    except Exception as exc:
        logger.warning("Simplicity review pass conversion failed: %s", exc)
        return _SimplicityScanOutcome(
            failure=_chunk_failure(
                files,
                "simplicity response conversion failed",
                hops=hops,
                excerpt=raw,
            )
        )

    for c in comments:
        c.category = "simplicity"
        c.source_pass = "simplicity"
        if c.severity > Severity.WARNING:
            c.severity = Severity.WARNING
    if comments:
        logger.info("Simplicity pass produced %d candidate comment(s)", len(comments))
    return _SimplicityScanOutcome(comments=comments)


def simplicity_target_files(files: list[FileDiff], min_added_lines: int = 25) -> list[FileDiff]:
    """Return code files to review, or empty list when below ``min_added_lines``."""
    target = simplicity_relevant_files(files)
    if not target or sum(f.added_lines for f in target) < min_added_lines:
        return []
    return target


async def simplicity_review_pass(
    llm: LLMProviderProtocol,
    files: list[FileDiff],
    pr_title: str = "",
    *,
    simplicity_llm: LLMProviderProtocol | None = None,
    min_added_lines: int = 25,
    agentic_executor_factory: Callable[[], object] | None = None,
    max_hops: int = DEFAULT_AGENTIC_MAX_HOPS,
    resolved_threads: list[dict] | None = None,
    custom_instructions: str = "",
) -> PassResult:
    """Dedicated simplicity / anti-over-engineering review pass.

    Skips small diffs (total added lines across code files below ``min_added_lines``)
    so tiny fixes don't pay an extra LLM call. Returns empty ``PassResult`` on failure
    so a transient error never breaks the main review.
    """
    target_files = simplicity_target_files(files, min_added_lines=min_added_lines)
    if not target_files:
        return PassResult()

    simp_llm = simplicity_llm or llm
    cfg = load_config()
    budget = int(cfg.llm.max_context_tokens * 0.75)
    from mira.core.chunker import chunk_files

    chunks = chunk_files(
        target_files,
        budget,
        provider=simp_llm if hasattr(simp_llm, "count_tokens") else None,
    )
    if len(chunks) <= 1:
        outcome = await _simplicity_scan_once(
            simp_llm,
            llm,
            target_files,
            pr_title,
            executor=agentic_executor_factory() if agentic_executor_factory else None,
            max_hops=max_hops,
            resolved_threads=resolved_threads,
            custom_instructions=custom_instructions,
        )
        single_failures = [outcome.failure] if outcome.failure else []
        return PassResult(outcome.comments, single_failures)

    logger.info(
        "Simplicity pass: splitting %d files into %d chunks (single-call budget %d tokens)",
        len(target_files),
        len(chunks),
        budget,
    )
    sem = asyncio.Semaphore(cfg.review.max_concurrent_chunks)

    async def _bounded(chunk_files_list: list[FileDiff]) -> _SimplicityScanOutcome:
        async with sem:
            return await _simplicity_scan_once(
                simp_llm,
                llm,
                chunk_files_list,
                pr_title,
                executor=agentic_executor_factory() if agentic_executor_factory else None,
                max_hops=max_hops,
                resolved_threads=resolved_threads,
                custom_instructions=custom_instructions,
            )

    results = await asyncio.gather(*[_bounded(c.files) for c in chunks])
    comments: list[ReviewComment] = []
    failures: list[ChunkFailure] = []
    for index, outcome in enumerate(results):
        comments.extend(outcome.comments)
        if outcome.failure:
            outcome.failure.chunk_index = index
            failures.append(outcome.failure)
    return PassResult(comments, failures)
