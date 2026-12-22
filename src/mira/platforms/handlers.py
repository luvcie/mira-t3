"""Platform-neutral webhook handlers — shared by the GitHub and GitLab
webhook layers. Each takes a provider/auth and operates through the engine;
none is tied to a specific platform's payload shape."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from mira.config import load_config
from mira.core.engine import ReviewEngine
from mira.core.review_status import tracker as review_tracker
from mira.dashboard.models_config import llm_config_for
from mira.fork.commands import extract_review_profile_command
from mira.fork.reactions import (
    ReviewReactions,
    maybe_recheck_after_thread_dismissal,
    maybe_run_auto_merge,
    pr_reaction_ref,
)
from mira.fork.review_catchup import (
    clear_pending_review,
    ensure_pending_review,
    is_t3_unreachable_error,
    notify_pending_work,
    should_defer_review_for_offline_t3,
)
from mira.fork.stage_routing import (
    build_stage_llms,
    create_stage_llm,
    has_stage_route,
    prepare_review_stage_llms,
)
from mira.index.store import IndexStore
from mira.llm import create_llm
from mira.llm.prompts.operator import with_operator_instructions
from mira.llm.prompts.review import build_conversation_prompt
from mira.llm.tool_schemas import SUBMIT_THREAD_REPLY_TOOL
from mira.llm.utils import strip_code_fences, strip_think_blocks
from mira.platforms.command_policy import is_command_allowed
from mira.platforms.mentions import strip_mentions
from mira.platforms.webhook_skips import SkipCallback, SkipReason, noop_skip

logger = logging.getLogger(__name__)

_REVIEW_KEYWORDS = {"review", "review this", "review this pr"}


_REJECT_KEYWORDS = {"reject", "dismiss", "resolve", "ignore"}

_REVIEW_REST_KEYWORDS = {"review-rest", "review rest", "rest", "continue"}

_HELP_KEYWORDS = {"help", "?", "commands"}

_THREAD_REPLY_ENV = Environment(
    loader=FileSystemLoader(
        str(Path(__file__).resolve().parents[1] / "llm" / "prompts" / "templates")
    ),
    trim_blocks=True,
    lstrip_blocks=True,
)

_THREAD_REPLY_TEMPLATE = _THREAD_REPLY_ENV.get_template("thread_reply.jinja2")

PAUSE_LABEL = "mira-paused"

_PAUSE_KEYWORDS = {"pause"}

_RESUME_KEYWORDS = {"resume"}


def classify_command(text: str, names: list[str], *, inline: bool = False) -> str:
    """Map a comment body to the command key used by command authorization."""
    normalized = strip_mentions(text, names).lower().strip()
    first_word = normalized.split()[0] if normalized.split() else ""
    if inline:
        return "reject" if first_word in _REJECT_KEYWORDS else "ask"
    if normalized in _REVIEW_KEYWORDS or extract_review_profile_command(text, names) is not None:
        return "review"
    if normalized in _REVIEW_REST_KEYWORDS:
        return "review_rest"
    if normalized in _HELP_KEYWORDS:
        return "help"
    if first_word in _PAUSE_KEYWORDS:
        return "pause"
    if first_word in _RESUME_KEYWORDS:
        return "resume"
    return "ask"


def _open_store(owner: str, repo: str, platform: str = "github") -> IndexStore:
    """Open an IndexStore for the given owner/repo."""
    return IndexStore.open(owner, repo, platform=platform)


def _help_message(bot_name: str) -> str:
    """Markdown help comment listing every command Mira understands."""
    if bot_name.lower() not in {"miracodeai", "mira"}:
        intro = (
            f"Mention `@{bot_name}` (preferred for this custom bot) in a PR comment "
            f"followed by one of these verbs (`@miracodeai` and `@mira` also work as aliases):"
        )
    else:
        intro = (
            f"Mention `@{bot_name}` in a PR comment followed by one of these verbs "
            f"(if this instance uses a custom GitHub App name, prefer mentioning that handle; "
            f"`@miracodeai` and `@mira` also work as aliases):"
        )
    return (
        f"### Mira commands\n\n"
        f"{intro}\n\n"
        f"| Command | What it does |\n"
        f"|---|---|\n"
        f"| `@{bot_name} review` | Re-run the full review on this PR. Supports `--profile fast|balanced|deep|security`. |\n"
        f"| `@{bot_name} deep-review` | Run a deep multi-perspective review (aliases: `fast-review`, `security-review`). |\n"
        f"| `@{bot_name} review-rest` | Review files that were skipped or not reviewed because a chunk failed. Aliases: `rest`, `continue`. |\n"
        f"| `@{bot_name} explain` | Ask Mira to explain the PR's changes and architecture. |\n"
        f"| `@{bot_name} pause` | Pause Mira on this PR. No more reviews until you resume. Adds a `mira-paused` label. |\n"
        f"| `@{bot_name} resume` | Resume Mira on a paused PR and re-review the latest diff. |\n"
        f"| `@{bot_name} help` | Show this message. Aliases: `?`, `commands`. |\n"
        f"| `@{bot_name} <anything else>` | Ask a free-form question about the PR. Mira will reply inline using the PR diff as context. |\n\n"
        f"On an inline review comment Mira posted, reply with `@{bot_name} reject` "
        f"(aliases: `dismiss`, `resolve`, `ignore`) to mark the thread resolved and "
        f"teach Mira not to make similar suggestions in the future.\n\n"
        f"To skip a PR entirely, include `@{bot_name} ignore` in the PR body.\n\n"
        f"Full docs: https://docs.miracode.ai/commands"
    )


def _build_stage_llms(
    config: Any, *, stage_overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    # Resolves create_llm/llm_config_for here so patching them on this module still works.
    return build_stage_llms(
        config,
        create_llm=create_llm,
        llm_config_for=llm_config_for,
        stage_overrides=stage_overrides,
    )


async def run_pr_review(
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    is_private: bool,
    bot_name: str,
    platform: str = "github",
    pr_title: str = "",
    head_sha: str = "",
    head_branch: str = "",
    on_skip: SkipCallback = noop_skip,
) -> None:
    """Platform-neutral review core: review a PR/MR and post the result.

    Shared by the GitHub and GitLab webhook handlers — everything here goes
    through the ``provider`` abstraction and the engine, so it's the same for
    every platform.
    """
    repo_full = f"{owner}/{repo}"
    current_task = asyncio.current_task()

    config_check = load_config()
    skip_globs = config_check.review.skip_branches
    if head_branch and any(fnmatch.fnmatchcase(head_branch, g) for g in skip_globs):
        logger.info("Skipping %s: branch %s matches review.skip_branches", pr_url, head_branch)
        clear_pending_review(platform, owner, repo, number, head_sha=head_sha)
        on_skip(SkipReason.SKIP_BRANCH)
        return

    if platform == "github" and await should_defer_review_for_offline_t3(config_check):
        ensure_pending_review(
            platform=platform,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_sha=head_sha,
            head_branch=head_branch,
            pr_title=pr_title,
            is_private=is_private,
            bot_name=bot_name,
        )
        logger.info("T3 Code is offline; deferring review of %s until T3 Code comes online", pr_url)
        notify_pending_work("t3_offline")
        return

    # Atomically claim the slot — skips duplicate deliveries for the same SHA
    # and cancels stale in-flight reviews when a newer head_sha arrives.
    if not review_tracker.try_start(
        repo_full, number, pr_title, pr_url, head_sha=head_sha, task=current_task
    ):
        on_skip(SkipReason.BUSY)
        logger.info("Review already in progress for %s, skipping", pr_url)
        return

    pr_ref = pr_reaction_ref(
        owner, repo, number, pr_url, pr_title=pr_title, head_sha=head_sha, head_branch=head_branch
    )
    reactions: ReviewReactions | None = None
    try:
        config = load_config()
        reactions = ReviewReactions(provider, pr_ref, config, bot_name)
        await reactions.started()
        config, stage_llms = await prepare_review_stage_llms(
            config,
            build=_build_stage_llms,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_branch=head_branch,
        )
        engine = ReviewEngine(
            config=config,
            provider=provider,
            bot_name=bot_name,
            **stage_llms,
        )

        from mira.dashboard.api import _app_db

        # Keep visibility current — the blast-radius filter relies on it to avoid
        # naming private repos in a public repo's review.
        try:
            _app_db.set_repo_visibility(owner, repo, is_private, platform=platform)
        except sqlite3.OperationalError as exc:
            logger.debug("set_repo_visibility failed (ignored): %s", exc)

        repo_record = _app_db.get_repo(owner, repo, platform=platform)
        is_indexed = bool(repo_record and repo_record.status == "ready")

        logger.info("Reviewing %s (indexed=%s)", pr_url, is_indexed)
        result = await engine.review_pr(pr_url)
        # Reactions settle before the slot frees, so a newer review never races them.
        await reactions.finished(result)
        review_tracker.complete(
            repo_full, number, head_sha=head_sha, t3_sessions=result.t3_sessions
        )
        clear_pending_review(platform, owner, repo, number, head_sha=head_sha)
    except asyncio.CancelledError:
        logger.info("Review cancelled (superseded by newer commit) for %s", pr_url)
        raise
    except Exception as exc:
        if platform == "github" and is_t3_unreachable_error(exc):
            ensure_pending_review(
                platform=platform,
                owner=owner,
                repo=repo,
                number=number,
                pr_url=pr_url,
                head_sha=head_sha,
                head_branch=head_branch,
                pr_title=pr_title,
                is_private=is_private,
                bot_name=bot_name,
            )
            logger.warning(
                "T3 Code became unreachable during review of %s; keeping queued for retry", pr_url
            )
            notify_pending_work("t3_offline")
        else:
            clear_pending_review(platform, owner, repo, number, head_sha=head_sha)
        if reactions is not None:
            await reactions.failed()
        review_tracker.fail(repo_full, number, str(exc), head_sha=head_sha)
        raise

    # The walkthrough comment already carries the "more accurate after indexing"
    # nudge for unindexed repos, so we don't post a separate note here — that
    # would repeat on every push.

    logger.info("Review complete for %s", pr_url)

    await maybe_run_auto_merge(
        config=config,
        provider=provider,
        owner=owner,
        repo=repo,
        number=number,
        pr_url=pr_url,
        head_sha=head_sha,
        result=result,
        bot_name=bot_name,
        platform=platform,
    )

    from mira.models import Severity, build_review_stats
    from mira.outbound_webhooks import (
        REVIEW_COMPLETED,
        REVIEW_HIGH_SEVERITY,
        dispatch_event,
    )

    stats = build_review_stats(result.comments)
    event_data = {
        "repo": repo_full,
        "pr_url": pr_url,
        "number": number,
        "comments": len(result.comments),
        "key_issues": len(result.key_issues),
        "severities": {sev.name.lower(): n for sev, n in stats.items()},
    }
    if result.outcome is not None:
        event_data["outcome"] = json.loads(result.outcome.to_json())
    await dispatch_event(REVIEW_COMPLETED, event_data)
    if any(sev >= Severity.WARNING for sev in stats):
        await dispatch_event(REVIEW_HIGH_SEVERITY, event_data)


async def run_pr_command(
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    question: str,
    actor: str,
    bot_name: str,
    platform: str = "github",
    pr_title: str = "",
    user_id: int | str | None = None,
    on_skip: SkipCallback = noop_skip,
) -> None:
    """Platform-neutral handler for an @-mention command on a PR/MR.

    Dispatches help / review / review-rest / free-form Q&A through the provider
    and engine. Shared by the GitHub and GitLab comment handlers.
    """
    repo_full = f"{owner}/{repo}"
    config = load_config()

    command = classify_command(question, [])
    if not await is_command_allowed(
        config,
        command,
        actor,
        provider=provider,
        owner=owner,
        repo=repo,
        user_id=user_id,
    ):
        if command in {"review", "review_rest"}:
            on_skip(SkipReason.DENIED)
        return

    # Pause/resume/reject have dedicated handlers; never fall through to a
    # paid free-form answer if one is misrouted here.
    if command not in {"review", "review_rest", "help", "ask"}:
        logger.warning("Command %r cannot run through run_pr_command", command)
        return

    requested_profile = extract_review_profile_command(question, [])
    if requested_profile:
        from mira.llm.t3code.profiles import apply_review_profile

        try:
            config = apply_review_profile(config, requested_profile)
        except ValueError as exc:
            pr_info_err = await provider.get_pr_info(pr_url)
            await provider.post_comment(pr_info_err, f"> @{actor}: {exc}")
            return

    if command in {"review", "review_rest"}:
        config, stage_llms = await prepare_review_stage_llms(
            config,
            build=_build_stage_llms,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            provider=provider,
            apply_profile=False,
        )
    else:
        stage_llms = _build_stage_llms(config)
    llm = stage_llms["llm"]

    is_review = command == "review"
    is_review_rest = command == "review_rest"
    is_help = command == "help"

    if is_help:
        pr_info_for_help = await provider.get_pr_info(pr_url)
        await provider.post_comment(pr_info_for_help, _help_message(bot_name))
        logger.info("Help requested on %s by @%s", pr_url, actor)
        return

    if is_review_rest:
        from mira.dashboard.api import _app_db

        progress = _app_db.get_pr_review_progress(owner, repo, number, platform=platform)
        if not progress or not progress.skipped_paths:
            on_skip(SkipReason.NO_REMAINING)
            pr_info_for_reply = await provider.get_pr_info(pr_url)
            await provider.post_comment(
                pr_info_for_reply,
                f"> @{actor}: nothing left to review — every file in this "
                "PR has already been covered. 🎉",
            )
            return
        engine = ReviewEngine(
            config=config,
            provider=provider,
            bot_name=bot_name,
            **stage_llms,
        )
        engine._review_only_paths = set(progress.skipped_paths)  # type: ignore[attr-defined]
        if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
            on_skip(SkipReason.BUSY)
            logger.info("Review already in progress for %s, skipping", pr_url)
            return
        reactions = ReviewReactions(
            provider,
            pr_reaction_ref(owner, repo, number, pr_url, pr_title=pr_title),
            config,
            bot_name,
        )
        await reactions.started()
        logger.info(
            "review-rest on %s by @%s — %d file(s)", pr_url, actor, len(progress.skipped_paths)
        )
        try:
            res = await engine.review_pr(pr_url)
            await reactions.finished(res)
            review_tracker.complete(repo_full, number, t3_sessions=res.t3_sessions)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await reactions.failed()
            review_tracker.fail(repo_full, number, str(exc))
            raise
        logger.info("Review complete for %s (review-rest)", pr_url)
    elif is_review:
        engine = ReviewEngine(
            config=config,
            provider=provider,
            bot_name=bot_name,
            **stage_llms,
        )
        if not review_tracker.try_start(repo_full, number, pr_title, pr_url):
            on_skip(SkipReason.BUSY)
            logger.info("Review already in progress for %s, skipping", pr_url)
            return
        reactions = ReviewReactions(
            provider,
            pr_reaction_ref(owner, repo, number, pr_url, pr_title=pr_title),
            config,
            bot_name,
        )
        await reactions.started()
        logger.info(
            "Re-review triggered for %s by @%s (profile=%s)",
            pr_url,
            actor,
            requested_profile or config.review.profile or "default",
        )
        try:
            res = await engine.review_pr(pr_url)
            await reactions.finished(res)
            review_tracker.complete(repo_full, number, t3_sessions=res.t3_sessions)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await reactions.failed()
            review_tracker.fail(repo_full, number, str(exc))
            raise
        logger.info("Review complete for %s (command)", pr_url)
        # The SHA review_pr fetched before reviewing. Never re-fetch here: a push
        # during the review would pin auto-merge to unreviewed code. Empty fails closed.
        cmd_head_sha = getattr(getattr(engine, "_pr_info", None), "head_sha", "") or ""
        await maybe_run_auto_merge(
            config=config,
            provider=provider,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_sha=cmd_head_sha,
            result=res,
            bot_name=bot_name,
            platform=platform,
        )
    else:
        chat_llm = await create_stage_llm(
            config,
            "chat",
            create_llm=create_llm,
            llm_config_for=llm_config_for,
            fallback_llm=None if has_stage_route(config, "chat") else llm,
        )
        prompt_question = (
            "Explain the purpose, architecture, key changes, and potential risks of this pull request."
            if question.strip().lower() == "explain"
            else question
        )
        pr_info = await provider.get_pr_info(pr_url)
        diff_text = await provider.get_pr_diff(pr_info)
        messages = build_conversation_prompt(
            question=prompt_question,
            diff_text=diff_text,
            pr_title=pr_info.title,
            pr_description=pr_info.description,
            custom_instructions=config.review.custom_instructions,
        )
        response = await chat_llm.complete(messages, json_mode=False)
        await provider.post_comment(pr_info, f"> @{actor} asked: {question}\n\n{response}")
        logger.info("Replied to comment on %s", pr_url)


async def run_thread_reply(
    provider: Any,
    pr_info: Any,
    human_reply: str,
    comment_id: int,
    *,
    original_suggestion: str = "",
    thread_id: str | None = None,
    comment_node_id: str | None = None,
    comment_path: str = "",
    comment_line: int = 0,
    actor: str = "",
    bot_name: str = "miracodeai",
    platform: str = "github",
    user_id: int | str | None = None,
) -> None:
    """Platform-neutral free-form thread reply with intent classification.

    The LLM classifies the human's message and we respond accordingly:
    ``disagreement`` → reply + resolve the thread + record a ``rejected``
    feedback signal (same learning signal as an explicit reject); ``question``
    → answer, leave open; ``agreement`` / ``other`` → acknowledge, leave open.
    """
    config = load_config()
    if not await is_command_allowed(
        config,
        "ask",
        actor,
        provider=provider,
        owner=pr_info.owner,
        repo=pr_info.repo,
        user_id=user_id,
    ):
        return
    llm = await create_stage_llm(
        config,
        "indexing",
        create_llm=create_llm,
        llm_config_for=llm_config_for,
    )
    prompt = _THREAD_REPLY_TEMPLATE.render(
        user_reply=human_reply or "(empty)",
        original_suggestion=original_suggestion,
    )
    # Tool calling forces a schema-valid result — more reliable than parsing
    # free-form JSON. The provider's tenacity decorator retries transient fails.
    try:
        raw = await llm.complete_with_tools(
            messages=with_operator_instructions(
                [{"role": "user", "content": prompt}], config.review.custom_instructions
            ),
            tools=[SUBMIT_THREAD_REPLY_TOOL],
            temperature=0.0,
        )
        data = json.loads(strip_think_blocks(strip_code_fences(raw))) if raw else {}
    except Exception as exc:
        logger.warning("Free-form thread reply LLM call failed: %s", exc)
        return

    intent = str(data.get("intent", "other")).lower()
    reply_text = str(data.get("reply", "")).strip()
    if not reply_text:
        logger.warning("Free-form thread reply: empty reply (intent=%s). Skipping.", intent)
        return

    try:
        await provider.reply_to_review_comment(pr_info, comment_id, reply_text)
    except Exception as exc:
        logger.warning("Failed to post thread reply: %s", exc)
        return

    # A free-form disagreement is an implicit ``reject``: resolving the thread
    # and recording feedback must honour the reject policy, not just ``ask``.
    if intent == "disagreement" and await is_command_allowed(
        config,
        "reject",
        actor,
        provider=provider,
        owner=pr_info.owner,
        repo=pr_info.repo,
        user_id=user_id,
    ):
        resolved_count = 0
        try:
            tid = thread_id
            if tid is None and comment_node_id:
                tid = await provider.get_thread_id_for_comment(comment_node_id, pr_info)
            if tid:
                resolved_count = await provider.resolve_threads(pr_info, [tid])
        except Exception as exc:
            logger.warning("Failed to resolve disagreement thread: %s", exc)
        try:
            store = _open_store(pr_info.owner, pr_info.repo, platform)
            try:
                store.record_feedback(
                    pr_number=pr_info.number,
                    pr_url=pr_info.url,
                    comment_path=comment_path,
                    comment_line=comment_line,
                    comment_category="",
                    comment_severity="",
                    comment_title="",
                    signal="rejected",
                    actor=actor,
                )
            finally:
                store.close()
        except Exception as fb_err:
            logger.debug("Failed to record disagreement feedback: %s", fb_err)
        if resolved_count:
            await maybe_recheck_after_thread_dismissal(
                provider=provider,
                pr_info=pr_info,
                bot_name=bot_name,
                actor=actor,
                user_id=user_id,
                platform=platform,
            )

    logger.info("Thread reply (%s) on %s: %s", intent, pr_info.url, reply_text[:80])


async def run_pr_merged_learning(
    provider: Any,
    pr_info: Any,
    bot_name: str,
    merged_by: str,
    platform: str = "github",
) -> None:
    """Platform-neutral merge-time learning: record accept/reject + human-review
    signals and synthesize rules. Shared by GitHub and GitLab."""
    from mira.providers.formatting import parse_bot_comment_metadata

    owner, repo, number, pr_url = pr_info.owner, pr_info.repo, pr_info.number, pr_info.url
    store = _open_store(owner, repo, platform)
    accepted = 0
    human_recorded = 0
    deterministic_rules = 0
    llm_rules = 0
    try:
        existing = store.list_feedback(limit=2000)
        if any(
            e.signal in ("accepted", "human_review") and e.pr_number == number for e in existing
        ):
            logger.info("PR %s already processed for merge-time learning", pr_url)
            return
        rejected_locations = {
            (e.comment_path, e.comment_line)
            for e in existing
            if e.signal == "rejected" and e.pr_number == number
        }

        try:
            bot_threads = await provider.get_all_bot_threads(pr_info)
        except Exception as exc:
            logger.warning("Failed to fetch bot threads for %s: %s", pr_url, exc)
            bot_threads = []

        bot_events: list[dict] = []
        for thread in bot_threads:
            if (thread.path, thread.line) in rejected_locations:
                continue
            meta = parse_bot_comment_metadata(thread.body)
            if not meta["category"]:
                continue
            bot_events.append(
                {
                    "pr_number": number,
                    "pr_url": pr_url,
                    "comment_path": thread.path,
                    "comment_line": thread.line,
                    "comment_category": meta["category"],
                    "comment_severity": meta["severity"],
                    "comment_title": meta["title"],
                    "signal": "accepted",
                    "actor": merged_by,
                    "pr_author": pr_info.author,
                }
            )

        try:
            human_comments = await provider.get_human_review_comments(pr_info, bot_name)
        except Exception as exc:
            logger.warning("Failed to fetch human review comments for %s: %s", pr_url, exc)
            human_comments = []

        human_events: list[dict] = []
        for hc in human_comments:
            body = (hc.body or "").strip()
            if not body:
                continue
            human_events.append(
                {
                    "pr_number": number,
                    "pr_url": pr_url,
                    "comment_path": hc.path,
                    "comment_line": hc.line,
                    "comment_category": "human_review",
                    "comment_severity": "",
                    "comment_title": body[:2000],
                    "signal": "human_review",
                    "actor": hc.author,
                    "pr_author": pr_info.author,
                }
            )

        if bot_events:
            store.record_bulk_feedback(bot_events)
            accepted = len(bot_events)
        if human_events:
            store.record_bulk_feedback(human_events)
            human_recorded = len(human_events)

        from mira.analysis.feedback import synthesize_from_human_reviews, synthesize_rules

        deterministic_rules = synthesize_rules(store)

        if human_recorded > 0:
            try:
                config = load_config()
                from mira.dashboard.models_config import llm_config_for

                indexing_llm = await create_stage_llm(
                    config,
                    "indexing",
                    create_llm=create_llm,
                    llm_config_for=llm_config_for,
                )
                llm_rules = await synthesize_from_human_reviews(
                    store, indexing_llm, include_author_metadata=config.llm.include_author_metadata
                )
            except Exception as exc:
                logger.warning("LLM rule synthesis failed for %s: %s", pr_url, exc)
    finally:
        store.close()

    logger.info(
        "PR merged %s: recorded %d accepted + %d human review events; "
        "upserted %d deterministic + %d LLM rules",
        pr_url,
        accepted,
        human_recorded,
        deterministic_rules,
        llm_rules,
    )
