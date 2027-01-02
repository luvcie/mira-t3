"""PR main-post reactions and the post-review auto-merge hook (fork feature).

Kept out of upstream modules so syncing with miracodeai/mira stays conflict-light.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_THREAD_BLOCKED_KEY = "fork.thread_blocked_reviews"
_THREAD_BLOCKED_MAX_AGE_SECONDS = 72 * 3600
_RECHECK_MAX_ATTEMPTS = 3
_RECHECK_RETRY_SECONDS = 5.0
_thread_blocked_lock = threading.Lock()


def _tb_db() -> Any:
    from mira.dashboard.api import _app_db

    return _app_db


def _thread_blocked_key(platform: str, owner: str, repo: str, number: int) -> str:
    return f"{platform}:{owner}/{repo}#{number}".lower()


def _load_thread_blocked() -> dict[str, dict[str, Any]]:
    db = _tb_db()
    if db is None:
        return {}
    now_ts = time.time()
    raw_text = db.get_setting(_THREAD_BLOCKED_KEY)
    try:
        raw = json.loads(raw_text or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): dict(v)
        for k, v in raw.items()
        if isinstance(v, dict)
        and isinstance(v.get("saved_at"), (int, float))
        and (now_ts - float(v["saved_at"])) <= _THREAD_BLOCKED_MAX_AGE_SECONDS
    }


def _save_thread_blocked(key: str, entry: dict[str, Any], *, only_if_absent: bool = False) -> None:
    db = _tb_db()
    if db is None:
        return
    try:
        with _thread_blocked_lock:
            entries = _load_thread_blocked()
            if only_if_absent and key in entries:
                return
            entries[key] = entry
            db.set_setting(_THREAD_BLOCKED_KEY, json.dumps(entries))
    except Exception as exc:
        logger.debug("Could not save thread-blocked review %s: %s", key, exc)


def _drop_thread_blocked(key: str, *, expected_sha: str | None = None) -> bool:
    db = _tb_db()
    if db is None:
        return False
    try:
        with _thread_blocked_lock:
            entries = _load_thread_blocked()
            existing = entries.get(key)
            if existing is None:
                return False
            if expected_sha is not None and str(existing.get("head_sha") or "") != expected_sha:
                return False
            entries.pop(key, None)
            db.set_setting(_THREAD_BLOCKED_KEY, json.dumps(entries))
            return True
    except Exception as exc:
        logger.debug("Could not drop thread-blocked review %s: %s", key, exc)
        return False


def _is_thread_blocked_review(result: Any, *, head_sha: str) -> bool:
    """Return True when a complete review was held back only by open findings/threads."""
    if not head_sha:
        return False
    if (
        getattr(result, "failed_chunks", None)
        or getattr(result, "security_failures", None)
        or getattr(result, "unverified_findings", None)
    ):
        return False
    wt = getattr(result, "walkthrough", None)
    if wt is None:
        return False
    cs = getattr(wt, "confidence_score", None)
    label = str(getattr(cs, "label", "") or "")
    comments = getattr(result, "comments", None) or []
    key_issues = getattr(result, "key_issues", None) or []
    return bool(comments or key_issues or label == "Earlier findings still open")


def review_outcome_reaction(result: Any) -> str | None:
    """Choose the PR main-post emoji reaction for a finished review.

    Returns ``"heart"`` for a clean 5/5 review, ``"+1"`` for a positive but
    imperfect review (4/5, or only suggestions/nitpicks when walkthrough is off),
    and ``None`` for negative or incomplete reviews (<=3/5, blockers, or failed
    chunks).
    """
    from mira.models import Severity

    if getattr(result, "failed_chunks", None) or getattr(result, "security_failures", None):
        return None

    comments = getattr(result, "comments", None) or []
    has_blocker = any(getattr(c, "severity", None) == Severity.BLOCKER for c in comments)
    has_warning = any(getattr(c, "severity", None) == Severity.WARNING for c in comments)
    if has_blocker:
        return None

    wt = getattr(result, "walkthrough", None)
    cs = getattr(wt, "confidence_score", None) if wt is not None else None
    score = getattr(cs, "score", None) if cs is not None else None
    if isinstance(score, int) and not isinstance(score, bool):
        if score >= 5 and not has_warning:
            return "heart"
        if score == 4:
            return "+1"
        return None

    if has_warning:
        return None
    return "heart" if not comments else "+1"


def pr_reaction_ref(
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    *,
    pr_title: str = "",
    head_sha: str = "",
    head_branch: str = "",
) -> Any:
    from mira.models import PRInfo

    return PRInfo(
        title=pr_title,
        description="",
        base_branch="",
        head_branch=head_branch,
        url=pr_url,
        number=number,
        owner=owner,
        repo=repo,
        head_sha=head_sha,
    )


async def _safe_add_reaction(provider: Any, pr_ref: Any, reaction: str) -> None:
    fn = getattr(provider, "add_pr_reaction", None)
    if not callable(fn):
        return
    try:
        res = fn(pr_ref, reaction)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.debug("Failed to add %r reaction on %s: %s", reaction, pr_ref.url, exc)


async def _safe_remove_reaction(
    provider: Any, pr_ref: Any, reaction: str, *, bot_name: str
) -> None:
    fn = getattr(provider, "remove_pr_reaction", None)
    if not callable(fn):
        return
    try:
        res = fn(pr_ref, reaction, bot_login=bot_name)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.debug("Failed to remove %r reaction on %s: %s", reaction, pr_ref.url, exc)


async def react_review_started(provider: Any, pr_ref: Any, *, bot_name: str, enabled: bool) -> None:
    if not enabled:
        return
    await asyncio.gather(
        _safe_add_reaction(provider, pr_ref, "eyes"),
        _safe_remove_reaction(provider, pr_ref, "+1", bot_name=bot_name),
        _safe_remove_reaction(provider, pr_ref, "heart", bot_name=bot_name),
        return_exceptions=True,
    )


async def react_review_finished(
    provider: Any, pr_ref: Any, result: Any, *, bot_name: str, enabled: bool
) -> None:
    if not enabled:
        return
    outcome = review_outcome_reaction(result)
    tasks = [_safe_remove_reaction(provider, pr_ref, "eyes", bot_name=bot_name)]
    if outcome == "heart":
        tasks.append(_safe_add_reaction(provider, pr_ref, "heart"))
        tasks.append(_safe_remove_reaction(provider, pr_ref, "+1", bot_name=bot_name))
    elif outcome == "+1":
        tasks.append(_safe_add_reaction(provider, pr_ref, "+1"))
        tasks.append(_safe_remove_reaction(provider, pr_ref, "heart", bot_name=bot_name))
    else:
        tasks.append(_safe_remove_reaction(provider, pr_ref, "+1", bot_name=bot_name))
        tasks.append(_safe_remove_reaction(provider, pr_ref, "heart", bot_name=bot_name))
    await asyncio.gather(*tasks, return_exceptions=True)


async def react_review_failed(provider: Any, pr_ref: Any, *, bot_name: str, enabled: bool) -> None:
    if not enabled:
        return
    await _safe_remove_reaction(provider, pr_ref, "eyes", bot_name=bot_name)


async def react_pr_merged(provider: Any, pr_ref: Any, *, enabled: bool) -> None:
    if not enabled:
        return
    await _safe_add_reaction(provider, pr_ref, "rocket")


# Seconds between auto-merge re-checks while CI is still running.
CI_POLL_SECONDS = 30.0
# One background CI wait per PR, keyed by "platform:owner/repo#number"; a newer one
# replaces it. Waits are also saved (fork/ci_wait_store.py) and resumed after a restart.
_ci_waits: dict[str, asyncio.Task[None]] = {}
# Token of the newest evaluation per PR; only it may approve, merge, or start/keep a wait.
# Entries are removed once that evaluation ends without leaving a wait behind.
_ci_generation: dict[str, object] = {}


async def maybe_run_auto_merge(
    *,
    config: Any,
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_sha: str,
    result: Any,
    bot_name: str,
    platform: str,
    wait_until: float | None = None,
) -> None:
    """Evaluate deployment-only safe auto-approve/auto-merge after a completed review.

    If CI is the only blocker and still running, re-check in the background until it
    finishes (up to ``auto_merge.ci_wait_minutes``) so a 5/5 review does not miss the merge.
    ``wait_until`` (epoch seconds) keeps the original deadline when a saved wait resumes.
    """
    from mira.fork import ci_wait_store

    # The newest evaluation owns the PR: drop any wait still holding an older review result.
    key = f"{platform}:{owner}/{repo}#{number}"
    tb_key = _thread_blocked_key(platform, owner, repo, number)
    _drop_thread_blocked(tb_key)
    token = object()
    _ci_generation[key] = token
    previous = _ci_waits.pop(key, None)
    if previous is not None and not previous.done():
        previous.cancel()
    ci_wait_store.drop(key)

    def is_current() -> bool:
        return _ci_generation.get(key) is token

    def release() -> None:
        if is_current():
            del _ci_generation[key]

    policy = config.auto_merge.for_repo(f"{owner}/{repo}", platform)
    if policy.enabled is not True or platform not in ("github", "forgejo"):
        release()
        return

    async def attempt() -> Any:
        from mira.core.auto_merge import maybe_auto_merge

        outcome = await maybe_auto_merge(
            cfg=policy,
            provider=provider,
            owner=owner,
            repo=repo,
            number=number,
            pr_url=pr_url,
            head_sha=head_sha,
            result=result,
            bot_name=bot_name,
            platform=platform,
            reviewer_label=result.reviewer_label,
            still_current=is_current,
        )
        if outcome.merged:
            pr_ref = pr_reaction_ref(owner, repo, number, pr_url, head_sha=head_sha)
            await react_pr_merged(provider, pr_ref, enabled=config.review.pr_reactions is True)
        return outcome

    if wait_until is None:
        wait_until = time.time() + policy.ci_wait_minutes * 60

    async def wait_for_ci() -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + (wait_until - time.time())
        try:
            while (remaining := deadline - loop.time()) > 0:
                # The last sleep ends at the deadline, so the final check runs right then.
                await asyncio.sleep(min(CI_POLL_SECONDS, remaining))
                if not is_current() or not (await attempt()).ci_pending:
                    return
            logger.info("Auto-merge gave up waiting for CI on %s", pr_url)
        except Exception as exc:
            logger.warning("Auto-merge CI wait failed for %s: %s", pr_url, exc)

    try:
        outcome = await attempt()
    except asyncio.CancelledError:
        release()
        raise
    except Exception as exc:
        logger.warning("Auto-merge evaluation failed for %s: %s", pr_url, exc)
        release()
        return
    # A newer evaluation that started while this one awaited owns the PR now.
    if (
        outcome.ci_pending
        and policy.ci_wait_minutes > 0
        and wait_until > time.time()
        and is_current()
    ):
        logger.info("Auto-merge waiting for CI on %s", pr_url)
        task = asyncio.create_task(wait_for_ci())
        _ci_waits[key] = task
        confidence = result.walkthrough.confidence_score if result.walkthrough else None
        ci_wait_store.save(
            key,
            {
                "platform": platform,
                "owner": owner,
                "repo": repo,
                "number": number,
                "pr_url": pr_url,
                "head_sha": head_sha,
                "bot_name": bot_name,
                "score": confidence.score if confidence else policy.min_confidence,
                "reviewer_label": result.reviewer_label,
                "wait_until": wait_until,
            },
        )

        def _forget(done: asyncio.Task[None]) -> None:
            if _ci_waits.get(key) is done:
                del _ci_waits[key]
            # A shutdown cancels the wait but keeps it saved for the next start; a newer
            # evaluation already took over the saved entry.
            if not done.cancelled() and is_current():
                ci_wait_store.drop(key)
            release()

        task.add_done_callback(_forget)
    else:
        if (
            not outcome.merged
            and not outcome.ci_pending
            and is_current()
            and _is_thread_blocked_review(result, head_sha=head_sha)
        ):
            _save_thread_blocked(
                tb_key,
                {
                    "head_sha": head_sha,
                    "bot_name": bot_name,
                    "saved_at": time.time(),
                },
            )
        release()


async def maybe_recheck_after_thread_dismissal(
    *,
    provider: Any,
    pr_info: Any,
    bot_name: str,
    platform: str = "github",
) -> bool:
    """Trigger a fresh automatic re-review when the last open bot thread is dismissed.

    Runs only if the latest review on this exact head SHA was complete and held
    back by open findings/threads, zero unresolved bot threads remain on the
    live PR, and the DB confirms this head SHA is still the last reviewed SHA.
    Delegates to ``run_pr_review`` (so interactive review-command ACLs do not
    block an authorized thread dismissal) and retries transient failures or
    brief busy races in-band while the head SHA remains unchanged.
    """
    owner, repo, number = pr_info.owner, pr_info.repo, pr_info.number
    tb_key = _thread_blocked_key(platform, owner, repo, number)
    try:
        with _thread_blocked_lock:
            saved = _load_thread_blocked().get(tb_key)
    except Exception as exc:
        logger.debug("Could not load thread-blocked reviews on %s: %s", pr_info.url, exc)
        return False
    if not saved:
        return False

    saved_sha = str(saved.get("head_sha") or "")
    if not saved_sha:
        _drop_thread_blocked(tb_key, expected_sha="")
        return False

    effective_bot_name = str(saved.get("bot_name") or bot_name)

    from mira.core.review_status import tracker as review_tracker

    repo_full_lower = f"{owner}/{repo}".lower()
    if any(
        j.repo.lower() == repo_full_lower and j.pr_number == number
        for j in review_tracker.get_active()
    ):
        return False

    try:
        unresolved = await provider.get_unresolved_bot_threads(pr_info, effective_bot_name)
    except Exception as exc:
        logger.debug(
            "Could not check unresolved threads after dismissal on %s: %s", pr_info.url, exc
        )
        return False
    if unresolved:
        return False

    try:
        live_pr = await provider.get_pr_info(pr_info.url)
    except Exception as exc:
        logger.debug("Could not fetch live PR after dismissal on %s: %s", pr_info.url, exc)
        return False
    if not live_pr.head_sha or live_pr.head_sha != saved_sha:
        _drop_thread_blocked(tb_key, expected_sha=saved_sha)
        return False

    db = _tb_db()
    if db is None:
        return False
    try:
        last_sha = db.get_last_reviewed_sha(owner, repo, number, platform=platform)
    except Exception as exc:
        logger.debug("Could not read last_reviewed_sha after dismissal on %s: %s", pr_info.url, exc)
        return False
    if not last_sha:
        return False
    if last_sha != saved_sha:
        _drop_thread_blocked(tb_key, expected_sha=saved_sha)
        return False

    try:
        repo_rec = db.get_repo(owner, repo, platform=platform)
    except Exception:
        repo_rec = None
    # Fail closed on missing/failed lookup: treat as public so blast-radius
    # filtering never exposes private repo names on a public PR.
    is_private = bool(repo_rec.private) if repo_rec is not None else False

    if not _drop_thread_blocked(tb_key, expected_sha=saved_sha):
        return False

    from mira.platforms.handlers import run_pr_review
    from mira.platforms.webhook_skips import SkipReason

    pr_url = live_pr.url or pr_info.url
    pr_title = live_pr.title or pr_info.title
    head_branch = live_pr.head_branch or pr_info.head_branch
    logger.info(
        "All bot threads resolved on %s (%s); triggering fresh re-review",
        pr_url,
        saved_sha[:8],
    )
    try:
        for attempt in range(1, _RECHECK_MAX_ATTEMPTS + 1):
            if attempt > 1:
                await asyncio.sleep(_RECHECK_RETRY_SECONDS)
                try:
                    latest_pr = await provider.get_pr_info(pr_url)
                except Exception as exc:
                    logger.warning(
                        "Post-dismissal re-review check failed for %s (%s) [attempt %d/%d]: %s",
                        pr_url,
                        saved_sha[:8],
                        attempt,
                        _RECHECK_MAX_ATTEMPTS,
                        exc,
                    )
                    continue
                if latest_pr.head_sha != saved_sha:
                    logger.info(
                        "Stopping post-dismissal re-review for %s: head moved from %s to %s",
                        pr_url,
                        saved_sha[:8],
                        (latest_pr.head_sha or "?")[:8],
                    )
                    return False

            skipped: list[SkipReason] = []
            try:
                await run_pr_review(
                    provider=provider,
                    owner=owner,
                    repo=repo,
                    number=number,
                    pr_url=pr_url,
                    is_private=is_private,
                    bot_name=effective_bot_name,
                    platform=platform,
                    pr_title=pr_title,
                    head_sha=saved_sha,
                    head_branch=head_branch,
                    on_skip=skipped.append,
                )
            except Exception as exc:
                logger.warning(
                    "Post-dismissal re-review failed for %s (%s) [attempt %d/%d]: %s",
                    pr_url,
                    saved_sha[:8],
                    attempt,
                    _RECHECK_MAX_ATTEMPTS,
                    exc,
                )
                continue

            if not skipped:
                return True
            if SkipReason.BUSY not in skipped:
                _save_thread_blocked(tb_key, saved, only_if_absent=True)
                return False
            logger.info(
                "Post-dismissal re-review busy on %s (%s) [attempt %d/%d]; retrying",
                pr_url,
                saved_sha[:8],
                attempt,
                _RECHECK_MAX_ATTEMPTS,
            )
    except asyncio.CancelledError:
        _save_thread_blocked(tb_key, saved, only_if_absent=True)
        raise

    logger.warning(
        "Post-dismissal re-review gave up on %s (%s) after %d attempts",
        pr_url,
        saved_sha[:8],
        _RECHECK_MAX_ATTEMPTS,
    )
    _save_thread_blocked(tb_key, saved, only_if_absent=True)
    return False


class ReviewReactions:
    """Reaction lifecycle for one review: started, then finished or failed."""

    def __init__(self, provider: Any, pr_ref: Any, config: Any, bot_name: str) -> None:
        self.provider = provider
        self.pr_ref = pr_ref
        self.bot_name = bot_name
        self.enabled = config.review.pr_reactions is True

    async def started(self) -> None:
        await react_review_started(
            self.provider, self.pr_ref, bot_name=self.bot_name, enabled=self.enabled
        )

    async def finished(self, result: Any) -> None:
        await react_review_finished(
            self.provider, self.pr_ref, result, bot_name=self.bot_name, enabled=self.enabled
        )

    async def failed(self) -> None:
        await react_review_failed(
            self.provider, self.pr_ref, bot_name=self.bot_name, enabled=self.enabled
        )
