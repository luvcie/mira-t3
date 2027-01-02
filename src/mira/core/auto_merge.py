"""Greptile-inspired safe auto-approve and auto-merge engine for GitHub and Forgejo PRs.

All policy settings live under deployment-only ``auto_merge`` config (stripped
from untrusted per-repo ``.mira.yaml`` overlays). Before approving or merging,
every safety invariant is verified against both the review result and live
PR state, and the merge call is atomically pinned to ``head_sha``.

The two platforms share one engine. The few API calls that differ (CI status,
fix-round detection, the approve event and the merge call) sit behind ``_Forge``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import PurePosixPath
from typing import Any

import httpx

from mira.config import AutoMergeConfig
from mira.models import PRInfo, ReviewResult, Severity
from mira.providers.base import CHECK_RUN_NAME

logger = logging.getLogger(__name__)

_GITHUB_API_URL = os.environ.get("MIRA_GITHUB_API_URL", "https://api.github.com").rstrip("/")
_PASSING_CONCLUSIONS = frozenset({"success", "neutral", "skipped"})
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')
_MAX_GITHUB_PAGES = 30
_GITHUB_PAGE = {"per_page": 100}
# Forgejo caps page size at its MAX_RESPONSE_ITEMS (50 by default) and pages by Link header.
_FORGEJO_PAGE = {"limit": 50}
# Forgejo merge styles Mira can send as "Do", in the names default_merge_style uses.
_FORGEJO_MERGE_STYLES = frozenset(
    {"merge", "rebase", "rebase-merge", "squash", "fast-forward-only"}
)


@dataclass(frozen=True)
class AutoMergeOutcome:
    """Result of evaluating and optionally executing auto-approve / auto-merge."""

    eligible: bool
    approved: bool = False
    merged: bool = False
    changes_requested: bool = False
    reason: str = ""
    # True when the only blocker is CI that has not finished yet (worth re-checking later).
    ci_pending: bool = False


def _path_matches_pattern(path: str, pattern: str) -> bool:
    """Match a POSIX repo path against a glob pattern including ``**``."""
    clean_path = path.lstrip("/")
    clean_pat = pattern.lstrip("/")
    if fnmatch(clean_path, clean_pat):
        return True
    try:
        if PurePosixPath(clean_path).match(clean_pat):
            return True
    except ValueError:
        pass
    if clean_pat.startswith("**/") and fnmatch(clean_path, clean_pat[3:]):
        return True
    if "/**/" in clean_pat and fnmatch(clean_path, clean_pat.replace("/**/", "/")):
        return True
    if clean_pat.endswith("/**"):
        prefix = clean_pat[:-3].rstrip("/")
        if clean_path == prefix or clean_path.startswith(prefix + "/"):
            return True
    return False


def _next_link(response: httpx.Response) -> str | None:
    link_header = response.headers.get("link") or ""
    m = _NEXT_LINK_RE.search(link_header)
    return m.group(1) if m else None


async def _fetch_paginated(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    items_key: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Fetch all pages of a GitHub or Forgejo REST list endpoint; fails closed if capped."""
    collected: list[dict[str, Any]] = []
    next_url: str | None = url
    next_params = params
    for _ in range(_MAX_GITHUB_PAGES):
        if next_url is None:
            return collected, None
        resp = await client.get(next_url, params=next_params)
        if resp.status_code >= 400:
            return None, f"HTTP {resp.status_code}"
        data = resp.json()
        page_items = data.get(items_key) if (items_key and isinstance(data, dict)) else data
        if isinstance(page_items, list):
            collected.extend(it for it in page_items if isinstance(it, dict))
        next_url = _next_link(resp)
        next_params = None
    return None, "pagination limit exceeded"


def _for_platform(entries: list[str], platform: str) -> set[str]:
    """The lowercased allowlist entries that apply on ``platform``.

    ``forgejo:owner/repo`` (or ``github:...``) applies only on that forge. An entry with
    no prefix is GitHub-only, as it was before Forgejo support, so a list written for
    GitHub never authorizes a same-named repo or account on another forge.
    """
    out: set[str] = set()
    for raw in entries:
        entry = raw.strip().lower()
        scope, sep, rest = entry.partition(":")
        if sep:
            if scope == platform and rest.strip():
                out.add(rest.strip())
        elif entry and platform == "github":
            out.add(entry)
    return out


def _out_of_scope(cfg: AutoMergeConfig, repo_full: str, platform: str) -> str | None:
    """Why the policy does not cover this repository, or None when it does."""
    if not cfg.enabled:
        return "auto_merge disabled"
    if platform not in cfg.platforms:
        return f"platform {platform} not in auto_merge.platforms"
    if cfg.repos and repo_full.lower() not in _for_platform(cfg.repos, platform):
        return f"repo {repo_full} not in auto_merge.repos allowlist"
    return None


def _findings_to_fix(result: ReviewResult) -> int:
    """How many findings are serious enough to request changes for."""
    comments = sum(1 for c in result.comments if c.severity >= Severity.WARNING)
    return comments or len(result.key_issues)


def check_review_eligibility(
    cfg: AutoMergeConfig,
    repo_full: str,
    result: ReviewResult,
    platform: str = "github",
) -> tuple[bool, str]:
    """Deterministic pre-flight checks against the review result alone."""
    if out_of_scope := _out_of_scope(cfg, repo_full, platform):
        return False, out_of_scope

    if result.skipped_reason:
        return False, f"review skipped ({result.skipped_reason})"

    if result.skipped_paths:
        return False, f"review incomplete ({len(result.skipped_paths)} file(s) skipped)"

    if result.failed_chunks or result.failed_paths:
        return False, "review incomplete (one or more chunks failed)"

    if result.security_failures:
        return False, "security pass incomplete"

    wt = result.walkthrough
    cs = wt.confidence_score if wt is not None else None
    if cfg.require_walkthrough and cs is None:
        return False, "walkthrough confidence score missing"
    if cs is not None and cs.score < cfg.min_confidence:
        return False, f"confidence score {cs.score}/5 below required {cfg.min_confidence}/5"

    if result.key_issues:
        return False, f"{len(result.key_issues)} key issue(s) present"

    for comment in result.comments:
        if comment.severity >= Severity.WARNING:
            return False, f"review found {comment.severity.name.lower()} comment(s)"
        if not cfg.allow_suggestions:
            return False, f"review found {comment.severity.name.lower()} comment(s)"

    for changed_path in result.total_paths or result.reviewed_paths:
        for pat in cfg.exclude_paths:
            if _path_matches_pattern(changed_path, pat):
                return False, f"changed file {changed_path!r} matches exclude_paths {pat!r}"

    return True, "review eligible"


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


async def _check_ci_status(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    head_sha: str,
    bot_logins: frozenset[str] = frozenset(),
) -> tuple[bool, str, bool]:
    """Verify no external GitHub Check Runs or Commit Statuses are failing or pending.

    ``bot_logins`` is unused here; it keeps the signature shared with the Forgejo check.

    Returns ``(ok, reason, pending)``; ``pending`` means CI is still running, not failing.
    """
    check_runs, err = await _fetch_paginated(
        client,
        f"/repos/{owner}/{repo}/commits/{head_sha}/check-runs",
        params={"per_page": 100},
        items_key="check_runs",
    )
    if check_runs is None:
        return False, f"could not query check-runs ({err})", False
    # A failure anywhere wins over a still-running job, so it ends any CI wait at once.
    pending_reason = ""
    for run in check_runs:
        name = str(run.get("name") or "")
        if name == CHECK_RUN_NAME:
            continue
        status = str(run.get("status") or "")
        conclusion = str(run.get("conclusion") or "")
        if status != "completed":
            pending_reason = pending_reason or f"CI check {name!r} still {status or 'pending'}"
        elif conclusion not in _PASSING_CONCLUSIONS:
            return False, f"CI check {name!r} concluded with {conclusion!r}", False

    contexts, err = await _fetch_paginated(
        client,
        f"/repos/{owner}/{repo}/commits/{head_sha}/status",
        params={"per_page": 100},
        items_key="statuses",
    )
    if contexts is None:
        return False, f"could not query commit status ({err})", False
    for ctx in contexts:
        ctx_state = str(ctx.get("state") or "")
        if ctx_state == "pending":
            pending_reason = pending_reason or f"commit status {ctx.get('context')!r} is 'pending'"
        elif ctx_state != "success":
            return False, f"commit status {ctx.get('context')!r} is {ctx_state!r}", False

    if pending_reason:
        return False, pending_reason, True
    return True, "ci ok", False


async def _check_forgejo_ci_status(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    head_sha: str,
    bot_logins: frozenset[str] = frozenset(),
) -> tuple[bool, str, bool]:
    """Verify no external Forgejo commit status is failing or pending.

    Forgejo has no check runs: CI (Forgejo Actions included) reports commit statuses,
    and so does Mira itself under the ``Mira`` context. That status is skipped when one
    of ``bot_logins`` created it, and counts as CI when another known account did. One
    that can't be attributed (no creator, or ``bot_logins`` unknown) still blocks when
    failing or pending, but never counts as the CI run ``require_ci_success`` asks for.
    Returns ``(ok, reason, pending)`` like :func:`_check_ci_status`.
    """
    contexts, err = await _fetch_paginated(
        client,
        f"/repos/{owner}/{repo}/commits/{head_sha}/status",
        params=_FORGEJO_PAGE,
        items_key="statuses",
    )
    if contexts is None:
        return False, f"could not query commit status ({err})", False
    # A failure anywhere wins over a still-running job, so it ends any CI wait at once.
    pending_reason = ""
    seen_ci = False
    for ctx in contexts:
        name = str(ctx.get("context") or "")
        creator = _login(ctx.get("creator")).removesuffix("[bot]").lower()
        if name == CHECK_RUN_NAME and creator and creator in bot_logins:
            continue
        # A "Mira" status proves CI ran only when it is provably someone else's: Mira's
        # account is known and another account created it. Otherwise it could be Mira's
        # own review status, so it can still block but never satisfies the CI check.
        if name != CHECK_RUN_NAME or (bot_logins and creator):
            seen_ci = True
        # Each status carries its state as "status" (the combined object uses "state").
        ctx_state = str(ctx.get("status") or ctx.get("state") or "")
        if ctx_state == "pending":
            pending_reason = pending_reason or f"commit status {name!r} is 'pending'"
        elif ctx_state != "success":
            return False, f"commit status {name!r} is {ctx_state!r}", False

    if pending_reason:
        return False, pending_reason, True
    if not seen_ci:
        # CI may not have posted its first status yet: wait rather than merge untested.
        # A repo with no CI at all needs require_ci_success: false.
        return False, "no CI status reported yet", True
    return True, "ci ok", False


def _login(user: Any) -> str:
    """A user's login, from GitHub's ``login`` or Forgejo's ``login``/``username``."""
    user = user or {}
    return str(user.get("login") or user.get("username") or "")


async def _first_bot_reviewed_commit(
    client: httpx.AsyncClient, owner: str, repo: str, number: int, bot_login: str, page: dict
) -> str:
    """The commit of the bot's earliest review on the PR, or "" if none (or unreadable)."""
    reviews, _err = await _fetch_paginated(
        client, f"/repos/{owner}/{repo}/pulls/{number}/reviews", params=page
    )
    bot_norm = bot_login.removesuffix("[bot]").lower()
    # Oldest first. Forgejo also lists review requests as REQUEST_REVIEW entries, which are
    # not reviews, and keeps dismissed reviews in the list, flagged "dismissed".
    ordered = sorted(reviews or [], key=lambda rev: int(rev.get("id") or 0))
    return next(
        (
            str(rev.get("commit_id"))
            for rev in ordered
            if rev.get("commit_id")
            and not rev.get("dismissed")
            and str(rev.get("state") or "").upper() != "REQUEST_REVIEW"
            and _login(rev.get("user")).removesuffix("[bot]").lower() == bot_norm
        ),
        "",
    )


async def _has_fix_rounds(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    number: int,
    bot_login: str,
    head_sha: str,
    base_sha: str,
) -> bool:
    """Return True when commits were pushed on top of the first commit the bot reviewed.

    A force-push that rewrote history drops that commit from the PR, and a commit the
    base branch already absorbed (stacked PRs) is no longer part of this PR, so both
    keep their commits. Lookup errors fall back to False (plain merge).
    """
    first_reviewed = await _first_bot_reviewed_commit(
        client, owner, repo, number, bot_login, _GITHUB_PAGE
    )
    if not first_reviewed or first_reviewed == head_sha:
        return False
    if not base_sha:
        return False

    async def compare(base: str, head: str) -> str:
        """GitHub's status of head relative to base ("ahead", "behind", ...), or ""."""
        try:
            resp = await client.get(f"/repos/{owner}/{repo}/compare/{base}...{head}")
            return str(resp.json().get("status") or "") if resp.status_code < 300 else ""
        except (httpx.HTTPError, ValueError):
            return ""

    # Compare has no commit cap (the PR commits list stops at 250). Head "ahead" of the
    # reviewed commit means it is still in history; a force-push makes it "diverged".
    if await compare(first_reviewed, head_sha) != "ahead":
        return False
    # Reviewed commit "behind"/"identical" to base means base already contains it.
    return await compare(base_sha, first_reviewed) in ("ahead", "diverged")


async def _has_forgejo_fix_rounds(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    number: int,
    bot_login: str,
    head_sha: str,
    base_sha: str,
) -> bool:
    """Forgejo version of :func:`_has_fix_rounds`.

    Forgejo's compare endpoint has no ahead/behind status, but the PR commit list is
    exactly the commits on head that base lacks: the first reviewed commit is still
    part of the PR (not force-pushed away, not absorbed by base) when it is listed.
    Lookup errors fall back to False (plain merge).
    """
    first_reviewed = await _first_bot_reviewed_commit(
        client, owner, repo, number, bot_login, _FORGEJO_PAGE
    )
    if not first_reviewed or first_reviewed == head_sha:
        return False
    commits, _err = await _fetch_paginated(
        client,
        f"/repos/{owner}/{repo}/pulls/{number}/commits",
        params={**_FORGEJO_PAGE, "files": "false", "verification": "false"},
    )
    return any(str(c.get("sha") or "") == first_reviewed for c in commits or [])


async def _has_commits_by(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    number: int,
    logins: list[str],
    page: dict[str, Any] = _GITHUB_PAGE,
) -> bool:
    """Return True when a PR commit is authored by one of ``logins``.

    Fails safe: if the commit list cannot be read, report True so nothing is squashed.
    """
    if not logins:
        return False
    commits, _err = await _fetch_paginated(
        client, f"/repos/{owner}/{repo}/pulls/{number}/commits", params=page
    )
    if commits is None:
        return True
    wanted = {login.lower() for login in logins}
    return any(_login(c.get("author")).lower() in wanted for c in commits)


async def _has_human_changes_requested(
    client: httpx.AsyncClient,
    owner: str,
    repo: str,
    number: int,
    own_logins: frozenset[str],
    page: dict[str, Any] = _GITHUB_PAGE,
) -> bool:
    """Return True if the latest decisive human review on the PR requested changes."""
    reviews, _err = await _fetch_paginated(
        client,
        f"/repos/{owner}/{repo}/pulls/{number}/reviews",
        params=page,
    )
    if reviews is None:
        return True  # fail closed
    latest_by_user: dict[str, str] = {}
    own = {login.removesuffix("[bot]").lower() for login in own_logins}
    # Oldest first, so each reviewer's newest decisive review wins whatever order the
    # forge lists them in (GitHub already lists them oldest first).
    for rev in sorted(reviews, key=lambda r: int(r.get("id") or 0)):
        login = _login(rev.get("user")).removesuffix("[bot]").lower()
        if not login or login in own:
            continue
        state = str(rev.get("state") or "").upper()
        # Forgejo names it REQUEST_CHANGES and keeps the state of a dismissed review,
        # flagging it with "dismissed" instead.
        if state == "REQUEST_CHANGES":
            state = "CHANGES_REQUESTED"
        if rev.get("dismissed"):
            state = "DISMISSED"
        # A dismissed review has its own state rewritten to DISMISSED: skip it so it
        # neither blocks nor masks an earlier still-active CHANGES_REQUESTED.
        if state in {"APPROVED", "CHANGES_REQUESTED"}:
            latest_by_user[login] = state
    return any(state == "CHANGES_REQUESTED" for state in latest_by_user.values())


@dataclass(frozen=True)
class _Forge:
    """The few REST details where GitHub and Forgejo differ; the engine shares the rest."""

    label: str
    api_url: str
    headers: dict[str, str]
    page: dict[str, Any]
    approve_event: str
    check_ci: Callable[..., Any]
    has_fix_rounds: Callable[..., Any]
    forbidden_msg: str

    def merge_call(
        self, method: str, sha: str, pr: dict[str, Any], number: int
    ) -> tuple[str, dict[str, Any]]:
        """The HTTP verb and body of a merge pinned to ``sha``."""
        title = f"{pr.get('title') or ''} (#{number})".strip()
        message = str(pr.get("body") or "")
        if self.label == "Forgejo":
            # Forgejo refuses the merge when the head no longer matches head_commit_id.
            body: dict[str, Any] = {"Do": method, "head_commit_id": sha}
            if method == "squash":
                body["MergeTitleField"] = title
                body["MergeMessageField"] = message
            return "POST", body
        body = {"sha": sha, "merge_method": method}
        if method == "squash":
            # One commit named after the PR, instead of GitHub's list of fix commits.
            body["commit_title"] = title
            body["commit_message"] = message
        return "PUT", body

    async def default_method(self, client: httpx.AsyncClient, owner: str, repo: str) -> str:
        """The repository's own merge method, or "merge" when it cannot be read."""
        try:
            resp = await client.get(f"/repos/{owner}/{repo}")
            resp.raise_for_status()
            settings = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "Could not read %s/%s settings, merging with a merge commit: %s", owner, repo, exc
            )
            return "merge"
        if not isinstance(settings, dict):
            settings = {}
        if self.label == "Forgejo":
            style = str(settings.get("default_merge_style") or "")
            if style in _FORGEJO_MERGE_STYLES:
                return style
        else:
            # GitHub has no default method, so take the allowed ones in its merge button's order.
            for flag, method in (
                ("allow_merge_commit", "merge"),
                ("allow_squash_merge", "squash"),
                ("allow_rebase_merge", "rebase"),
            ):
                if settings.get(flag) is True:
                    return method
        logger.info(
            "%s/%s has no default merge method Mira can use, merging with a merge commit",
            owner,
            repo,
        )
        return "merge"


async def _forge_for(platform: str, provider: Any) -> _Forge | str:
    """The platform's API details and token, or why auto-merge cannot run on it."""
    resolve_token = getattr(provider, "_resolve_token", None)
    if platform == "github":
        if resolve_token is None:
            return "provider does not expose GitHub token"
        return _Forge(
            label="GitHub",
            api_url=_GITHUB_API_URL,
            headers=_github_headers(await resolve_token()),
            page=_GITHUB_PAGE,
            approve_event="APPROVE",
            check_ci=_check_ci_status,
            has_fix_rounds=_has_fix_rounds,
            forbidden_msg=(
                "GitHub App lacks Contents: Read & write permission to merge "
                "(HTTP 403). Update permissions in GitHub App settings and accept on installation."
            ),
        )
    if platform == "forgejo":
        api_url = str(getattr(provider, "_api", "") or "").rstrip("/")
        if resolve_token is None or not api_url:
            return "provider does not expose Forgejo token"
        return _Forge(
            label="Forgejo",
            api_url=api_url,
            headers={"Authorization": f"token {await resolve_token()}"},
            page=_FORGEJO_PAGE,
            approve_event="APPROVED",
            check_ci=_check_forgejo_ci_status,
            has_fix_rounds=_has_forgejo_fix_rounds,
            forbidden_msg=(
                "Forgejo token lacks permission to merge (HTTP 403). The bot account needs "
                "write access to the repo and must be allowed to merge into the base branch."
            ),
        )
    return f"auto_merge only supports github and forgejo (got {platform})"


async def maybe_auto_merge(
    *,
    cfg: AutoMergeConfig,
    provider: Any,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_sha: str,
    result: ReviewResult,
    bot_name: str,
    platform: str = "github",
    reviewer_label: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    still_current: Callable[[], bool] | None = None,
) -> AutoMergeOutcome:
    """Evaluate all safety guardrails and optionally approve + SHA-locked merge a PR.

    With ``request_changes``, a review with findings to fix requests changes instead, but
    only on a PR Mira could approve later, since that approval is what clears the request.
    """
    repo_full = f"{owner}/{repo}"
    if platform not in ("github", "forgejo"):
        return AutoMergeOutcome(
            eligible=False, reason=f"auto_merge only supports github and forgejo (got {platform})"
        )

    ok, reason = check_review_eligibility(cfg, repo_full, result, platform)
    to_fix = _findings_to_fix(result)
    requesting = (
        cfg.request_changes and to_fix > 0 and _out_of_scope(cfg, repo_full, platform) is None
    )
    if not ok and not requesting:
        if cfg.enabled:
            logger.info("Auto-merge skipped for %s: %s", pr_url, reason)
        return AutoMergeOutcome(eligible=False, reason=reason)

    forge = await _forge_for(platform, provider)
    if isinstance(forge, str):
        return AutoMergeOutcome(eligible=False, reason=forge)

    async with httpx.AsyncClient(
        base_url=forge.api_url,
        headers=forge.headers,
        timeout=20.0,
        transport=transport,
    ) as client:
        pr_resp = await client.get(f"/repos/{owner}/{repo}/pulls/{number}")
        if pr_resp.status_code >= 400:
            msg = f"failed to fetch live PR state (HTTP {pr_resp.status_code})"
            logger.warning("Auto-merge skipped for %s: %s", pr_url, msg)
            return AutoMergeOutcome(eligible=False, reason=msg)
        pr = pr_resp.json()

        if pr.get("state") != "open":
            return AutoMergeOutcome(eligible=False, reason=f"PR state is {pr.get('state')!r}")
        if pr.get("draft"):
            return AutoMergeOutcome(eligible=False, reason="PR is a draft")
        if pr.get("merged"):
            return AutoMergeOutcome(eligible=False, reason="PR is already merged")
        if pr.get("mergeable") is False and not requesting:
            return AutoMergeOutcome(eligible=False, reason="PR has merge conflicts")

        live_sha = str((pr.get("head") or {}).get("sha") or "")
        if not head_sha:
            # A caller that drops the SHA blocks every merge, so say so
            msg = "reviewed head SHA missing"
            logger.warning("Auto-merge skipped for %s: %s", pr_url, msg)
            return AutoMergeOutcome(eligible=False, reason=msg)
        expected_sha = head_sha
        if not live_sha or live_sha != head_sha:
            msg = f"head SHA moved ({head_sha[:8]} -> {live_sha[:8]})"
            logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
            return AutoMergeOutcome(eligible=False, reason=msg)

        head_repo = str(((pr.get("head") or {}).get("repo") or {}).get("full_name") or "")
        base_repo = str(((pr.get("base") or {}).get("repo") or {}).get("full_name") or repo_full)
        if not cfg.allow_forks and head_repo.lower() != base_repo.lower():
            msg = f"external fork PR ({head_repo or 'unknown'} -> {base_repo})"
            logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
            return AutoMergeOutcome(eligible=False, reason=msg)

        author = _login(pr.get("user"))
        if cfg.allowed_authors:
            allowed = _for_platform(cfg.allowed_authors, platform)
            if author.lower() not in allowed:
                msg = f"author {author!r} not in auto_merge.allowed_authors"
                logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
                return AutoMergeOutcome(eligible=False, reason=msg)

        blocked = {lbl.strip().lower() for lbl in cfg.block_labels if lbl.strip()}
        for lbl in pr.get("labels") or []:
            lbl_name = str(lbl.get("name") or "")
            if lbl_name.lower() in blocked:
                msg = f"blocked by label {lbl_name!r}"
                logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
                return AutoMergeOutcome(eligible=False, reason=msg)

        # Ensure no excluded file slipped into the live file list (all pages).
        files_list, files_err = await _fetch_paginated(
            client,
            f"/repos/{owner}/{repo}/pulls/{number}/files",
            params=forge.page,
        )
        if files_list is None:
            return AutoMergeOutcome(
                eligible=False, reason=f"could not verify PR files ({files_err})"
            )
        for fentry in files_list:
            # Renames report the old path in previous_filename; moving a protected file out counts too.
            for fname in (fentry.get("filename"), fentry.get("previous_filename")):
                fname = str(fname or "")
                for pat in cfg.exclude_paths:
                    if not (fname and _path_matches_pattern(fname, pat)):
                        continue
                    msg = f"changed file {fname!r} matches exclude_paths {pat!r}"
                    logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
                    return AutoMergeOutcome(eligible=False, reason=msg)

        if requesting:
            if still_current is not None and not still_current():
                return AutoMergeOutcome(eligible=False, reason="superseded by a newer evaluation")
            label = (reviewer_label or result.reviewer_label or "").strip()
            request_resp = await client.post(
                f"/repos/{owner}/{repo}/pulls/{number}/reviews",
                json={
                    "commit_id": expected_sha,
                    # GitHub and Forgejo share this name, unlike the approve event.
                    "event": "REQUEST_CHANGES",
                    "body": (
                        f"Changes requested by [Mira](https://miracode.ai/)"
                        f"{f' ({label})' if label else ''}: {to_fix} "
                        f"{'finding' if to_fix == 1 else 'findings'} to fix."
                    ),
                },
            )
            if request_resp.status_code >= 300:
                logger.warning(
                    "Requesting changes failed for %s (HTTP %d): %s",
                    pr_url,
                    request_resp.status_code,
                    request_resp.text[:200],
                )
                return AutoMergeOutcome(eligible=False, reason=reason)
            logger.info("Requested changes on %s at %s: %s", pr_url, expected_sha[:8], reason)
            return AutoMergeOutcome(eligible=False, changes_requested=True, reason=reason)

        # The token's account can differ from bot_name on Forgejo, and Mira's own request
        # must not count as a human's or it could never approve the fix.
        self_username = getattr(provider, "_self_username", None)
        token_login = str(await self_username() or "").lower() if callable(self_username) else ""
        own_logins = frozenset({bot_name.lower(), token_login} - {""})
        if await _has_human_changes_requested(client, owner, repo, number, own_logins, forge.page):
            msg = "human reviewer requested changes"
            logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
            return AutoMergeOutcome(eligible=False, reason=msg)

        # Unresolved bot review threads from earlier commits block auto-merge.
        get_unresolved = getattr(provider, "get_unresolved_bot_threads", None)
        if callable(get_unresolved):
            try:
                pr_info_obj = PRInfo(
                    title=str(pr.get("title") or ""),
                    description="",
                    base_branch=str((pr.get("base") or {}).get("ref") or ""),
                    head_branch=str((pr.get("head") or {}).get("ref") or ""),
                    url=pr_url,
                    number=number,
                    owner=owner,
                    repo=repo,
                    head_sha=expected_sha,
                    author=author,
                )
                unresolved = await get_unresolved(pr_info_obj, bot_name)
                if unresolved:
                    msg = f"{len(unresolved)} unresolved bot review thread(s)"
                    logger.info("Auto-merge skipped for %s: %s", pr_url, msg)
                    return AutoMergeOutcome(eligible=False, reason=msg)
            except Exception as exc:
                logger.warning(
                    "Auto-merge could not check unresolved threads for %s: %s", pr_url, exc
                )
                return AutoMergeOutcome(
                    eligible=False, reason="could not verify unresolved threads"
                )

        if cfg.require_ci_success:
            # Mira posts its status with the token, so trust only the token's own account.
            # If that account is unknown, trust none: Mira's status then counts as CI.
            bot_logins = frozenset({token_login} - {""})
            ci_ok, ci_reason, ci_pending = await forge.check_ci(
                client, owner, repo, expected_sha, bot_logins
            )
            if not ci_ok:
                logger.info("Auto-merge skipped for %s: %s", pr_url, ci_reason)
                return AutoMergeOutcome(eligible=False, reason=ci_reason, ci_pending=ci_pending)

        score = (
            result.walkthrough.confidence_score.score
            if result.walkthrough and result.walkthrough.confidence_score
            else cfg.min_confidence
        )
        approved = False
        merged = False
        from mira.fork.merge_policy import load_policy

        policy = load_policy(owner, repo, platform)
        method: str = cfg.method if policy.method == "inherit" else policy.method
        if method == "repo":
            method = await forge.default_method(client, owner, repo)
        if method == "auto":
            base_sha = str((pr.get("base") or {}).get("sha") or "")
            fix_rounds = await forge.has_fix_rounds(
                client, owner, repo, number, bot_name, expected_sha, base_sha
            )
            method = "squash" if fix_rounds else "merge"
        if method == "squash" and await _has_commits_by(
            client, owner, repo, number, policy.keep_commits_for, forge.page
        ):
            method = "merge"
        superseded = AutoMergeOutcome(eligible=False, reason="superseded by a newer evaluation")

        if cfg.approve:
            if still_current is not None and not still_current():
                return superseded
            model_label = (reviewer_label or result.reviewer_label or "").strip()
            template = cfg.approve_message
            if not model_label:
                template = re.sub(r"\(\{model\},\s*", "(", template)
                template = re.sub(r",\s*\{model\}\)", ")", template)
                template = re.sub(
                    r"\{model\},\s*|,\s*\{model\}|\(\{model\}\)|\{model\}", "", template
                )
            replacements = {
                "{model}": model_label,
                "{score}": str(score),
                "{method}": method,
                "{bot_name}": bot_name,
            }
            approve_body = re.sub(
                r"\{(?:model|score|method|bot_name)\}",
                lambda m: replacements[m.group(0)],
                template,
            )
            approve_resp = await client.post(
                f"/repos/{owner}/{repo}/pulls/{number}/reviews",
                json={
                    "commit_id": expected_sha,
                    "event": forge.approve_event,
                    "body": approve_body,
                },
            )
            if approve_resp.status_code < 300:
                approved = True
                logger.info("Auto-approved %s at %s", pr_url, expected_sha[:8])
            else:
                msg = f"auto-approve failed (HTTP {approve_resp.status_code}): {approve_resp.text[:200]}"
                # Forgejo will not let a PR's author approve it; other 422s keep their own text.
                if (
                    forge.label == "Forgejo"
                    and approve_resp.status_code == 422
                    and author.removesuffix("[bot]").lower()
                    == bot_name.removesuffix("[bot]").lower()
                ):
                    msg += f" (Forgejo refuses approvals from the PR author, {author!r})"
                logger.warning("Auto-approve failed for %s: %s", pr_url, msg)
                return AutoMergeOutcome(eligible=True, approved=False, merged=False, reason=msg)

        merging = cfg.merge
        if merging and cfg.merge_authors:
            merging = author.lower() in _for_platform(cfg.merge_authors, platform)
            if not merging:
                logger.info(
                    "Leaving %s unmerged: author %r not in auto_merge.merge_authors",
                    pr_url,
                    author,
                )

        if merging:
            if still_current is not None and not still_current():
                return AutoMergeOutcome(eligible=False, approved=approved, reason=superseded.reason)
            merge_verb, merge_body = forge.merge_call(method, expected_sha, pr, number)
            merge_resp = await client.request(
                merge_verb, f"/repos/{owner}/{repo}/pulls/{number}/merge", json=merge_body
            )
            if merge_resp.status_code < 300:
                merged = True
                logger.info(
                    "Auto-merged %s via %s at %s (confidence %d/5)",
                    pr_url,
                    method,
                    expected_sha[:8],
                    score,
                )
            elif merge_resp.status_code == 403:
                msg = forge.forbidden_msg
                logger.warning("Auto-merge rejected for %s: %s", pr_url, msg)
                return AutoMergeOutcome(eligible=True, approved=approved, merged=False, reason=msg)
            elif merge_resp.status_code in (405, 409):
                msg = (
                    f"{forge.label} refused merge (HTTP {merge_resp.status_code}): "
                    f"{merge_resp.text[:200]}"
                )
                logger.info("Auto-merge deferred for %s: %s", pr_url, msg)
                return AutoMergeOutcome(eligible=True, approved=approved, merged=False, reason=msg)
            else:
                msg = f"merge failed (HTTP {merge_resp.status_code}): {merge_resp.text[:200]}"
                logger.warning("Auto-merge failed for %s: %s", pr_url, msg)
                return AutoMergeOutcome(eligible=True, approved=approved, merged=False, reason=msg)

        return AutoMergeOutcome(eligible=True, approved=approved, merged=merged, reason="ok")
