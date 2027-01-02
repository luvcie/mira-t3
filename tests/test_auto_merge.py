"""Tests for safe auto-approve and auto-merge guardrails."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from mira.config import AutoMergeConfig, _strip_deployment_only_settings
from mira.core.auto_merge import check_review_eligibility, maybe_auto_merge
from mira.models import (
    KeyIssue,
    PRInfo,
    ReviewComment,
    ReviewResult,
    Severity,
    WalkthroughConfidenceScore,
    WalkthroughResult,
)


def _clean_result(
    *,
    score: int = 5,
    comments: list[ReviewComment] | None = None,
    key_issues: list[KeyIssue] | None = None,
    skipped_paths: list[str] | None = None,
    failed_chunks: int = 0,
    total_paths: list[str] | None = None,
    with_walkthrough: bool = True,
    reviewer_label: str = "",
) -> ReviewResult:
    wt = (
        WalkthroughResult(
            summary="Clean change.",
            confidence_score=WalkthroughConfidenceScore(
                score=score, label="Safe", reason="Looks good."
            ),
        )
        if with_walkthrough
        else None
    )
    return ReviewResult(
        comments=comments or [],
        key_issues=key_issues or [],
        walkthrough=wt,
        skipped_paths=skipped_paths or [],
        failed_chunks=failed_chunks,
        total_paths=total_paths or ["src/app.ts"],
        reviewed_paths=total_paths or ["src/app.ts"],
        reviewer_label=reviewer_label,
    )


class _DummyProvider:
    def __init__(self, unresolved: list[Any] | None = None) -> None:
        self._unresolved = unresolved or []

    async def _resolve_token(self) -> str:
        return "ghs_test_token"

    async def get_unresolved_bot_threads(self, pr_info: PRInfo, bot_name: str) -> list[Any]:
        assert isinstance(pr_info, PRInfo)
        assert pr_info.owner == "octo-org"
        return list(self._unresolved)


class _MockGitHubMergeApi:
    def __init__(
        self,
        *,
        pr_overrides: dict[str, Any] | None = None,
        files: list[str] | None = None,
        files_pages: list[list[str]] | None = None,
        reviews: list[dict[str, Any]] | None = None,
        commits: list[str] | None = None,
        base_commits: list[str] | None = None,
        commit_authors: list[str] | None = None,
        check_runs: list[dict[str, Any]] | None = None,
        commit_statuses: list[dict[str, Any]] | None = None,
        approve_status: int = 200,
        merge_status: int = 200,
        repo_settings: dict[str, Any] | None = None,
        repo_status: int = 200,
    ) -> None:
        self.repo_settings = (
            repo_settings
            if repo_settings is not None
            else {
                "allow_merge_commit": True,
                "allow_squash_merge": True,
                "allow_rebase_merge": True,
            }
        )
        self.repo_status = repo_status
        self.pr: dict[str, Any] = {
            "state": "open",
            "draft": False,
            "merged": False,
            "mergeable": True,
            "head": {"sha": "abc12345", "repo": {"full_name": "octo-org/demo-app"}},
            "base": {"sha": "base0000", "repo": {"full_name": "octo-org/demo-app"}},
            "user": {"login": "octo-dev"},
            "labels": [],
            "title": "feat: add widget",
            "body": "Adds the widget.",
        }
        if pr_overrides:
            self.pr.update(pr_overrides)
        self.files_pages = files_pages or [files or ["src/app.ts"]]
        self.reviews = reviews or []
        self.commits = commits or ["abc12345"]
        self.base_commits = base_commits or []
        self.commit_authors = commit_authors or ["octo-dev"]
        self.check_runs = (
            check_runs
            if check_runs is not None
            else [
                {"name": "Mira", "status": "in_progress", "conclusion": None},
                {"name": "CI", "status": "completed", "conclusion": "success"},
            ]
        )
        self.commit_statuses = commit_statuses or []
        self.approve_status = approve_status
        self.merge_status = merge_status
        self.approved_payloads: list[dict[str, Any]] = []
        self.merge_payloads: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        if method == "GET" and path == "/repos/octo-org/demo-app":
            return httpx.Response(self.repo_status, json=self.repo_settings)
        if method == "GET" and path == "/repos/octo-org/demo-app/pulls/7":
            return httpx.Response(200, json=self.pr)
        if method == "GET" and path == "/repos/octo-org/demo-app/pulls/7/files":
            page = int(request.url.params.get("page", "1"))
            items = self.files_pages[page - 1] if 1 <= page <= len(self.files_pages) else []
            headers: dict[str, str] = {}
            if page < len(self.files_pages):
                next_url = f"https://api.github.com{path}?per_page=100&page={page + 1}"
                headers["Link"] = f'<{next_url}>; rel="next"'
            return httpx.Response(
                200,
                json=[f if isinstance(f, dict) else {"filename": f} for f in items],
                headers=headers,
            )
        if method == "GET" and path == "/repos/octo-org/demo-app/pulls/7/reviews":
            return httpx.Response(200, json=self.reviews)
        if method == "GET" and path == "/repos/octo-org/demo-app/pulls/7/commits":
            return httpx.Response(
                200,
                json=[
                    {"sha": f"c{i}", "author": {"login": a}}
                    for i, a in enumerate(self.commit_authors)
                ],
            )
        if method == "GET" and path.startswith("/repos/octo-org/demo-app/compare/"):
            base, _, head = path.rsplit("/", 1)[1].partition("...")
            if "missing0" in (base, head):
                return httpx.Response(404, json={"message": "Not Found"})
            if base == self.pr["base"]["sha"]:  # is head already in the base branch?
                status = "behind" if head in self.base_commits else "ahead"
            else:  # is base still in the PR head's history?
                status = "ahead" if base in self.commits + self.base_commits else "diverged"
            return httpx.Response(200, json={"status": status})
        if method == "GET" and path.endswith("/check-runs"):
            return httpx.Response(200, json={"check_runs": self.check_runs})
        if method == "GET" and path.endswith("/status"):
            return httpx.Response(200, json={"statuses": self.commit_statuses})
        if method == "POST" and path == "/repos/octo-org/demo-app/pulls/7/reviews":
            self.approved_payloads.append(json.loads(request.content.decode("utf-8")))
            if self.approve_status >= 400:
                return httpx.Response(self.approve_status, json={"message": "review failed"})
            return httpx.Response(200, json={"id": 101, "state": "APPROVED"})
        if method == "PUT" and path == "/repos/octo-org/demo-app/pulls/7/merge":
            self.merge_payloads.append(json.loads(request.content.decode("utf-8")))
            if self.merge_status >= 400:
                return httpx.Response(self.merge_status, json={"message": "forbidden"})
            return httpx.Response(200, json={"merged": True, "sha": "merged999"})
        return httpx.Response(404, json={"message": f"Unhandled {method} {path}"})


def test_auto_merge_stripped_from_untrusted_repo_overlay() -> None:
    overlay = {
        "auto_merge": {"enabled": True, "min_confidence": 1},
        "review": {"walkthrough": True},
    }
    cleaned = _strip_deployment_only_settings(overlay)
    assert "auto_merge" not in cleaned
    assert cleaned["review"]["walkthrough"] is True


def test_review_eligibility_guardrails() -> None:
    cfg = AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"])

    ok, _ = check_review_eligibility(cfg, "octo-org/demo-app", _clean_result(score=5))
    assert ok is True

    # Wrong repo
    ok, reason = check_review_eligibility(cfg, "octo-org/other", _clean_result(score=5))
    assert not ok and "allowlist" in reason

    # Score 4/5 rejected when min_confidence=5
    ok, reason = check_review_eligibility(cfg, "octo-org/demo-app", _clean_result(score=4))
    assert not ok and "4/5" in reason

    # Missing walkthrough rejected
    ok, reason = check_review_eligibility(
        cfg, "octo-org/demo-app", _clean_result(with_walkthrough=False)
    )
    assert not ok and "walkthrough" in reason

    # Incomplete review (skipped paths or failed chunks) rejected
    ok, reason = check_review_eligibility(
        cfg, "octo-org/demo-app", _clean_result(skipped_paths=["big.ts"])
    )
    assert not ok and "incomplete" in reason

    ok, reason = check_review_eligibility(cfg, "octo-org/demo-app", _clean_result(failed_chunks=1))
    assert not ok and "incomplete" in reason

    # Any comment rejected by default (even suggestion)
    suggestion = ReviewComment(
        path="src/app.ts",
        line=10,
        end_line=10,
        severity=Severity.SUGGESTION,
        category="style",
        title="nit",
        body="nit",
        confidence=0.8,
    )
    ok, reason = check_review_eligibility(
        cfg, "octo-org/demo-app", _clean_result(comments=[suggestion])
    )
    assert not ok and "suggestion" in reason

    # Key issue rejected
    ok, reason = check_review_eligibility(
        cfg,
        "octo-org/demo-app",
        _clean_result(key_issues=[KeyIssue(issue="bug", path="src/app.ts", line=5)]),
    )
    assert not ok and "key issue" in reason

    # Excluded sensitive path rejected (including zero-directory /**/ match)
    ok, reason = check_review_eligibility(
        cfg,
        "octo-org/demo-app",
        _clean_result(total_paths=[".github/workflows/ci.yml"]),
    )
    assert not ok and "exclude_paths" in reason

    ok, reason = check_review_eligibility(
        cfg,
        "octo-org/demo-app",
        _clean_result(total_paths=["migrations/001.sql"]),
    )
    assert not ok and "exclude_paths" in reason


@pytest.mark.asyncio
async def test_auto_merge_happy_path_approves_and_sha_locked_squashes() -> None:
    api = _MockGitHubMergeApi()
    cfg = AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"], method="squash")
    outcome = await maybe_auto_merge(
        cfg=cfg,
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5, reviewer_label="6.2 Sol (high)"),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.eligible is True
    assert outcome.approved is True
    assert outcome.merged is True
    assert api.approved_payloads[0]["event"] == "APPROVE"
    assert api.approved_payloads[0]["commit_id"] == "abc12345"
    assert (
        api.approved_payloads[0]["body"]
        == "Auto-approved by [Mira](https://miracode.ai/) (6.2 Sol (high), confidence 5/5, 0 issues found)."
    )
    assert api.merge_payloads[0] == {
        "sha": "abc12345",
        "merge_method": "squash",
        "commit_title": "feat: add widget (#7)",
        "commit_message": "Adds the widget.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"pr_overrides": {"draft": True}}, "draft"),
        ({"pr_overrides": {"mergeable": False}}, "merge conflicts"),
        (
            {
                "pr_overrides": {
                    "head": {"sha": "new99999", "repo": {"full_name": "octo-org/demo-app"}}
                }
            },
            "SHA moved",
        ),
        (
            {
                "pr_overrides": {
                    "head": {"sha": "abc12345", "repo": {"full_name": "attacker/demo-app"}}
                }
            },
            "external fork",
        ),
        ({"pr_overrides": {"labels": [{"name": "do-not-merge"}]}}, "blocked by label"),
        ({"files": ["db/migrations/001.sql"]}, "exclude_paths"),
        ({"files_pages": [["src/app.ts"], ["db/migrations/002.sql"]]}, "exclude_paths"),
        (
            {"files": [{"filename": "src/x.sql", "previous_filename": "db/migrations/003.sql"}]},
            "exclude_paths",
        ),
        (
            {"reviews": [{"user": {"login": "teammate"}, "state": "CHANGES_REQUESTED"}]},
            "requested changes",
        ),
        (
            {
                "reviews": [
                    {"user": {"login": "teammate"}, "state": "CHANGES_REQUESTED"},
                    {"user": {"login": "teammate"}, "state": "DISMISSED"},
                ]
            },
            "requested changes",
        ),
        (
            {"check_runs": [{"name": "CI", "status": "completed", "conclusion": "failure"}]},
            "CI check",
        ),
        (
            {"check_runs": [{"name": "CI", "status": "in_progress", "conclusion": None}]},
            "CI check",
        ),
        (
            {"commit_statuses": [{"context": "ci/build", "state": "failure"}]},
            "commit status",
        ),
    ],
)
async def test_auto_merge_blocks_unsafe_live_pr_states(
    overrides: dict[str, Any], expected_fragment: str
) -> None:
    api = _MockGitHubMergeApi(**overrides)
    cfg = AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"])
    outcome = await maybe_auto_merge(
        cfg=cfg,
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.eligible is False
    assert outcome.merged is False
    assert expected_fragment in outcome.reason
    assert api.merge_payloads == []
    # Only a CI run that has not finished is worth re-checking later.
    assert outcome.ci_pending is ("in_progress" in str(overrides))


@pytest.mark.asyncio
async def test_auto_merge_blocks_unresolved_threads_disallowed_author_and_empty_sha(
    caplog: pytest.LogCaptureFixture,
) -> None:
    api = _MockGitHubMergeApi()

    # Empty head_sha rejected before network calls
    with caplog.at_level("WARNING", logger="mira.core.auto_merge"):
        outcome_sha = await maybe_auto_merge(
            cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
            provider=_DummyProvider(),
            owner="octo-org",
            repo="demo-app",
            number=7,
            pr_url="https://github.com/octo-org/demo-app/pull/7",
            head_sha="",
            result=_clean_result(score=5),
            bot_name="mira-bot",
            transport=httpx.MockTransport(api.handler),
        )
    assert outcome_sha.eligible is False
    assert "head SHA" in outcome_sha.reason
    # Logged, since a caller dropping the SHA would otherwise block merges silently
    assert "reviewed head SHA missing" in caplog.text

    # Unresolved bot thread (even if outdated) blocks merge
    outcome_thread = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
        provider=_DummyProvider(unresolved=[{"id": "t1", "is_outdated": True}]),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome_thread.eligible is False
    assert "unresolved" in outcome_thread.reason

    # allowed_authors blocks non-allowlisted PR author
    outcome_author = await maybe_auto_merge(
        cfg=AutoMergeConfig(
            enabled=True,
            repos=["octo-org/demo-app"],
            allowed_authors=["trusted-maintainer"],
        ),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome_author.eligible is False
    assert "allowed_authors" in outcome_author.reason


@pytest.mark.asyncio
async def test_auto_merge_aborts_merge_if_approval_fails() -> None:
    api = _MockGitHubMergeApi(approve_status=500)
    cfg = AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"], approve=True, merge=True)
    outcome = await maybe_auto_merge(
        cfg=cfg,
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.eligible is True
    assert outcome.approved is False
    assert outcome.merged is False
    assert api.merge_payloads == []


@pytest.mark.asyncio
async def test_auto_merge_handles_missing_contents_write_403_gracefully() -> None:
    api = _MockGitHubMergeApi(merge_status=403)
    cfg = AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"])
    outcome = await maybe_auto_merge(
        cfg=cfg,
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.eligible is True
    assert outcome.approved is True
    assert outcome.merged is False
    assert "Contents: Read & write" in outcome.reason


@pytest.mark.asyncio
async def test_custom_approve_message_and_walkthrough_title() -> None:
    api = _MockGitHubMergeApi()
    cfg = AutoMergeConfig(
        enabled=True,
        repos=["octo-org/demo-app"],
        approve_message="Shipped by {bot_name} via [Mira](https://miracode.ai/) ({model}, {score}/5, {method}) {literal}",
    )
    res = _clean_result(score=5, reviewer_label="Opus 5.5 (medium)")
    outcome = await maybe_auto_merge(
        cfg=cfg,
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=res,
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.merged is True
    assert (
        api.approved_payloads[0]["body"]
        == "Shipped by mira-bot via [Mira](https://miracode.ai/) (Opus 5.5 (medium), 5/5, merge) {literal}"
    )
    assert res.walkthrough is not None
    md = res.walkthrough.to_markdown(
        title="[Mira](https://miracode.ai/) PR Walkthrough",
        reviewer_label="Reviewed by Opus 5.5 (medium) · Security by 6.2 Sol (high)",
    )
    assert "## [Mira](https://miracode.ai/) PR Walkthrough" in md
    assert "Reviewed by Opus 5.5 (medium) · Security by 6.2 Sol (high)" in md


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {
            "check_runs": [
                {"name": "slow", "status": "in_progress", "conclusion": None},
                {"name": "lint", "status": "completed", "conclusion": "failure"},
            ]
        },
        {
            "check_runs": [{"name": "slow", "status": "in_progress", "conclusion": None}],
            "commit_statuses": [{"context": "ci/build", "state": "failure"}],
        },
    ],
)
async def test_failed_ci_wins_over_still_running_ci(overrides: dict[str, Any]) -> None:
    api = _MockGitHubMergeApi(**overrides)
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.merged is False
    assert outcome.ci_pending is False
    assert "failure" in outcome.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("current_checks", [[False], [True, False]])
async def test_superseded_evaluation_sends_no_approval_or_merge(
    current_checks: list[bool],
) -> None:
    """A newer evaluation can supersede this one before approval or between approval and merge."""
    api = _MockGitHubMergeApi()
    answers = iter(current_checks)
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
        still_current=lambda: next(answers),
    )
    assert outcome.merged is False
    assert "superseded" in outcome.reason
    assert len(api.approved_payloads) == len(current_checks) - 1
    assert api.merge_payloads == []


def _bot_review(sha: str, login: str = "mira-bot[bot]") -> dict[str, Any]:
    return {"user": {"login": login}, "state": "COMMENTED", "commit_id": sha}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviews", "commits", "base_commits", "expected_method"),
    [
        # Fix commits pushed on top of the first reviewed commit: squash them away.
        (
            [_bot_review("old11111"), _bot_review("abc12345")],
            ["old11111", "abc12345"],
            [],
            "squash",
        ),
        # Reviewed once at the head: keep the author's commits.
        ([_bot_review("abc12345")], ["first000", "abc12345"], [], "merge"),
        # Force-pushed tidy history: the first reviewed commit is gone, keep commits.
        ([_bot_review("gone9999"), _bot_review("abc12345")], ["abc12345"], [], "merge"),
        # Only a human reviewed the older commit.
        ([_bot_review("old11111", login="octo-dev")], ["old11111", "abc12345"], [], "merge"),
        # Reviewed commit no longer exists on GitHub: lookup error falls back to merge.
        ([_bot_review("missing0"), _bot_review("abc12345")], ["abc12345"], [], "merge"),
        # Stacked PR: the reviewed commit landed in base through another PR, keep commits.
        (
            [_bot_review("shared11"), _bot_review("abc12345")],
            ["abc12345"],
            ["shared11"],
            "merge",
        ),
    ],
)
async def test_auto_method_squashes_only_after_fix_rounds(
    reviews: list[dict[str, Any]],
    commits: list[str],
    base_commits: list[str],
    expected_method: str,
) -> None:
    api = _MockGitHubMergeApi(reviews=reviews, commits=commits, base_commits=base_commits)
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"], method="auto"),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.merged is True
    assert api.merge_payloads[0]["merge_method"] == expected_method
    assert ("commit_title" in api.merge_payloads[0]) is (expected_method == "squash")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "authors", "expected_method"),
    [
        # A teammate's commits are kept one by one.
        ({"method": "squash", "keep_commits_for": ["Pablo-X"]}, ["luvcie", "pablo-x"], "merge"),
        # Only the owner's commits: squash as configured.
        ({"method": "squash", "keep_commits_for": ["pablo-x"]}, ["luvcie"], "squash"),
        # The repo method overrides mira.yaml (which says squash in this test).
        ({"method": "rebase"}, ["luvcie"], "rebase"),
        ({}, ["luvcie"], "squash"),
        # The repo's own setting overrides mira.yaml too (merge commits are allowed here).
        ({"method": "repo"}, ["luvcie"], "merge"),
    ],
)
async def test_repo_merge_policy_picks_the_method(
    monkeypatch: pytest.MonkeyPatch,
    policy: dict[str, Any],
    authors: list[str],
    expected_method: str,
) -> None:
    from mira.fork import merge_policy

    monkeypatch.setattr(
        merge_policy, "load_policy", lambda *_: merge_policy.MergePolicy.model_validate(policy)
    )
    api = _MockGitHubMergeApi(commit_authors=authors)
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"], method="squash"),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.merged is True
    assert api.merge_payloads[0]["merge_method"] == expected_method


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("repo_settings", "repo_status", "expected_method"),
    [
        ({"allow_merge_commit": True, "allow_squash_merge": True}, 200, "merge"),
        ({"allow_merge_commit": False, "allow_squash_merge": True}, 200, "squash"),
        (
            {"allow_merge_commit": False, "allow_squash_merge": False, "allow_rebase_merge": True},
            200,
            "rebase",
        ),
        # The allow_* fields are missing without push access: a merge commit, as before.
        ({"full_name": "octo-org/demo-app"}, 200, "merge"),
        ({"message": "boom"}, 500, "merge"),
    ],
)
async def test_github_repo_method_follows_the_allowed_methods(
    repo_settings: dict[str, Any], repo_status: int, expected_method: str
) -> None:
    api = _MockGitHubMergeApi(repo_settings=repo_settings, repo_status=repo_status)
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.merged is True
    assert api.merge_payloads[0]["merge_method"] == expected_method


@pytest.mark.asyncio
async def test_unreadable_commit_list_never_squashes_protected_authors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mira.fork import merge_policy

    monkeypatch.setattr(
        merge_policy,
        "load_policy",
        lambda *_: merge_policy.MergePolicy(method="squash", keep_commits_for=["pablo-x"]),
    )
    api = _MockGitHubMergeApi()
    original = api.handler

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/pulls/7/commits"):
            return httpx.Response(500, json={"message": "boom"})
        return original(request)

    await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(handler),
    )
    assert api.merge_payloads[0]["merge_method"] == "merge"


def test_merge_policy_validates_usernames() -> None:
    from pydantic import ValidationError

    from mira.fork.merge_policy import MergePolicy

    policy = MergePolicy(keep_commits_for=[" @dbvrnylh ", "mira-aure", "DBVRNYLH", ""])
    assert policy.keep_commits_for == ["dbvrnylh", "mira-aure"]
    with pytest.raises(ValidationError):
        MergePolicy(keep_commits_for=["not a login!"])


# ── Forgejo ──────────────────────────────────────────────────────────

_FJ_API = "https://forge.example.test/api/v1"
_FJ_REPO = "/api/v1/repos/octo-org/demo-app"
# Mira's own commit statuses are created by the bot account (bot_name "mira" in these tests).
_MIRA_BOT = {"login": "mira", "username": "mira"}


def _fj_cfg(**kwargs: Any) -> AutoMergeConfig:
    """Auto-merge opted in for Forgejo and this Forgejo repo."""
    return AutoMergeConfig(
        enabled=True,
        platforms=["github", "forgejo"],
        repos=["forgejo:octo-org/demo-app"],
        **kwargs,
    )


class _DummyForgejoProvider(_DummyProvider):
    _api = _FJ_API

    async def _resolve_token(self) -> str:
        return "fj_test_token"

    async def _self_username(self) -> str:
        return "mira"  # the token's account, which posts Mira's status


class _MockForgejoMergeApi:
    """Forgejo's REST shapes: statuses not check runs, REQUEST_CHANGES, POST merge."""

    def __init__(
        self,
        *,
        pr_overrides: dict[str, Any] | None = None,
        files_pages: list[list[Any]] | None = None,
        reviews: list[dict[str, Any]] | None = None,
        commits: list[str] | None = None,
        commit_authors: list[str] | None = None,
        statuses: list[dict[str, Any]] | None = None,
        approve_status: int = 200,
        merge_status: int = 200,
        repo_settings: dict[str, Any] | None = None,
        repo_status: int = 200,
    ) -> None:
        self.repo_settings = (
            repo_settings if repo_settings is not None else {"default_merge_style": "merge"}
        )
        self.repo_status = repo_status
        self.pr: dict[str, Any] = {
            "state": "open",
            "draft": False,
            "merged": False,
            "mergeable": True,
            "head": {"sha": "abc12345", "repo": {"full_name": "octo-org/demo-app"}},
            "base": {"sha": "base0000", "repo": {"full_name": "octo-org/demo-app"}},
            "user": {"login": "octo-dev", "username": "octo-dev"},
            "labels": [],
            "title": "feat: add widget",
            "body": "Adds the widget.",
        }
        if pr_overrides:
            self.pr.update(pr_overrides)
        self.files_pages = files_pages or [["src/app.ts"]]
        self.reviews = reviews or []
        self.commits = commits or ["abc12345"]
        self.commit_authors = commit_authors or ["octo-dev"]
        self.statuses = (
            statuses
            if statuses is not None
            else [
                # Mira's own status: still pending while the review finishes, never blocks.
                {"context": "Mira", "status": "pending", "creator": _MIRA_BOT},
                {"context": "ci/build", "status": "success"},
            ]
        )
        self.approve_status = approve_status
        self.merge_status = merge_status
        self.requests: list[httpx.Request] = []
        self.approved_payloads: list[dict[str, Any]] = []
        self.merge_payloads: list[dict[str, Any]] = []

    def _paged(self, request: httpx.Request, pages: list[list[Any]]) -> httpx.Response:
        page = int(request.url.params.get("page", "1"))
        items = pages[page - 1] if 1 <= page <= len(pages) else []
        headers: dict[str, str] = {}
        if page < len(pages):
            next_url = f"https://forge.example.test{request.url.path}?limit=50&page={page + 1}"
            headers["Link"] = f'<{next_url}>; rel="next"'
        return httpx.Response(200, json=items, headers=headers)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        method = request.method
        if method == "GET" and path == _FJ_REPO:
            return httpx.Response(self.repo_status, json=self.repo_settings)
        if method == "GET" and path == f"{_FJ_REPO}/pulls/7":
            return httpx.Response(200, json=self.pr)
        if method == "GET" and path == f"{_FJ_REPO}/pulls/7/files":
            pages = [
                [f if isinstance(f, dict) else {"filename": f} for f in p] for p in self.files_pages
            ]
            return self._paged(request, pages)
        if method == "GET" and path == f"{_FJ_REPO}/pulls/7/reviews":
            return httpx.Response(200, json=self.reviews)
        if method == "GET" and path == f"{_FJ_REPO}/pulls/7/commits":
            # The last author wrote any commits beyond the given authors.
            authors = self.commit_authors + [self.commit_authors[-1]] * len(self.commits)
            return httpx.Response(
                200,
                json=[
                    {"sha": sha, "author": {"login": author}}
                    for sha, author in zip(self.commits, authors, strict=False)
                ],
            )
        if method == "GET" and path == f"{_FJ_REPO}/commits/abc12345/status":
            # Forgejo's combined status: each entry carries its state as "status".
            return httpx.Response(
                200, json={"state": "pending", "statuses": self.statuses, "total_count": 1}
            )
        if method == "POST" and path == f"{_FJ_REPO}/pulls/7/reviews":
            self.approved_payloads.append(json.loads(request.content.decode("utf-8")))
            if self.approve_status >= 400:
                return httpx.Response(
                    self.approve_status, json={"message": "approve your own pull is not allowed"}
                )
            return httpx.Response(200, json={"id": 101, "state": "APPROVED"})
        if method == "POST" and path == f"{_FJ_REPO}/pulls/7/merge":
            self.merge_payloads.append(json.loads(request.content.decode("utf-8")))
            if self.merge_status >= 400:
                return httpx.Response(self.merge_status, json={"message": "head out of date"})
            return httpx.Response(200)
        return httpx.Response(404, json={"message": f"Unhandled {method} {path}"})


async def _forgejo_merge(
    api: _MockForgejoMergeApi,
    cfg: AutoMergeConfig | None = None,
    *,
    provider: Any = None,
    score: int = 5,
    bot_name: str = "mira",
) -> Any:
    return await maybe_auto_merge(
        cfg=cfg or _fj_cfg(),
        provider=provider or _DummyForgejoProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://forge.example.test/octo-org/demo-app/pulls/7",
        head_sha="abc12345",
        result=_clean_result(score=score, reviewer_label="6.2 Sol (high)"),
        bot_name=bot_name,
        platform="forgejo",
        transport=httpx.MockTransport(api.handler),
    )


@pytest.mark.asyncio
async def test_forgejo_happy_path_approves_and_sha_locked_squashes() -> None:
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, _fj_cfg(method="squash"))
    assert (outcome.eligible, outcome.approved, outcome.merged) == (True, True, True)
    # Talks to the Forgejo API URL with Forgejo's token scheme.
    assert all(str(r.url).startswith(f"{_FJ_API}/") for r in api.requests)
    assert all(r.headers["Authorization"] == "token fj_test_token" for r in api.requests)
    assert api.approved_payloads[0]["event"] == "APPROVED"
    assert api.approved_payloads[0]["commit_id"] == "abc12345"
    assert api.merge_payloads[0] == {
        "Do": "squash",
        "head_commit_id": "abc12345",
        "MergeTitleField": "feat: add widget (#7)",
        "MergeMessageField": "Adds the widget.",
    }


@pytest.mark.asyncio
async def test_forgejo_plain_merge_is_pinned_to_the_reviewed_sha() -> None:
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api)
    assert outcome.merged is True
    assert api.merge_payloads[0] == {"Do": "merge", "head_commit_id": "abc12345"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"pr_overrides": {"state": "closed"}}, "PR state"),
        ({"pr_overrides": {"draft": True}}, "draft"),
        ({"pr_overrides": {"merged": True}}, "already merged"),
        ({"pr_overrides": {"mergeable": False}}, "merge conflicts"),
        (
            {
                "pr_overrides": {
                    "head": {"sha": "new99999", "repo": {"full_name": "octo-org/demo-app"}}
                }
            },
            "SHA moved",
        ),
        (
            {
                "pr_overrides": {
                    "head": {"sha": "abc12345", "repo": {"full_name": "attacker/demo-app"}}
                }
            },
            "external fork",
        ),
        ({"pr_overrides": {"labels": [{"name": "do-not-merge"}]}}, "blocked by label"),
        ({"files_pages": [["db/migrations/001.sql"]]}, "exclude_paths"),
        ({"files_pages": [[".forgejo/workflows/ci.yml"]]}, "exclude_paths"),
        # The excluded file only shows up on the second page of the file list.
        ({"files_pages": [["src/app.ts"], ["db/migrations/002.sql"]]}, "exclude_paths"),
        (
            {
                "files_pages": [
                    [{"filename": "src/x.sql", "previous_filename": "db/migrations/003.sql"}]
                ]
            },
            "exclude_paths",
        ),
        (
            {"reviews": [{"user": {"login": "teammate"}, "state": "REQUEST_CHANGES"}]},
            "requested changes",
        ),
        # A later dismissed review does not mask an earlier active change request.
        (
            {
                "reviews": [
                    {"user": {"login": "teammate"}, "state": "REQUEST_CHANGES"},
                    {"user": {"login": "teammate"}, "state": "APPROVED", "dismissed": True},
                ]
            },
            "requested changes",
        ),
        ({"statuses": [{"context": "ci/build", "status": "failure"}]}, "commit status"),
        ({"statuses": [{"context": "ci/build", "status": "error"}]}, "commit status"),
        ({"statuses": [{"context": "ci/build", "status": "warning"}]}, "commit status"),
        ({"statuses": [{"context": "ci/build", "status": "pending"}]}, "commit status"),
    ],
)
async def test_forgejo_blocks_unsafe_live_pr_states(
    overrides: dict[str, Any], expected_fragment: str
) -> None:
    api = _MockForgejoMergeApi(**overrides)
    outcome = await _forgejo_merge(api)
    assert outcome.eligible is False
    assert expected_fragment in outcome.reason
    assert api.approved_payloads == []
    assert api.merge_payloads == []


@pytest.mark.asyncio
async def test_forgejo_dismissed_change_request_does_not_block() -> None:
    api = _MockForgejoMergeApi(
        reviews=[{"user": {"login": "teammate"}, "state": "REQUEST_CHANGES", "dismissed": True}]
    )
    outcome = await _forgejo_merge(api)
    assert outcome.merged is True


@pytest.mark.asyncio
async def test_forgejo_ci_pending_is_worth_waiting_for_and_failure_wins() -> None:
    pending = _MockForgejoMergeApi(statuses=[{"context": "ci/build", "status": "pending"}])
    outcome = await _forgejo_merge(pending)
    assert outcome.ci_pending is True

    failed = _MockForgejoMergeApi(
        statuses=[
            {"context": "ci/lint", "status": "pending"},
            {"context": "ci/build", "status": "failure"},
        ]
    )
    outcome = await _forgejo_merge(failed)
    assert outcome.ci_pending is False
    assert "'ci/build'" in outcome.reason


@pytest.mark.asyncio
async def test_forgejo_failed_mira_status_is_not_counted_as_ci() -> None:
    # Mira's own status describes the review, which the eligibility checks already judged.
    api = _MockForgejoMergeApi(
        statuses=[
            {"context": "Mira", "status": "failure", "creator": _MIRA_BOT},
            {"context": "ci/build", "status": "success"},
        ]
    )
    outcome = await _forgejo_merge(api)
    assert outcome.merged is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mira_status", "fragment"),
    [
        # Someone else's status named "Mira" is CI like any other.
        ({"status": "failure", "creator": {"login": "octo-dev"}}, "commit status 'Mira'"),
        ({"status": "failure"}, "commit status 'Mira'"),  # no creator: not provably Mira's
        ({"status": "pending", "creator": {"login": "octo-dev"}}, "commit status 'Mira'"),
    ],
)
async def test_forgejo_mira_status_from_another_account_counts_as_ci(
    mira_status: dict[str, Any], fragment: str
) -> None:
    api = _MockForgejoMergeApi(
        statuses=[{"context": "Mira", **mira_status}, {"context": "ci/build", "status": "success"}]
    )
    outcome = await _forgejo_merge(api)
    assert outcome.eligible is False
    assert fragment in outcome.reason
    assert api.merge_payloads == []


@pytest.mark.asyncio
async def test_forgejo_mira_status_from_the_token_account_is_skipped() -> None:
    # The token's own account may differ from the configured bot name.
    class _Provider(_DummyForgejoProvider):
        async def _self_username(self) -> str:
            return "mira-token"

    api = _MockForgejoMergeApi(
        statuses=[
            {"context": "Mira", "status": "failure", "creator": {"login": "mira-token"}},
            {"context": "ci/build", "status": "success"},
        ]
    )
    outcome = await _forgejo_merge(api, provider=_Provider())
    assert outcome.merged is True

    # The configured bot name earns no exemption, whatever the token's account is.
    api = _MockForgejoMergeApi(
        statuses=[
            {"context": "Mira", "status": "failure", "creator": _MIRA_BOT},
            {"context": "ci/build", "status": "success"},
        ]
    )
    outcome = await _forgejo_merge(api, provider=_Provider())
    assert "commit status 'Mira'" in outcome.reason
    assert api.merge_payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("creator", "merged"),
    [
        ({"login": "ci-bot"}, True),  # provably another account's: real CI
        (None, False),  # no creator: could be Mira's own, so CI is still awaited
    ],
)
async def test_forgejo_mira_named_success_counts_only_when_attributed(
    creator: dict[str, str] | None, merged: bool
) -> None:
    status: dict[str, Any] = {"context": "Mira", "status": "success"}
    if creator:
        status["creator"] = creator
    api = _MockForgejoMergeApi(statuses=[status])
    outcome = await _forgejo_merge(api)
    assert outcome.merged is merged
    assert outcome.ci_pending is not merged


@pytest.mark.asyncio
async def test_forgejo_unknown_token_account_exempts_no_mira_status() -> None:
    # If the /user lookup fails, no account is trusted: a failing Mira status blocks.
    class _Provider(_DummyForgejoProvider):
        async def _self_username(self) -> str:
            return ""

    api = _MockForgejoMergeApi(
        statuses=[
            {"context": "Mira", "status": "failure", "creator": _MIRA_BOT},
            {"context": "ci/build", "status": "success"},
        ]
    )
    outcome = await _forgejo_merge(api, provider=_Provider())
    assert "commit status 'Mira'" in outcome.reason
    assert api.merge_payloads == []

    # Nor does a success it can't attribute stand in for CI that never ran.
    api = _MockForgejoMergeApi(
        statuses=[{"context": "Mira", "status": "success", "creator": _MIRA_BOT}]
    )
    outcome = await _forgejo_merge(api, provider=_Provider())
    assert (outcome.ci_pending, outcome.reason) == (True, "no CI status reported yet")
    assert api.merge_payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "statuses", [[], [{"context": "Mira", "status": "success", "creator": _MIRA_BOT}]]
)
async def test_forgejo_waits_until_ci_reports_a_status(statuses: list[dict[str, Any]]) -> None:
    # Mira can finish before CI posts its first status: that is not a pass.
    api = _MockForgejoMergeApi(statuses=statuses)
    outcome = await _forgejo_merge(api)
    assert (outcome.eligible, outcome.ci_pending) == (False, True)
    assert "no CI status" in outcome.reason
    assert api.approved_payloads == []
    assert api.merge_payloads == []

    # A repo without CI opts out of the CI requirement.
    outcome = await _forgejo_merge(api, _fj_cfg(require_ci_success=False))
    assert outcome.merged is True


@pytest.mark.asyncio
async def test_forgejo_blocks_low_confidence_before_any_api_call() -> None:
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, score=4)
    assert outcome.eligible is False
    assert "4/5" in outcome.reason
    assert api.requests == []


@pytest.mark.asyncio
async def test_forgejo_blocks_unresolved_threads_and_disallowed_author() -> None:
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, provider=_DummyForgejoProvider(unresolved=[object()]))
    assert "unresolved bot review thread" in outcome.reason

    assert api.approved_payloads == []
    assert api.merge_payloads == []

    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, _fj_cfg(allowed_authors=["forgejo:someone"]))
    assert "allowed_authors" in outcome.reason
    assert api.approved_payloads == []
    assert api.merge_payloads == []

    outcome = await _forgejo_merge(
        _MockForgejoMergeApi(), _fj_cfg(allowed_authors=["forgejo:Octo-Dev"])
    )
    assert outcome.merged is True


@pytest.mark.asyncio
async def test_github_allowlists_do_not_authorize_forgejo() -> None:
    # Forgejo is opt-in: an existing GitHub setup never starts merging on Forgejo.
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, AutoMergeConfig(enabled=True))
    assert "auto_merge.platforms" in outcome.reason

    # Unprefixed repos and authors stay GitHub-only, even for an identical owner/repo.
    outcome = await _forgejo_merge(
        api, AutoMergeConfig(enabled=True, platforms=["forgejo"], repos=["octo-org/demo-app"])
    )
    assert "allowlist" in outcome.reason
    outcome = await _forgejo_merge(api, _fj_cfg(allowed_authors=["octo-dev"]))
    assert "allowed_authors" in outcome.reason
    assert api.approved_payloads == []
    assert api.merge_payloads == []


def test_allowlist_entries_are_scoped_to_their_forge() -> None:
    both = ["github", "forgejo"]
    cfg = AutoMergeConfig(enabled=True, platforms=both, repos=["octo-org/demo-app"])
    assert check_review_eligibility(cfg, "octo-org/demo-app", _clean_result())[0] is True
    assert (
        check_review_eligibility(cfg, "octo-org/demo-app", _clean_result(), "forgejo")[0] is False
    )

    cfg = AutoMergeConfig(enabled=True, platforms=both, repos=["forgejo:Octo-Org/Demo-App"])
    assert check_review_eligibility(cfg, "octo-org/demo-app", _clean_result(), "forgejo")[0] is True
    assert check_review_eligibility(cfg, "octo-org/demo-app", _clean_result())[0] is False

    cfg = AutoMergeConfig(enabled=True, platforms=both, repos=["github:octo-org/demo-app"])
    assert check_review_eligibility(cfg, "octo-org/demo-app", _clean_result())[0] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviews", "blocked"),
    [
        # Listed newest first: the newer change request still blocks.
        (
            [
                {"id": 2, "user": {"login": "teammate"}, "state": "REQUEST_CHANGES"},
                {"id": 1, "user": {"login": "teammate"}, "state": "APPROVED"},
            ],
            True,
        ),
        # Listed newest first: the newer approval clears the older change request.
        (
            [
                {"id": 2, "user": {"login": "teammate"}, "state": "APPROVED"},
                {"id": 1, "user": {"login": "teammate"}, "state": "REQUEST_CHANGES"},
            ],
            False,
        ),
    ],
)
async def test_forgejo_latest_review_per_user_wins_in_any_order(
    reviews: list[dict[str, Any]], blocked: bool
) -> None:
    api = _MockForgejoMergeApi(reviews=reviews)
    outcome = await _forgejo_merge(api)
    assert ("requested changes" in outcome.reason) is blocked
    assert outcome.merged is not blocked


@pytest.mark.asyncio
async def test_forgejo_refused_self_approval_fails_cleanly_without_merging() -> None:
    api = _MockForgejoMergeApi(pr_overrides={"user": {"login": "mira"}}, approve_status=422)
    outcome = await _forgejo_merge(api)
    assert (outcome.eligible, outcome.approved, outcome.merged) == (True, False, False)
    assert "HTTP 422" in outcome.reason
    assert "PR author" in outcome.reason
    assert api.merge_payloads == []


@pytest.mark.asyncio
async def test_forgejo_other_approval_422_keeps_forgejos_reason() -> None:
    # A 422 on someone else's PR (say, a stale commit) is not blamed on self-approval.
    api = _MockForgejoMergeApi(approve_status=422)
    outcome = await _forgejo_merge(api)
    assert "HTTP 422" in outcome.reason
    assert "PR author" not in outcome.reason
    assert api.merge_payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "fragment"),
    [
        (409, "Forgejo refused merge (HTTP 409)"),
        (405, "Forgejo refused merge (HTTP 405)"),
        (403, "Forgejo token lacks permission"),
    ],
)
async def test_forgejo_refused_merge_reports_why(status: int, fragment: str) -> None:
    api = _MockForgejoMergeApi(merge_status=status)
    outcome = await _forgejo_merge(api)
    assert (outcome.approved, outcome.merged) == (True, False)
    assert fragment in outcome.reason


@pytest.mark.asyncio
async def test_forgejo_needs_a_provider_with_a_token_and_api_url() -> None:
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, provider=_DummyProvider())  # no Forgejo API URL
    assert outcome.eligible is False
    assert "Forgejo token" in outcome.reason
    assert api.requests == []


def _fj_review(sha: str, login: str = "mira", state: str = "COMMENT", id_: int = 0) -> dict:
    return {"id": id_, "user": {"login": login}, "state": state, "commit_id": sha}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reviews", "commits", "expected_method"),
    [
        # Fix commits pushed on top of the first reviewed commit: squash them away.
        (
            [_fj_review("old11111", id_=1), _fj_review("abc12345", id_=2)],
            ["old11111", "abc12345"],
            "squash",
        ),
        # Listed newest first: still the oldest review decides.
        (
            [_fj_review("abc12345", id_=2), _fj_review("old11111", id_=1)],
            ["old11111", "abc12345"],
            "squash",
        ),
        # Reviewed once at the head: keep the author's commits.
        ([_fj_review("abc12345")], ["first000", "abc12345"], "merge"),
        # Force-pushed (or absorbed by base): the reviewed commit left the PR, keep commits.
        ([_fj_review("gone9999", id_=1), _fj_review("abc12345", id_=2)], ["abc12345"], "merge"),
        # Only a human reviewed the older commit.
        ([_fj_review("old11111", login="octo-dev")], ["old11111", "abc12345"], "merge"),
        # A dismissed review of an older commit does not count as a fix round.
        (
            [
                {**_fj_review("old11111", id_=1), "dismissed": True},
                _fj_review("abc12345", id_=2),
            ],
            ["old11111", "abc12345"],
            "merge",
        ),
        # A review request for the bot is not a review.
        (
            [_fj_review("old11111", state="REQUEST_REVIEW", id_=1), _fj_review("abc12345", id_=2)],
            ["old11111", "abc12345"],
            "merge",
        ),
    ],
)
async def test_forgejo_auto_method_squashes_only_after_fix_rounds(
    reviews: list[dict[str, Any]], commits: list[str], expected_method: str
) -> None:
    api = _MockForgejoMergeApi(reviews=reviews, commits=commits)
    outcome = await _forgejo_merge(api, _fj_cfg(method="auto"))
    assert outcome.merged is True
    assert api.merge_payloads[0]["Do"] == expected_method
    assert ("MergeTitleField" in api.merge_payloads[0]) is (expected_method == "squash")


@pytest.mark.asyncio
async def test_forgejo_repo_merge_policy_keeps_a_teammates_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mira.fork import merge_policy

    monkeypatch.setattr(
        merge_policy,
        "load_policy",
        lambda *_: merge_policy.MergePolicy(method="squash", keep_commits_for=["pablo-x"]),
    )
    api = _MockForgejoMergeApi(commits=["c1", "abc12345"], commit_authors=["luvcie", "pablo-x"])
    outcome = await _forgejo_merge(api)
    assert outcome.merged is True
    assert api.merge_payloads[0]["Do"] == "merge"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("repo_settings", "repo_status", "expected_method"),
    [
        ({"default_merge_style": "rebase"}, 200, "rebase"),
        ({"default_merge_style": "rebase-merge"}, 200, "rebase-merge"),
        ({"default_merge_style": "squash"}, 200, "squash"),
        ({"default_merge_style": "fast-forward-only"}, 200, "fast-forward-only"),
        ({"default_merge_style": "merge"}, 200, "merge"),
        # Nothing Mira can send, or settings it can't read: a merge commit, as before.
        ({"default_merge_style": "manually-merged"}, 200, "merge"),
        ({}, 200, "merge"),
        ({"message": "boom"}, 500, "merge"),
    ],
)
async def test_forgejo_repo_method_follows_the_default_merge_style(
    repo_settings: dict[str, Any], repo_status: int, expected_method: str
) -> None:
    api = _MockForgejoMergeApi(repo_settings=repo_settings, repo_status=repo_status)
    outcome = await _forgejo_merge(api)
    assert outcome.merged is True
    assert api.merge_payloads[0]["Do"] == expected_method
    assert ("MergeTitleField" in api.merge_payloads[0]) is (expected_method == "squash")


@pytest.mark.asyncio
async def test_forgejo_explicit_method_ignores_the_repo_default() -> None:
    api = _MockForgejoMergeApi(repo_settings={"default_merge_style": "rebase"})
    outcome = await _forgejo_merge(api, _fj_cfg(method="merge"))
    assert outcome.merged is True
    assert api.merge_payloads[0]["Do"] == "merge"
    assert not any(r.url.path == _FJ_REPO for r in api.requests)


@pytest.mark.asyncio
async def test_forgejo_repo_default_squash_keeps_a_teammates_commits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mira.fork import merge_policy

    monkeypatch.setattr(
        merge_policy,
        "load_policy",
        lambda *_: merge_policy.MergePolicy(method="repo", keep_commits_for=["pablo-x"]),
    )
    api = _MockForgejoMergeApi(
        commits=["c1", "abc12345"],
        commit_authors=["luvcie", "pablo-x"],
        repo_settings={"default_merge_style": "squash"},
    )
    outcome = await _forgejo_merge(api, _fj_cfg(method="rebase"))
    assert outcome.merged is True
    assert api.merge_payloads[0]["Do"] == "merge"


@pytest.mark.asyncio
async def test_unsupported_platform_is_skipped() -> None:
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True),
        provider=_DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://gitlab.example.test/octo-org/demo-app/-/merge_requests/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira",
        platform="gitlab",
    )
    assert outcome.eligible is False
    assert "github and forgejo" in outcome.reason


@pytest.mark.asyncio
async def test_forgejo_author_may_come_as_username_only() -> None:
    api = _MockForgejoMergeApi(pr_overrides={"user": {"username": "octo-dev"}})
    outcome = await _forgejo_merge(api, _fj_cfg(allowed_authors=["forgejo:octo-dev"]))
    assert outcome.merged is True


@pytest.mark.asyncio
async def test_forgejo_reads_the_forgejo_merge_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from mira.fork import merge_policy

    seen: list[tuple[str, ...]] = []

    def fake_load(*args: str) -> Any:
        seen.append(args)
        return merge_policy.MergePolicy()

    monkeypatch.setattr(merge_policy, "load_policy", fake_load)
    await _forgejo_merge(_MockForgejoMergeApi())
    assert seen == [("octo-org", "demo-app", "forgejo")]


def test_merge_policies_are_scoped_per_forge(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mira.dashboard import api
    from mira.dashboard.db import AppDatabase
    from mira.fork.dashboard_routes import _policy_platform
    from mira.fork.merge_policy import MergePolicy, load_policy, save_policy

    db = AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
    monkeypatch.setattr(api, "_app_db", db)

    save_policy("octo-org", "demo-app", MergePolicy(method="squash"))
    # GitHub keeps the key it had before Forgejo support.
    assert db.get_setting("fork.merge_policy:octo-org/demo-app") is not None
    assert load_policy("octo-org", "demo-app", "forgejo").method == "inherit"

    save_policy("octo-org", "demo-app", MergePolicy(method="rebase"), "forgejo")
    assert load_policy("octo-org", "demo-app").method == "squash"
    assert load_policy("octo-org", "demo-app", "forgejo").method == "rebase"
    # A GitHub owner path that spells out a forge never reaches that forge's policy.
    assert load_policy("forgejo:octo-org", "demo-app").method == "inherit"
    save_policy("forgejo:octo-org", "demo-app", MergePolicy(method="merge"))
    assert load_policy("octo-org", "demo-app", "forgejo").method == "rebase"

    # The dashboard edits the policy of the forge the repo is registered on.
    db.register_repo("fj-org", "only-here", platform="forgejo")
    assert _policy_platform("fj-org", "only-here") == "forgejo"
    db.register_repo("octo-org", "demo-app", platform="forgejo")
    db.register_repo("octo-org", "demo-app", platform="github")
    assert _policy_platform("octo-org", "demo-app") == "github"
    # An explicit platform reaches the Forgejo policy of a name that exists on both.
    assert _policy_platform("octo-org", "demo-app", "forgejo") == "forgejo"


def test_merge_policy_routes_take_an_explicit_platform(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from mira.dashboard import api
    from mira.dashboard.db import AppDatabase
    from mira.fork import dashboard_routes
    from mira.fork.merge_policy import load_policy

    db = AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
    monkeypatch.setattr(api, "_app_db", db)
    monkeypatch.setattr(dashboard_routes, "_require_admin", lambda _request: None)
    db.register_repo("octo-org", "demo-app", platform="github")
    db.register_repo("octo-org", "demo-app", platform="forgejo")
    app = FastAPI()
    app.include_router(api.router)
    client = TestClient(app)
    url = "/api/repos/octo-org/demo-app/merge-policy"

    put = client.put(f"{url}?platform=forgejo", json={"method": "rebase"})
    assert put.status_code == 200
    assert load_policy("octo-org", "demo-app", "forgejo").method == "rebase"
    assert load_policy("octo-org", "demo-app").method == "inherit"
    assert client.get(f"{url}?platform=forgejo").json()["method"] == "rebase"
    assert client.get(url).json()["method"] == "inherit"  # GitHub, as before

    assert client.get(f"{url}?platform=gitlab").status_code == 400
    github_only = "/api/repos/octo-org/github-only/merge-policy"
    db.register_repo("octo-org", "github-only", platform="github")
    assert (
        client.put(f"{github_only}?platform=forgejo", json={"method": "merge"}).status_code == 404
    )


# ── Forgejo review threads: resolver and Mira-verified fixes ─────────────────
# Forgejo can't resolve a conversation through its API, so Mira records the threads
# its fix verification confirmed and the unresolved-thread gate counts those, and
# conversations resolved in Forgejo's web UI ("resolver" set), as resolved.


def _threads_forgejo_provider(comments: list[dict[str, Any]]) -> Any:
    """A real ForgejoProvider whose review comments come from a list."""
    from mira.providers.forgejo import ForgejoProvider

    class _Provider(ForgejoProvider):
        async def _self_username(self) -> str:
            return "mira"

        async def _iter_review_comments(self, pr_info: PRInfo) -> Any:
            for comment in comments:
                yield {"id": 500, "user": _MIRA_BOT}, comment

        async def get_file_content(self, pr_info: PRInfo, path: str, ref: str) -> str:
            return "fixed = True\n"

    provider = _Provider("fj_test_token")
    provider._api = _FJ_API
    return provider


def _fj_comment(comment_id: int, resolver: dict[str, Any] | None = None) -> dict[str, Any]:
    """A PullReviewComment as Forgejo 15 returns it: "resolver", no "resolved"."""
    return {
        "id": comment_id,
        "body": f"Issue {comment_id}",
        "path": "src/app.ts",
        "position": 3,
        "original_position": 0,
        "resolver": resolver,
        "user": _MIRA_BOT,
    }


@pytest.fixture
def _app_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    from mira.dashboard import api
    from mira.dashboard.db import AppDatabase

    db = AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
    monkeypatch.setattr(api, "_app_db", db)
    return db


async def _verify(provider: Any, fixed: list[str]) -> tuple[int, int]:
    """Run Mira's fix verification with an LLM that confirms only ``fixed``."""
    from unittest.mock import AsyncMock, MagicMock

    from mira.core.threads import resolve_verified_threads

    llm = MagicMock()
    llm.complete = AsyncMock(
        return_value=json.dumps({"results": [{"id": i, "fixed": True} for i in fixed]})
    )
    pr_info = PRInfo(
        title="",
        description="",
        base_branch="main",
        head_branch="topic",
        url="https://forge.example.test/octo-org/demo-app/pulls/7",
        number=7,
        owner="octo-org",
        repo="demo-app",
        head_sha="abc12345",
        platform="forgejo",
    )
    checked, resolved, _remaining, _decisions = await resolve_verified_threads(
        provider, llm, pr_info, "mira", dry_run=False
    )
    return checked, resolved


@pytest.mark.asyncio
async def test_forgejo_thread_resolved_in_the_web_ui_does_not_block(_app_db: Any) -> None:
    api = _MockForgejoMergeApi()
    provider = _threads_forgejo_provider([_fj_comment(11, resolver={"login": "octo-dev"})])
    outcome = await _forgejo_merge(api, _fj_cfg(method="squash"), provider=provider)
    assert (outcome.eligible, outcome.approved, outcome.merged) == (True, True, True)


@pytest.mark.asyncio
async def test_forgejo_unverified_thread_still_blocks(_app_db: Any) -> None:
    api = _MockForgejoMergeApi()
    provider = _threads_forgejo_provider([_fj_comment(11), _fj_comment(21)])
    assert await _verify(provider, fixed=["11"]) == (2, 1)

    outcome = await _forgejo_merge(api, provider=provider)
    assert outcome.eligible is False
    assert outcome.reason == "1 unresolved bot review thread(s)"
    assert api.approved_payloads == []
    assert api.merge_payloads == []


@pytest.mark.asyncio
async def test_forgejo_verified_fixed_threads_clear_the_gate_after_a_restart(
    _app_db: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, caplog: Any
) -> None:
    from mira.dashboard import api as dashboard_api
    from mira.dashboard.db import AppDatabase

    comments = [_fj_comment(11), _fj_comment(21)]
    with caplog.at_level("ERROR"):
        assert await _verify(_threads_forgejo_provider(comments), fixed=["11", "21"]) == (2, 2)
    assert "Failed to resolve" not in caplog.text

    # Restart: a new database connection and a new provider before auto-merge runs.
    _app_db.close()
    monkeypatch.setattr(
        dashboard_api, "_app_db", AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
    )
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(
        api, _fj_cfg(method="squash"), provider=_threads_forgejo_provider(comments)
    )
    assert (outcome.eligible, outcome.approved, outcome.merged) == (True, True, True)


@pytest.mark.asyncio
async def test_github_unresolved_thread_ignores_forgejo_fixed_record(_app_db: Any) -> None:
    from mira.fork import forgejo_fixed_threads

    # The same owner/repo#number and thread id recorded as fixed on Forgejo.
    instance = forgejo_fixed_threads.instance_id(_FJ_API)
    assert forgejo_fixed_threads.add(instance, "octo-org", "demo-app", 7, ["123"]) == 1

    api = _MockGitHubMergeApi()
    outcome = await maybe_auto_merge(
        cfg=AutoMergeConfig(enabled=True, repos=["octo-org/demo-app"]),
        provider=_DummyProvider(unresolved=[{"id": "123"}]),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        head_sha="abc12345",
        result=_clean_result(score=5),
        bot_name="mira-bot",
        transport=httpx.MockTransport(api.handler),
    )
    assert outcome.eligible is False
    assert outcome.reason == "1 unresolved bot review thread(s)"


def test_only_the_forgejo_provider_reads_the_fixed_threads_record() -> None:
    import pathlib

    import mira

    src = pathlib.Path(mira.__file__).parent
    users = sorted(
        p.relative_to(src).as_posix()
        for p in src.rglob("*.py")
        if "forgejo_fixed_threads" in p.read_text(encoding="utf-8")
        and p.name != "forgejo_fixed_threads.py"
    )
    assert users == ["providers/forgejo.py"]


@pytest.mark.asyncio
async def test_forgejo_bot_comment_without_an_id_still_blocks(_app_db: Any) -> None:
    comment = _fj_comment(11)
    comment["id"] = None
    provider = _threads_forgejo_provider([comment])
    checked, resolved = await _verify(provider, fixed=["no-id:500:0"])
    assert (checked, resolved) == (1, 0)  # called fixed, but there is no id to record

    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, provider=provider)
    assert outcome.reason == "1 unresolved bot review thread(s)"
    assert api.approved_payloads == []
    assert api.merge_payloads == []


_FJ_KEY = "forgejo:octo-org/demo-app"


def test_overrides_replace_only_what_they_set() -> None:
    cfg = AutoMergeConfig(
        enabled=True,
        merge=False,
        allowed_authors=["forgejo:octo-dev"],
        overrides={
            "forgejo:Octo-Org/Demo-App": {"merge": True, "require_ci_success": False},
            "octo-org/demo-app": {"allowed_authors": []},
        },
    )
    forgejo = cfg.for_repo("octo-org/demo-app", "forgejo")
    assert (forgejo.merge, forgejo.require_ci_success) == (True, False)
    assert (forgejo.enabled, forgejo.allowed_authors) == (True, ["forgejo:octo-dev"])

    # The same-named GitHub repo only gets its own override, where [] is a value too.
    github = cfg.for_repo("octo-org/demo-app", "github")
    assert (github.merge, github.require_ci_success) == (False, True)
    assert github.allowed_authors == []

    assert cfg.for_repo("octo-org/other", "forgejo") == cfg


@pytest.mark.parametrize(
    "overrides",
    [
        {"demo-app": {}},
        {"octo-org/": {}},
        {"gitlab:octo-org/demo-app": {}},
        {"octo-org/demo-app": {"merge_author": ["octo-dev"]}},
        {"octo-org/demo-app": {"min_confidence": 6}},
        {"octo-org/demo-app": {}, "github:Octo-Org/demo-app": {}},
    ],
)
def test_overrides_reject_mistakes(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        AutoMergeConfig(overrides=overrides)


@pytest.mark.asyncio
async def test_override_does_not_add_a_repo_to_the_allowlist() -> None:
    api = _MockForgejoMergeApi()
    cfg = AutoMergeConfig(
        enabled=True,
        platforms=["forgejo"],
        repos=["forgejo:octo-org/other"],
        overrides={_FJ_KEY: {"merge": True}},
    )
    outcome = await _forgejo_merge(api, cfg.for_repo("octo-org/demo-app", "forgejo"))
    assert not outcome.eligible
    assert api.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("merge_authors", "merged"),
    [
        ([], True),
        (["forgejo:Octo-Dev"], True),
        (["forgejo:someone-else"], False),
        # An unprefixed login is GitHub's, so it never merges a Forgejo PR.
        (["octo-dev"], False),
    ],
)
async def test_merge_authors_limits_merging_but_not_approval(
    merge_authors: list[str], merged: bool
) -> None:
    api = _MockForgejoMergeApi()
    outcome = await _forgejo_merge(api, _fj_cfg(merge_authors=merge_authors))
    assert (outcome.eligible, outcome.approved, outcome.merged) == (True, True, merged)
    assert len(api.approved_payloads) == 1
    assert len(api.merge_payloads) == int(merged)


@pytest.mark.asyncio
async def test_merge_authors_does_not_make_an_author_eligible() -> None:
    api = _MockForgejoMergeApi()
    cfg = _fj_cfg(allowed_authors=["forgejo:someone-else"], merge_authors=["forgejo:octo-dev"])
    outcome = await _forgejo_merge(api, cfg)
    assert not outcome.eligible
    assert (api.approved_payloads, api.merge_payloads) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default", "override", "runs"),
    [(True, False, False), (False, True, True)],
)
async def test_review_hook_uses_the_repos_own_policy(
    monkeypatch: pytest.MonkeyPatch, default: bool, override: bool, runs: bool
) -> None:
    from mira.config import MiraConfig
    from mira.core import auto_merge
    from mira.fork import reactions

    seen: list[AutoMergeConfig] = []

    async def fake_merge(*, cfg: AutoMergeConfig, **_: Any) -> Any:
        seen.append(cfg)
        return auto_merge.AutoMergeOutcome(eligible=True, approved=True, merged=False, reason="ok")

    monkeypatch.setattr(auto_merge, "maybe_auto_merge", fake_merge)
    config = MiraConfig(
        auto_merge=AutoMergeConfig(
            enabled=default, overrides={_FJ_KEY: {"enabled": override, "min_confidence": 4}}
        )
    )
    await reactions.maybe_run_auto_merge(
        config=config,
        provider=_DummyForgejoProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://forge.example.test/octo-org/demo-app/pulls/7",
        head_sha="abc12345",
        result=_clean_result(),
        bot_name="mira",
        platform="forgejo",
    )
    assert [cfg.min_confidence for cfg in seen] == ([4] if runs else [])


def _finding(severity: Severity) -> ReviewComment:
    return ReviewComment(
        path="src/app.ts",
        line=3,
        end_line=None,
        severity=severity,
        category="bug",
        title="Unchecked input",
        body="Validate it.",
        confidence=0.9,
    )


async def _review_on(
    platform: str, api: Any, cfg: AutoMergeConfig, result: ReviewResult, **kwargs: Any
) -> Any:
    return await maybe_auto_merge(
        cfg=cfg,
        provider=_DummyForgejoProvider() if platform == "forgejo" else _DummyProvider(),
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://example.test/octo-org/demo-app/pulls/7",
        head_sha="abc12345",
        result=result,
        bot_name=kwargs.pop("bot_name", "mira"),
        platform=platform,
        transport=httpx.MockTransport(api.handler),
        **kwargs,
    )


def _request_cfg(**kwargs: Any) -> AutoMergeConfig:
    settings = {"request_changes": True, **kwargs}
    return AutoMergeConfig(enabled=True, platforms=["github", "forgejo"], **settings)


_BOTH_FORGES = pytest.mark.parametrize(
    ("platform", "make_api"),
    [("github", _MockGitHubMergeApi), ("forgejo", _MockForgejoMergeApi)],
)


@pytest.mark.asyncio
@_BOTH_FORGES
async def test_findings_to_fix_request_changes(platform: str, make_api: Any) -> None:
    api = make_api(pr_overrides={"mergeable": False})
    result = _clean_result(
        score=2,
        comments=[_finding(Severity.BLOCKER), _finding(Severity.NITPICK)],
        reviewer_label="6.2 Sol (high)",
    )
    outcome = await _review_on(platform, api, _request_cfg(), result)
    assert (outcome.changes_requested, outcome.approved, outcome.merged) == (True, False, False)
    assert api.approved_payloads == [
        {
            "commit_id": "abc12345",
            "event": "REQUEST_CHANGES",
            "body": "Changes requested by [Mira](https://miracode.ai/) (6.2 Sol (high)): "
            "1 finding to fix.",
        }
    ]
    assert api.merge_payloads == []


@pytest.mark.asyncio
@_BOTH_FORGES
@pytest.mark.parametrize(
    ("cfg", "result", "pr"),
    [
        # Off by default.
        ({"request_changes": False}, {"comments": [Severity.BLOCKER]}, {}),
        # Nothing that has to be fixed.
        ({}, {"comments": [Severity.SUGGESTION]}, {}),
        ({}, {"score": 3}, {}),
        # Mira would never approve these, so its request could never be cleared.
        ({"repos": ["octo-org/other"]}, {"comments": [Severity.BLOCKER]}, {}),
        ({"allowed_authors": ["someone-else"]}, {"comments": [Severity.BLOCKER]}, {}),
        ({"exclude_paths": ["src/**"]}, {"comments": [Severity.BLOCKER]}, {}),
        ({}, {"comments": [Severity.BLOCKER]}, {"labels": [{"name": "wip"}]}),
        ({}, {"comments": [Severity.BLOCKER]}, {"draft": True}),
        # The review is of an older commit.
        (
            {},
            {"comments": [Severity.BLOCKER]},
            {"head": {"sha": "newer999", "repo": {"full_name": "octo-org/demo-app"}}},
        ),
    ],
)
async def test_changes_are_not_requested(
    platform: str, make_api: Any, cfg: dict[str, Any], result: dict[str, Any], pr: dict[str, Any]
) -> None:
    api = make_api(pr_overrides=pr)
    review = _clean_result(
        score=result.get("score", 2), comments=[_finding(s) for s in result.get("comments", [])]
    )
    outcome = await _review_on(platform, api, _request_cfg(**cfg), review)
    assert not outcome.changes_requested
    assert api.approved_payloads == []


@pytest.mark.asyncio
@_BOTH_FORGES
async def test_key_issues_alone_request_changes(platform: str, make_api: Any) -> None:
    api = make_api()
    result = _clean_result(key_issues=[KeyIssue(issue="Data loss", path="src/app.ts", line=3)])
    assert (await _review_on(platform, api, _request_cfg(), result)).changes_requested


@pytest.mark.asyncio
@_BOTH_FORGES
async def test_refused_or_superseded_request_is_reported(platform: str, make_api: Any) -> None:
    result = _clean_result(comments=[_finding(Severity.WARNING)])
    refused = make_api(approve_status=422)
    assert not (await _review_on(platform, refused, _request_cfg(), result)).changes_requested

    superseded = make_api()
    outcome = await _review_on(
        platform, superseded, _request_cfg(), result, still_current=lambda: False
    )
    assert not outcome.changes_requested
    assert superseded.approved_payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_name", ["mira", "another-name"])
async def test_forgejo_own_request_does_not_block_the_later_approval(bot_name: str) -> None:
    # The token's account is "mira" whatever the configured bot name is.
    own = {"id": 1, "user": {"login": "mira"}, "state": "REQUEST_CHANGES"}
    api = _MockForgejoMergeApi(reviews=[own])
    outcome = await _review_on(
        "forgejo", api, _request_cfg(merge=False), _clean_result(), bot_name=bot_name
    )
    assert outcome.approved


def test_request_changes_needs_approve() -> None:
    with pytest.raises(ValueError, match="needs approve"):
        AutoMergeConfig(request_changes=True, approve=False)
    with pytest.raises(ValueError, match="needs approve"):
        AutoMergeConfig(request_changes=True, overrides={"octo-org/demo-app": {"approve": False}})
    AutoMergeConfig(
        request_changes=True,
        overrides={"octo-org/demo-app": {"approve": False, "request_changes": False}},
    )
