"""Tests for PR/MR main-post emoji reactions during review and merge."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mira.config import AutoMergeConfig, MiraConfig, ReviewConfig
from mira.core.auto_merge import AutoMergeOutcome
from mira.fork.reactions import review_outcome_reaction
from mira.models import (
    ChunkFailure,
    PRInfo,
    ReviewComment,
    ReviewResult,
    Severity,
    WalkthroughConfidenceScore,
    WalkthroughResult,
)
from mira.platforms.handlers import run_pr_command, run_pr_review
from mira.providers.forgejo import ForgejoProvider
from mira.providers.github import GitHubProvider
from mira.providers.gitlab import GitLabProvider


def _comment(severity: Severity) -> ReviewComment:
    return ReviewComment(
        path="app.py",
        line=10,
        end_line=None,
        severity=severity,
        category="bug",
        title="t",
        body="b",
        confidence=0.9,
    )


def _result(
    score: int | None,
    *,
    comments: list[ReviewComment] | None = None,
    failed_chunks: list[ChunkFailure] | None = None,
    security_failures: list[ChunkFailure] | None = None,
) -> ReviewResult:
    wt = (
        WalkthroughResult(
            summary="ok",
            confidence_score=WalkthroughConfidenceScore(score=score, label="L", reason="R"),
        )
        if score is not None
        else None
    )
    return ReviewResult(
        comments=comments or [],
        summary="done",
        walkthrough=wt,
        failed_chunks=failed_chunks or [],
        security_failures=security_failures or [],
    )


class TestReviewOutcomeReaction:
    def test_perfect_five_returns_heart(self) -> None:
        assert review_outcome_reaction(_result(5)) == "heart"

    def test_four_returns_thumbs_up(self) -> None:
        assert review_outcome_reaction(_result(4, comments=[_comment(Severity.SUGGESTION)])) == "+1"
        assert review_outcome_reaction(_result(4, comments=[_comment(Severity.WARNING)])) == "+1"

    def test_three_or_lower_returns_none(self) -> None:
        assert review_outcome_reaction(_result(3)) is None
        assert review_outcome_reaction(_result(2)) is None
        assert review_outcome_reaction(_result(1)) is None

    def test_blocker_or_incomplete_returns_none(self) -> None:
        assert review_outcome_reaction(_result(5, comments=[_comment(Severity.BLOCKER)])) is None
        assert (
            review_outcome_reaction(_result(5, failed_chunks=[ChunkFailure(chunk_index=0)])) is None
        )
        assert (
            review_outcome_reaction(_result(5, security_failures=[ChunkFailure(chunk_index=0)]))
            is None
        )

    def test_no_walkthrough_fallback(self) -> None:
        assert review_outcome_reaction(_result(None)) == "heart"
        assert (
            review_outcome_reaction(_result(None, comments=[_comment(Severity.SUGGESTION)])) == "+1"
        )
        assert review_outcome_reaction(_result(None, comments=[_comment(Severity.WARNING)])) is None


class _RecordingProvider:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    async def add_pr_reaction(self, pr_info: PRInfo, reaction: str) -> None:
        self.events.append(("add", reaction))

    async def remove_pr_reaction(
        self, pr_info: PRInfo, reaction: str, *, bot_login: str | None = None
    ) -> None:
        self.events.append(("remove", reaction))

    async def get_pr_info(self, pr_url: str) -> PRInfo:
        return PRInfo(
            title="PR",
            description="",
            base_branch="main",
            head_branch="feat",
            url=pr_url,
            number=1,
            owner="acme",
            repo="app",
            head_sha="abc123",
        )


class TestHandlerReactionLifecycle:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("review_res", "expected_final"),
        [
            (_result(5), "heart"),
            (_result(4, comments=[_comment(Severity.SUGGESTION)]), "+1"),
            (_result(3, comments=[_comment(Severity.WARNING)]), None),
        ],
    )
    async def test_run_pr_review_reactions(
        self, review_res: ReviewResult, expected_final: str | None
    ) -> None:
        provider = _RecordingProvider()
        cfg = MiraConfig(review=ReviewConfig(pr_reactions=True))

        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch("mira.platforms.handlers._build_stage_llms", return_value={"llm": MagicMock()}),
            patch("mira.platforms.handlers.ReviewEngine") as mock_engine_cls,
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
            patch("mira.dashboard.api._app_db") as mock_db,
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            mock_tracker.try_start.return_value = True
            # The slot must free only after the final reactions land.
            mock_tracker.complete.side_effect = lambda *a, **k: provider.events.append(
                ("tracker", "complete")
            )
            mock_db.get_repo.return_value = None
            mock_engine_cls.return_value.review_pr = AsyncMock(return_value=review_res)

            await run_pr_review(
                provider=provider,
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                is_private=False,
                bot_name="mira-bot",
            )

        assert ("add", "eyes") in provider.events
        assert ("remove", "eyes") in provider.events
        assert provider.events.index(("add", "eyes")) < provider.events.index(("remove", "eyes"))
        assert provider.events[-1] == ("tracker", "complete")
        if expected_final is not None:
            assert ("add", expected_final) in provider.events
        else:
            assert ("add", "+1") not in provider.events
            assert ("add", "heart") not in provider.events

    @pytest.mark.asyncio
    async def test_auto_merge_adds_rocket_reaction(self) -> None:
        provider = _RecordingProvider()
        cfg = MiraConfig(
            review=ReviewConfig(pr_reactions=True),
            auto_merge=AutoMergeConfig(enabled=True, repos=["acme/app"]),
        )

        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch("mira.platforms.handlers._build_stage_llms", return_value={"llm": MagicMock()}),
            patch("mira.platforms.handlers.ReviewEngine") as mock_engine_cls,
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
            patch("mira.dashboard.api._app_db") as mock_db,
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
            patch(
                "mira.core.auto_merge.maybe_auto_merge",
                new_callable=AsyncMock,
                return_value=AutoMergeOutcome(
                    eligible=True, approved=True, merged=True, reason="ok"
                ),
            ),
        ):
            mock_tracker.try_start.return_value = True
            mock_db.get_repo.return_value = None
            mock_engine_cls.return_value.review_pr = AsyncMock(return_value=_result(5))

            await run_pr_review(
                provider=provider,
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                is_private=False,
                bot_name="mira-bot",
            )

        assert ("add", "heart") in provider.events
        assert ("add", "rocket") in provider.events
        assert provider.events.index(("add", "heart")) < provider.events.index(("add", "rocket"))

    @pytest.mark.asyncio
    async def test_failure_removes_eyes_and_cancel_keeps_eyes(self) -> None:
        provider_err = _RecordingProvider()
        cfg = MiraConfig(review=ReviewConfig(pr_reactions=True))

        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch("mira.platforms.handlers._build_stage_llms", return_value={"llm": MagicMock()}),
            patch("mira.platforms.handlers.ReviewEngine") as mock_engine_cls,
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
            patch("mira.dashboard.api._app_db") as mock_db,
        ):
            mock_tracker.try_start.return_value = True
            mock_db.get_repo.return_value = None
            mock_engine_cls.return_value.review_pr = AsyncMock(side_effect=RuntimeError("boom"))

            with pytest.raises(RuntimeError, match="boom"):
                await run_pr_review(
                    provider=provider_err,
                    owner="acme",
                    repo="app",
                    number=1,
                    pr_url="https://github.com/acme/app/pull/1",
                    is_private=False,
                    bot_name="mira-bot",
                )

        assert ("add", "eyes") in provider_err.events
        assert ("remove", "eyes") in provider_err.events

        provider_cancel = _RecordingProvider()
        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch("mira.platforms.handlers._build_stage_llms", return_value={"llm": MagicMock()}),
            patch("mira.platforms.handlers.ReviewEngine") as mock_engine_cls,
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
            patch("mira.dashboard.api._app_db") as mock_db,
        ):
            mock_tracker.try_start.return_value = True
            mock_db.get_repo.return_value = None
            mock_engine_cls.return_value.review_pr = AsyncMock(side_effect=asyncio.CancelledError())

            with pytest.raises(asyncio.CancelledError):
                await run_pr_review(
                    provider=provider_cancel,
                    owner="acme",
                    repo="app",
                    number=1,
                    pr_url="https://github.com/acme/app/pull/1",
                    is_private=False,
                    bot_name="mira-bot",
                )

        assert ("add", "eyes") in provider_cancel.events
        assert ("remove", "eyes") not in provider_cancel.events

    @pytest.mark.asyncio
    async def test_disabled_pr_reactions_makes_no_calls(self) -> None:
        provider = _RecordingProvider()
        cfg = MiraConfig(review=ReviewConfig(pr_reactions=False))

        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch("mira.platforms.handlers._build_stage_llms", return_value={"llm": MagicMock()}),
            patch("mira.platforms.handlers.ReviewEngine") as mock_engine_cls,
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
            patch("mira.dashboard.api._app_db") as mock_db,
            patch("mira.outbound_webhooks.dispatch_event", new_callable=AsyncMock),
        ):
            mock_tracker.try_start.return_value = True
            mock_db.get_repo.return_value = None
            mock_engine_cls.return_value.review_pr = AsyncMock(return_value=_result(5))

            await run_pr_review(
                provider=provider,
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                is_private=False,
                bot_name="mira-bot",
            )

        assert provider.events == []

    @pytest.mark.asyncio
    async def test_skip_branches_skips_automatic_review(self) -> None:
        from mira.platforms.webhook_skips import SkipReason

        provider = _RecordingProvider()
        cfg = MiraConfig(review=ReviewConfig(skip_branches=["chore/upstream-sync-*"]))
        skips: list[SkipReason] = []
        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
        ):
            await run_pr_review(
                provider=provider,
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                is_private=False,
                bot_name="mira-bot",
                head_branch="chore/upstream-sync-305d4e7",
                on_skip=skips.append,
            )
        assert skips == [SkipReason.SKIP_BRANCH]
        mock_tracker.try_start.assert_not_called()
        assert provider.events == []

    @pytest.mark.asyncio
    async def test_command_review_updates_reactions_and_adds_rocket(self) -> None:
        provider = _RecordingProvider()
        cfg = MiraConfig(
            review=ReviewConfig(pr_reactions=True),
            auto_merge=AutoMergeConfig(enabled=True, repos=["acme/app"]),
        )

        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch(
                "mira.platforms.handlers.is_command_allowed",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("mira.platforms.handlers._build_stage_llms", return_value={"llm": MagicMock()}),
            patch("mira.platforms.handlers.ReviewEngine") as mock_engine_cls,
            patch("mira.platforms.handlers.review_tracker") as mock_tracker,
            patch(
                "mira.core.auto_merge.maybe_auto_merge",
                new_callable=AsyncMock,
                return_value=AutoMergeOutcome(
                    eligible=True, approved=True, merged=True, reason="ok"
                ),
            ),
        ):
            mock_tracker.try_start.return_value = True
            mock_engine_cls.return_value.review_pr = AsyncMock(return_value=_result(5))
            mock_engine_cls.return_value._pr_info = PRInfo(
                title="PR",
                description="",
                base_branch="main",
                head_branch="feat",
                url="https://github.com/acme/app/pull/1",
                number=1,
                owner="acme",
                repo="app",
                head_sha="abc123",
            )

            await run_pr_command(
                provider=provider,
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                question="review",
                actor="alice",
                bot_name="mira-bot",
            )

        assert ("add", "eyes") in provider.events
        assert ("remove", "eyes") in provider.events
        assert ("add", "heart") in provider.events
        assert ("add", "rocket") in provider.events


class TestProviderReactionWire:
    @pytest.mark.asyncio
    async def test_github_add_and_remove_only_own_reaction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, str(request.url), request.content.decode()))
            if request.method == "POST":
                return httpx.Response(201, json={"id": 42})
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json=[
                        {"id": 10, "content": "eyes", "user": {"login": "alice"}},
                        {"id": 42, "content": "eyes", "user": {"login": "mira-bot[bot]"}},
                    ],
                )
            if request.method == "DELETE":
                return httpx.Response(204)
            return httpx.Response(404)

        real_client = httpx.AsyncClient

        def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(_handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _patched_client)
        pr_info = PRInfo(
            title="PR",
            description="",
            base_branch="main",
            head_branch="feat",
            url="https://github.com/acme/app/pull/7",
            number=7,
            owner="acme",
            repo="app",
        )
        gh = GitHubProvider("tok")
        await gh.add_pr_reaction(pr_info, "eyes")
        await gh.remove_pr_reaction(pr_info, "eyes", bot_login="mira-bot")

        assert calls[0][0] == "POST"
        assert calls[0][1].endswith("/repos/acme/app/issues/7/reactions")
        assert '"eyes"' in calls[0][2]
        delete_calls = [c for c in calls if c[0] == "DELETE"]
        assert len(delete_calls) == 1
        assert delete_calls[0][1].endswith("/repos/acme/app/issues/7/reactions/42")

    @pytest.mark.asyncio
    async def test_gitlab_maps_thumbsup_and_deletes_only_own_award(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, str, str]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, str(request.url), request.content.decode()))
            if request.method == "POST":
                return httpx.Response(201, json={"id": 99})
            if request.method == "GET" and request.url.path.endswith("/user"):
                return httpx.Response(200, json={"username": "mira-bot"})
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json=[
                        {"id": 11, "name": "thumbsup", "user": {"username": "alice"}},
                        {"id": 99, "name": "thumbsup", "user": {"username": "mira-bot"}},
                    ],
                )
            if request.method == "DELETE":
                return httpx.Response(204)
            return httpx.Response(404)

        real_client = httpx.AsyncClient

        def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(_handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _patched_client)
        pr_info = PRInfo(
            title="MR",
            description="",
            base_branch="main",
            head_branch="feat",
            url="https://gitlab.com/acme/app/-/merge_requests/3",
            number=3,
            owner="acme",
            repo="app",
        )
        gl = GitLabProvider("tok")
        await gl.add_pr_reaction(pr_info, "+1")
        await gl.remove_pr_reaction(pr_info, "+1", bot_login="mira-bot")

        assert calls[0][0] == "POST"
        assert '"thumbsup"' in calls[0][2]
        delete_calls = [c for c in calls if c[0] == "DELETE"]
        assert len(delete_calls) == 1
        assert delete_calls[0][1].endswith("/merge_requests/3/award_emoji/99")

    @pytest.mark.asyncio
    async def test_forgejo_add_and_delete_reaction(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[tuple[str, str, str]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, str(request.url), request.content.decode()))
            if request.method == "POST":
                return httpx.Response(201, json={"content": "heart"})
            if request.method == "DELETE":
                return httpx.Response(200)
            return httpx.Response(404)

        real_client = httpx.AsyncClient

        def _patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            kwargs["transport"] = httpx.MockTransport(_handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", _patched_client)
        pr_info = PRInfo(
            title="PR",
            description="",
            base_branch="main",
            head_branch="feat",
            url="https://codeberg.org/acme/app/pulls/5",
            number=5,
            owner="acme",
            repo="app",
        )
        fj = ForgejoProvider("tok")
        await fj.add_pr_reaction(pr_info, "heart")
        await fj.remove_pr_reaction(pr_info, "heart", bot_login="mira-bot")

        assert calls[0][0] == "POST"
        assert calls[0][1].endswith("/repos/acme/app/issues/5/reactions")
        assert '"heart"' in calls[0][2]
        assert calls[1][0] == "DELETE"
        assert calls[1][1].endswith("/repos/acme/app/issues/5/reactions")
        assert '"heart"' in calls[1][2]


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["github", "forgejo"])
async def test_auto_merge_waits_for_running_ci_then_merges(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    from mira.fork import reactions

    monkeypatch.setattr(reactions, "CI_POLL_SECONDS", 0)
    outcomes = [
        AutoMergeOutcome(
            eligible=False, reason="CI check 'python' still in_progress", ci_pending=True
        ),
        AutoMergeOutcome(
            eligible=False, reason="CI check 'python' still in_progress", ci_pending=True
        ),
        AutoMergeOutcome(eligible=True, approved=True, merged=True),
    ]
    mock_merge = AsyncMock(side_effect=outcomes)
    provider = _RecordingProvider()
    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True, ci_wait_minutes=5))
    with patch("mira.core.auto_merge.maybe_auto_merge", mock_merge):
        await reactions.maybe_run_auto_merge(
            config=cfg,
            provider=provider,
            owner="acme",
            repo="app",
            number=1,
            pr_url="https://github.com/acme/app/pull/1",
            head_sha="abc12345",
            result=_result(5),
            bot_name="mira-bot",
            platform=platform,
        )
        # The first check returns immediately; the wait continues in the background.
        assert mock_merge.await_count == 1
        await asyncio.gather(*list(reactions._ci_waits.values()))
    assert mock_merge.await_count == 3
    assert ("add", "rocket") in provider.events


@pytest.mark.asyncio
async def test_auto_merge_does_not_wait_on_failed_ci() -> None:
    from mira.fork import reactions

    mock_merge = AsyncMock(
        return_value=AutoMergeOutcome(
            eligible=False, reason="CI check 'python' concluded with 'failure'"
        )
    )
    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True))
    waits_before = dict(reactions._ci_waits)
    with patch("mira.core.auto_merge.maybe_auto_merge", mock_merge):
        await reactions.maybe_run_auto_merge(
            config=cfg,
            provider=_RecordingProvider(),
            owner="acme",
            repo="app",
            number=1,
            pr_url="https://github.com/acme/app/pull/1",
            head_sha="abc12345",
            result=_result(5),
            bot_name="mira-bot",
            platform="github",
        )
    assert mock_merge.await_count == 1
    assert "github:acme/app#1" not in reactions._ci_waits or reactions._ci_waits == waits_before


@pytest.mark.asyncio
async def test_new_ci_wait_replaces_the_previous_one_for_the_same_pr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mira.fork import reactions

    monkeypatch.setattr(reactions, "CI_POLL_SECONDS", 3600)
    pending = AutoMergeOutcome(eligible=False, reason="still in_progress", ci_pending=True)
    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True, ci_wait_minutes=5))
    kwargs: dict[str, Any] = {
        "config": cfg,
        "provider": _RecordingProvider(),
        "owner": "acme",
        "repo": "dup",
        "number": 9,
        "pr_url": "https://github.com/acme/dup/pull/9",
        "head_sha": "abc12345",
        "result": _result(5),
        "bot_name": "mira-bot",
        "platform": "github",
    }
    with patch("mira.core.auto_merge.maybe_auto_merge", AsyncMock(return_value=pending)):
        await reactions.maybe_run_auto_merge(**kwargs)
        first = reactions._ci_waits["github:acme/dup#9"]
        await reactions.maybe_run_auto_merge(**kwargs)
        second = reactions._ci_waits["github:acme/dup#9"]
        await asyncio.sleep(0)
        assert first is not second
        assert first.cancelled()
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second


@pytest.mark.asyncio
async def test_ineligible_rerun_cancels_an_older_ci_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    from mira.fork import reactions

    monkeypatch.setattr(reactions, "CI_POLL_SECONDS", 3600)
    pending = AutoMergeOutcome(eligible=False, reason="still in_progress", ci_pending=True)
    low_score = AutoMergeOutcome(eligible=False, reason="confidence score 4/5 below required 5/5")
    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True, ci_wait_minutes=5))
    kwargs: dict[str, Any] = {
        "config": cfg,
        "provider": _RecordingProvider(),
        "owner": "acme",
        "repo": "stale",
        "number": 3,
        "pr_url": "https://github.com/acme/stale/pull/3",
        "head_sha": "abc12345",
        "result": _result(5),
        "bot_name": "mira-bot",
        "platform": "github",
    }
    with patch(
        "mira.core.auto_merge.maybe_auto_merge", AsyncMock(side_effect=[pending, low_score])
    ):
        await reactions.maybe_run_auto_merge(**kwargs)
        waiting = reactions._ci_waits["github:acme/stale#3"]
        await reactions.maybe_run_auto_merge(**kwargs)
        await asyncio.sleep(0)
    assert waiting.cancelled()
    assert "github:acme/stale#3" not in reactions._ci_waits


@pytest.mark.asyncio
async def test_ci_wait_runs_a_final_check_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from mira.fork import reactions

    # Budget shorter than one poll: the only re-check must still happen, at the deadline.
    monkeypatch.setattr(reactions, "CI_POLL_SECONDS", 60)
    pending = AutoMergeOutcome(eligible=False, reason="still in_progress", ci_pending=True)
    merged = AutoMergeOutcome(eligible=True, approved=True, merged=True)
    mock_merge = AsyncMock(side_effect=[pending, merged])
    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True, ci_wait_minutes=1))
    cfg.auto_merge.ci_wait_minutes = 0.0005  # type: ignore[assignment]  # ~0.03s budget
    with patch("mira.core.auto_merge.maybe_auto_merge", mock_merge):
        await reactions.maybe_run_auto_merge(
            config=cfg,
            provider=_RecordingProvider(),
            owner="acme",
            repo="deadline",
            number=4,
            pr_url="https://github.com/acme/deadline/pull/4",
            head_sha="abc12345",
            result=_result(5),
            bot_name="mira-bot",
            platform="github",
        )
        await asyncio.gather(*list(reactions._ci_waits.values()))
    assert mock_merge.await_count == 2


@pytest.mark.asyncio
async def test_older_overlapping_evaluation_cannot_start_a_wait() -> None:
    from mira.fork import reactions

    release_old = asyncio.Event()
    pending = AutoMergeOutcome(eligible=False, reason="still in_progress", ci_pending=True)
    low_score = AutoMergeOutcome(eligible=False, reason="confidence score 4/5 below required 5/5")
    calls = 0

    async def fake_merge(**_kwargs: Any) -> AutoMergeOutcome:
        nonlocal calls
        calls += 1
        if calls == 1:  # older evaluation: still checking when the newer one finishes
            await release_old.wait()
            return pending
        return low_score

    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True, ci_wait_minutes=5))
    kwargs: dict[str, Any] = {
        "config": cfg,
        "provider": _RecordingProvider(),
        "owner": "acme",
        "repo": "race",
        "number": 5,
        "pr_url": "https://github.com/acme/race/pull/5",
        "head_sha": "abc12345",
        "result": _result(5),
        "bot_name": "mira-bot",
        "platform": "github",
    }
    with patch("mira.core.auto_merge.maybe_auto_merge", side_effect=fake_merge):
        older = asyncio.create_task(reactions.maybe_run_auto_merge(**kwargs))
        await asyncio.sleep(0)
        await reactions.maybe_run_auto_merge(**kwargs)
        release_old.set()
        await older
    assert "github:acme/race#5" not in reactions._ci_waits
    # Both evaluations ended without a wait, so no generation entry is kept around.
    assert "github:acme/race#5" not in reactions._ci_generation


@pytest.mark.asyncio
async def test_ci_wait_key_includes_the_forge(monkeypatch: pytest.MonkeyPatch) -> None:
    from mira.fork import reactions

    monkeypatch.setattr(reactions, "CI_POLL_SECONDS", 3600)
    pending = AutoMergeOutcome(eligible=False, reason="still in_progress", ci_pending=True)
    cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True, ci_wait_minutes=5))
    common: dict[str, Any] = {
        "config": cfg,
        "provider": _RecordingProvider(),
        "owner": "acme",
        "repo": "multi",
        "number": 6,
        "pr_url": "https://example.test/acme/multi/6",
        "head_sha": "abc12345",
        "result": _result(5),
        "bot_name": "mira-bot",
    }
    with patch("mira.core.auto_merge.maybe_auto_merge", AsyncMock(return_value=pending)):
        await reactions.maybe_run_auto_merge(platform="github", **common)
        github_wait = reactions._ci_waits["github:acme/multi#6"]
        await reactions.maybe_run_auto_merge(platform="gitlab", **common)
        await asyncio.sleep(0)
    assert not github_wait.cancelled()
    github_wait.cancel()
    with pytest.raises(asyncio.CancelledError):
        await github_wait


@pytest.mark.asyncio
async def test_disabled_auto_merge_keeps_no_generation_entry() -> None:
    from mira.fork import reactions

    await reactions.maybe_run_auto_merge(
        config=MiraConfig(auto_merge=AutoMergeConfig(enabled=False)),
        provider=_RecordingProvider(),
        owner="acme",
        repo="off",
        number=8,
        pr_url="https://github.com/acme/off/pull/8",
        head_sha="abc12345",
        result=_result(5),
        bot_name="mira-bot",
        platform="github",
    )
    assert "github:acme/off#8" not in reactions._ci_generation


@pytest.mark.asyncio
async def test_cancelled_evaluation_keeps_no_generation_entry() -> None:
    from mira.fork import reactions

    started = asyncio.Event()

    async def hang(**_kwargs: Any) -> AutoMergeOutcome:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    with patch("mira.core.auto_merge.maybe_auto_merge", side_effect=hang):
        task = asyncio.create_task(
            reactions.maybe_run_auto_merge(
                config=MiraConfig(auto_merge=AutoMergeConfig(enabled=True)),
                provider=_RecordingProvider(),
                owner="acme",
                repo="cancel",
                number=10,
                pr_url="https://github.com/acme/cancel/pull/10",
                head_sha="abc12345",
                result=_result(5),
                bot_name="mira-bot",
                platform="github",
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert "github:acme/cancel#10" not in reactions._ci_generation


class _FakeSettingsDB:
    def __init__(
        self,
        *,
        last_sha: str = "abc123",
        fail_last_sha: bool = False,
        fail_get_setting: bool = False,
        repo_private: bool | None = False,
    ) -> None:
        self.settings: dict[str, str] = {}
        self.last_sha = last_sha
        self.fail_last_sha = fail_last_sha
        self.fail_get_setting = fail_get_setting
        self.repo_private = repo_private
        self.last_sha_calls: list[tuple[str, str, int, str]] = []
        self.set_calls: int = 0

    def get_setting(self, key: str) -> str | None:
        if self.fail_get_setting:
            raise RuntimeError("db read failed")
        return self.settings.get(key)

    def set_setting(self, key: str, value: str) -> None:
        self.set_calls += 1
        self.settings[key] = value

    def get_last_reviewed_sha(
        self, owner: str, repo: str, pr_number: int, platform: str = "github"
    ) -> str:
        self.last_sha_calls.append((owner, repo, pr_number, platform))
        if self.fail_last_sha:
            raise RuntimeError("db unavailable")
        return self.last_sha

    def get_repo(self, owner: str, repo: str, platform: str = "github") -> Any:
        if self.repo_private is None:
            return None
        return MagicMock(private=self.repo_private)


class _DismissalProvider(_RecordingProvider):
    def __init__(self, *, head_sha: str = "abc123", unresolved: list[Any] | None = None) -> None:
        super().__init__()
        self.head_sha = head_sha
        self.unresolved = list(unresolved or [])
        self.resolved_ids: list[str] = []
        self.unresolved_bot_logins: list[str | None] = []

    async def get_unresolved_bot_threads(
        self, pr_info: PRInfo, bot_login: str | None = None
    ) -> list[Any]:
        self.unresolved_bot_logins.append(bot_login)
        return list(self.unresolved)

    async def get_pr_info(self, pr_url: str) -> PRInfo:
        return PRInfo(
            title="PR",
            description="",
            base_branch="main",
            head_branch="feat",
            url=pr_url,
            number=1,
            owner="acme",
            repo="app",
            head_sha=self.head_sha,
        )

    async def resolve_threads(self, pr_info: PRInfo, thread_ids: list[str]) -> int:
        self.resolved_ids.extend(thread_ids)
        return len(thread_ids)

    async def reply_to_review_comment(self, *args: Any, **kwargs: Any) -> None:
        return None


class TestThreadDismissalRecheck:
    @pytest.mark.asyncio
    async def test_records_thread_blocked_only_for_complete_finding_blocked_reviews(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.fork import reactions

        db = _FakeSettingsDB()
        monkeypatch.setattr(reactions, "_tb_db", lambda: db)
        cfg = MiraConfig(auto_merge=AutoMergeConfig(enabled=True))
        not_merged = AutoMergeOutcome(eligible=False, reason="confidence score 4/5")

        blocked = _result(4, comments=[_comment(Severity.WARNING)])
        with patch("mira.core.auto_merge.maybe_auto_merge", AsyncMock(return_value=not_merged)):
            await reactions.maybe_run_auto_merge(
                config=cfg,
                provider=_DismissalProvider(),
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                head_sha="abc123",
                result=blocked,
                bot_name="mira-bot",
                platform="github",
            )
        saved = reactions._load_thread_blocked()
        assert saved["github:acme/app#1"]["head_sha"] == "abc123"
        assert saved["github:acme/app#1"]["bot_name"] == "mira-bot"

        # Incomplete review (failed chunk) must NOT be saved (and drops prior entry).
        incomplete = _result(
            4,
            comments=[_comment(Severity.WARNING)],
            failed_chunks=[ChunkFailure(chunk_index=0)],
        )
        with patch("mira.core.auto_merge.maybe_auto_merge", AsyncMock(return_value=not_merged)):
            await reactions.maybe_run_auto_merge(
                config=cfg,
                provider=_DismissalProvider(),
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                head_sha="abc123",
                result=incomplete,
                bot_name="mira-bot",
                platform="github",
            )
        assert "github:acme/app#1" not in reactions._load_thread_blocked()

        # Clean 5/5 review blocked by something else (e.g. failed CI) must NOT be saved.
        with patch("mira.core.auto_merge.maybe_auto_merge", AsyncMock(return_value=not_merged)):
            await reactions.maybe_run_auto_merge(
                config=cfg,
                provider=_DismissalProvider(),
                owner="acme",
                repo="app",
                number=1,
                pr_url="https://github.com/acme/app/pull/1",
                head_sha="abc123",
                result=_result(5),
                bot_name="mira-bot",
                platform="github",
            )
        assert "github:acme/app#1" not in reactions._load_thread_blocked()

    @pytest.mark.asyncio
    async def test_recheck_triggers_automatic_review_using_saved_bot_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.fork import reactions

        db = _FakeSettingsDB(last_sha="abc123", repo_private=True)
        monkeypatch.setattr(reactions, "_tb_db", lambda: db)
        cfg = MiraConfig(
            review=ReviewConfig(pr_reactions=True),
            auto_merge=AutoMergeConfig(enabled=True, repos=["acme/app"]),
        )
        provider = _DismissalProvider(head_sha="abc123", unresolved=[])
        pr_info = await provider.get_pr_info("https://github.com/acme/app/pull/1")

        # Seed a thread-blocked review saved under "saved-reviewer-bot".
        blocked = _result(4, comments=[_comment(Severity.WARNING)])
        with patch(
            "mira.core.auto_merge.maybe_auto_merge",
            AsyncMock(return_value=AutoMergeOutcome(eligible=False, reason="4/5")),
        ):
            await reactions.maybe_run_auto_merge(
                config=cfg,
                provider=provider,
                owner="acme",
                repo="app",
                number=1,
                pr_url=pr_info.url,
                head_sha="abc123",
                result=blocked,
                bot_name="saved-reviewer-bot",
                platform="github",
            )

        run_review_mock = AsyncMock()
        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", run_review_mock),
        ):
            ran = await reactions.maybe_recheck_after_thread_dismissal(
                provider=provider,
                pr_info=pr_info,
                bot_name="caller-bot",
                platform="github",
            )

        assert ran is True
        assert db.last_sha_calls == [("acme", "app", 1, "github")]
        assert provider.unresolved_bot_logins == ["saved-reviewer-bot"]
        run_review_mock.assert_awaited_once()
        call_kwargs = run_review_mock.await_args.kwargs
        assert call_kwargs["bot_name"] == "saved-reviewer-bot"
        assert call_kwargs["head_sha"] == "abc123"
        assert call_kwargs["is_private"] is True
        assert call_kwargs["pr_url"] == pr_info.url
        assert "github:acme/app#1" not in reactions._load_thread_blocked()

    @pytest.mark.asyncio
    async def test_load_failure_aborts_writes_without_wiping_other_entries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.fork import reactions

        db = _FakeSettingsDB(last_sha="abc123")
        monkeypatch.setattr(reactions, "_tb_db", lambda: db)
        reactions._save_thread_blocked(
            "github:acme/other#9",
            {"head_sha": "other1", "bot_name": "mira-bot", "saved_at": 1e12},
        )
        writes_before = db.set_calls

        # Transient get_setting failure must NOT overwrite the store with only the new key.
        db.fail_get_setting = True
        reactions._save_thread_blocked(
            "github:acme/app#1",
            {"head_sha": "abc123", "bot_name": "mira-bot", "saved_at": 1e12},
        )
        assert reactions._drop_thread_blocked("github:acme/other#9") is False
        assert db.set_calls == writes_before

        db.fail_get_setting = False
        assert "github:acme/other#9" in reactions._load_thread_blocked()

    @pytest.mark.asyncio
    async def test_recheck_skips_when_threads_remain_sha_moved_or_db_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.fork import reactions

        db = _FakeSettingsDB(last_sha="abc123")
        monkeypatch.setattr(reactions, "_tb_db", lambda: db)
        reactions._save_thread_blocked(
            "github:acme/app#1",
            {
                "head_sha": "abc123",
                "bot_name": "mira-bot",
                "saved_at": 1e12,
            },
        )
        pr_info = PRInfo(
            title="PR",
            description="",
            base_branch="main",
            head_branch="feat",
            url="https://github.com/acme/app/pull/1",
            number=1,
            owner="acme",
            repo="app",
            head_sha="abc123",
        )

        # Still has an unresolved bot thread -> stays saved, skips re-check.
        provider_open = _DismissalProvider(head_sha="abc123", unresolved=[MagicMock()])
        with patch("mira.core.review_status.tracker.get_active", return_value=[]):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider_open, pr_info=pr_info, bot_name="mira-bot"
                )
                is False
            )
        assert "github:acme/app#1" in reactions._load_thread_blocked()

        # DB error on get_last_reviewed_sha -> fails closed and keeps saved entry.
        db.fail_last_sha = True
        provider_clean = _DismissalProvider(head_sha="abc123", unresolved=[])
        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as mock_rev,
        ):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider_clean, pr_info=pr_info, bot_name="mira-bot"
                )
                is False
            )
        mock_rev.assert_not_called()
        assert "github:acme/app#1" in reactions._load_thread_blocked()

        # Empty last_reviewed_sha -> fails closed and keeps saved entry.
        db.fail_last_sha = False
        db.last_sha = ""
        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", AsyncMock()) as mock_rev,
        ):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider_clean, pr_info=pr_info, bot_name="mira-bot"
                )
                is False
            )
        mock_rev.assert_not_called()
        assert "github:acme/app#1" in reactions._load_thread_blocked()

        # Head SHA moved -> drops stale entry and skips re-check.
        db.last_sha = "abc123"
        provider_moved = _DismissalProvider(head_sha="def456", unresolved=[])
        with patch("mira.core.review_status.tracker.get_active", return_value=[]):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider_moved, pr_info=pr_info, bot_name="mira-bot"
                )
                is False
            )
        assert "github:acme/app#1" not in reactions._load_thread_blocked()

    @pytest.mark.asyncio
    async def test_atomic_drop_prevents_concurrent_double_run_and_preserves_newer_sha(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.fork import reactions

        db = _FakeSettingsDB(last_sha="sha1")
        monkeypatch.setattr(reactions, "_tb_db", lambda: db)
        reactions._save_thread_blocked(
            "github:acme/app#1",
            {"head_sha": "sha1", "bot_name": "mira-bot", "saved_at": 1e12},
        )
        # Drop with wrong expected_sha must NOT remove sha1.
        assert reactions._drop_thread_blocked("github:acme/app#1", expected_sha="sha0") is False
        assert reactions._load_thread_blocked()["github:acme/app#1"]["head_sha"] == "sha1"

        # Two concurrent dismissals both pass network checks -> only one claims & runs review.
        gate = asyncio.Event()
        arrived = 0

        class _BarrierProvider(_DismissalProvider):
            async def get_pr_info(self, pr_url: str) -> PRInfo:
                nonlocal arrived
                arrived += 1
                if arrived == 2:
                    gate.set()
                await gate.wait()
                return await super().get_pr_info(pr_url)

        provider = _BarrierProvider(head_sha="sha1", unresolved=[])
        pr_info = PRInfo(
            title="PR",
            description="",
            base_branch="main",
            head_branch="feat",
            url="https://github.com/acme/app/pull/1",
            number=1,
            owner="acme",
            repo="app",
            head_sha="sha1",
        )
        run_review_mock = AsyncMock()
        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", run_review_mock),
        ):
            r1, r2 = await asyncio.gather(
                reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider, pr_info=pr_info, bot_name="mira-bot"
                ),
                reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider, pr_info=pr_info, bot_name="mira-bot"
                ),
            )
        assert sorted([r1, r2]) == [False, True]
        assert run_review_mock.await_count == 1

    @pytest.mark.asyncio
    async def test_recheck_retries_transient_error_and_busy_then_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.fork import reactions
        from mira.platforms.webhook_skips import SkipReason

        monkeypatch.setattr(reactions, "_RECHECK_RETRY_SECONDS", 0)
        db = _FakeSettingsDB(last_sha="sha1")
        monkeypatch.setattr(reactions, "_tb_db", lambda: db)
        reactions._save_thread_blocked(
            "github:acme/app#1",
            {"head_sha": "sha1", "bot_name": "mira-bot", "saved_at": 1e12},
        )
        provider = _DismissalProvider(head_sha="sha1", unresolved=[])
        pr_info = await provider.get_pr_info("https://github.com/acme/app/pull/1")

        attempts = 0

        async def _flaky_review(**kwargs: Any) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient")
            if attempts == 2:
                kwargs["on_skip"](SkipReason.BUSY)

        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", side_effect=_flaky_review),
        ):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider, pr_info=pr_info, bot_name="mira-bot"
                )
                is True
            )
        assert attempts == 3

        # If head SHA moves before retry, stop immediately and do NOT restore stale entry.
        reactions._save_thread_blocked(
            "github:acme/app#1",
            {"head_sha": "sha1", "bot_name": "mira-bot", "saved_at": 1e12},
        )
        retry_attempts = 0

        async def _fail_then_push(**_kwargs: Any) -> None:
            nonlocal retry_attempts
            retry_attempts += 1
            provider.head_sha = "sha2"
            raise RuntimeError("transient")

        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", side_effect=_fail_then_push),
        ):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider, pr_info=pr_info, bot_name="mira-bot"
                )
                is False
            )
        assert retry_attempts == 1
        assert "github:acme/app#1" not in reactions._load_thread_blocked()

        # Exhausted retries restore saved entry (without overwriting newer SHAs),
        # and missing repo lookup defaults is_private=False (fail-closed for public PRs).
        provider.head_sha = "sha1"
        db.repo_private = None
        reactions._save_thread_blocked(
            "github:acme/app#1",
            {"head_sha": "sha1", "bot_name": "mira-bot", "saved_at": 1e12},
        )
        seen_private: list[bool] = []

        async def _always_fail(**kwargs: Any) -> None:
            seen_private.append(kwargs["is_private"])
            raise RuntimeError("still failing")

        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch("mira.platforms.handlers.run_pr_review", side_effect=_always_fail),
        ):
            assert (
                await reactions.maybe_recheck_after_thread_dismissal(
                    provider=provider, pr_info=pr_info, bot_name="mira-bot"
                )
                is False
            )
        assert seen_private == [False, False, False]
        assert reactions._load_thread_blocked()["github:acme/app#1"]["head_sha"] == "sha1"

        # Cancellation during retry get_pr_info restores saved entry and re-raises.
        pr_info_calls = 0

        class _CancelOnRetryProvider(_DismissalProvider):
            async def get_pr_info(self, pr_url: str) -> PRInfo:
                nonlocal pr_info_calls
                pr_info_calls += 1
                if pr_info_calls >= 2:
                    raise asyncio.CancelledError()
                return await super().get_pr_info(pr_url)

        cancel_provider = _CancelOnRetryProvider(head_sha="sha1", unresolved=[])
        with (
            patch("mira.core.review_status.tracker.get_active", return_value=[]),
            patch(
                "mira.platforms.handlers.run_pr_review",
                AsyncMock(side_effect=RuntimeError("transient")),
            ),
            pytest.raises(asyncio.CancelledError),
        ):
            await reactions.maybe_recheck_after_thread_dismissal(
                provider=cancel_provider, pr_info=pr_info, bot_name="mira-bot"
            )
        assert reactions._load_thread_blocked()["github:acme/app#1"]["head_sha"] == "sha1"

    @pytest.mark.asyncio
    async def test_disagreement_reply_and_reject_trigger_recheck(self) -> None:
        import json

        from mira.platforms.github.webhook import handle_thread_reject
        from mira.platforms.handlers import run_thread_reply

        provider = _DismissalProvider(head_sha="abc123", unresolved=[])
        pr_info = await provider.get_pr_info("https://github.com/acme/app/pull/1")
        cfg = MiraConfig()

        # 1) Disagreement reply in run_thread_reply resolves thread -> triggers re-check.
        fake_llm = MagicMock()
        fake_llm.complete_with_tools = AsyncMock(
            return_value=json.dumps(
                {"intent": "disagreement", "reply": "Fair point, resolving this thread."}
            )
        )
        with (
            patch("mira.platforms.handlers.load_config", return_value=cfg),
            patch(
                "mira.platforms.handlers.create_stage_llm",
                AsyncMock(return_value=fake_llm),
            ),
            patch("mira.platforms.handlers.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.handlers._open_store", return_value=MagicMock()),
            patch(
                "mira.platforms.handlers.maybe_recheck_after_thread_dismissal", AsyncMock()
            ) as mock_recheck,
        ):
            await run_thread_reply(
                provider=provider,
                pr_info=pr_info,
                human_reply="board-view.ts calls this helper.",
                comment_id=99,
                original_suggestion="Unused helper",
                thread_id="PRRT_1",
                comment_path="src/geometry.ts",
                comment_line=10,
                actor="lucie",
                bot_name="mira-bot",
                platform="github",
                user_id=42,
            )
        assert provider.resolved_ids == ["PRRT_1"]
        mock_recheck.assert_awaited_once()

        # 2) @bot reject in handle_thread_reject resolves thread -> triggers re-check.
        provider.resolved_ids.clear()
        app_auth = MagicMock()
        app_auth.get_bot_identity = AsyncMock(return_value="mira-bot")
        app_auth.get_installation_token = AsyncMock(return_value="tok")
        payload = {
            "comment": {
                "id": 100,
                "node_id": "PRRC_1",
                "in_reply_to_id": 50,
                "body": "@mira-bot reject false positive",
                "path": "src/geometry.ts",
                "user": {"login": "lucie", "id": 42},
            },
            "pull_request": {
                "number": 1,
                "title": "PR",
                "state": "open",
                "html_url": "https://github.com/acme/app/pull/1",
                "base": {"ref": "main"},
                "head": {"ref": "feat", "sha": "abc123"},
            },
            "repository": {
                "owner": {"login": "acme"},
                "name": "app",
            },
            "installation": {"id": 123},
        }
        with (
            patch("mira.platforms.github.webhook.create_provider", return_value=provider),
            patch("mira.platforms.github.webhook.load_config", return_value=cfg),
            patch("mira.platforms.github.webhook.is_command_allowed", AsyncMock(return_value=True)),
            patch("mira.platforms.github.webhook._record_human_reply"),
            patch("mira.platforms.github.webhook._open_store", return_value=MagicMock()),
            patch.object(
                provider, "get_thread_id_for_comment", AsyncMock(return_value="PRRT_2"), create=True
            ),
            patch(
                "mira.fork.reactions.maybe_recheck_after_thread_dismissal", AsyncMock()
            ) as mock_reject_recheck,
        ):
            await handle_thread_reject(payload, app_auth, "mira-bot")
        assert provider.resolved_ids == ["PRRT_2"]
        mock_reject_recheck.assert_awaited_once()
