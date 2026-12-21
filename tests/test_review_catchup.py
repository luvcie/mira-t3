"""Tests for event-driven missed-PR catch-up (failed delivery replay + pending queue)."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from mira.config import LLMConfig, MiraConfig, ReviewConfig
from mira.fork import review_catchup as rc
from mira.llm.t3code.client import T3CodeMcpError
from mira.platforms.handlers import run_pr_review


class _FakeDB:
    def __init__(self, last_shas: dict[tuple[str, str, str, int], str] | None = None) -> None:
        self.settings: dict[str, str] = {}
        self.last_shas = dict(last_shas or {})

    def get_setting(self, key: str) -> str | None:
        return self.settings.get(key)

    def set_setting(self, key: str, value: str) -> None:
        self.settings[key] = value

    def get_last_reviewed_sha(self, platform: str, owner: str, repo: str, number: int) -> str:
        return self.last_shas.get((platform, owner, repo, number), "")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")


def test_select_failed_deliveries_filters_and_orders_chronologically() -> None:
    now = 1_750_000_000.0
    deliveries = [
        # Already recovered on redelivery -> skip
        {
            "id": 10,
            "guid": "g-recovered",
            "delivered_at": _iso(now - 600),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        {
            "id": 11,
            "guid": "g-recovered",
            "delivered_at": _iso(now - 300),
            "status_code": 200,
            "event": "pull_request",
            "action": "opened",
        },
        # Hit max_attempts (3) -> skip
        {
            "id": 20,
            "guid": "g-exhausted",
            "delivered_at": _iso(now - 500),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        {
            "id": 21,
            "guid": "g-exhausted",
            "delivered_at": _iso(now - 400),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        {
            "id": 22,
            "guid": "g-exhausted",
            "delivered_at": _iso(now - 300),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        # 401 client error -> skip
        {
            "id": 30,
            "guid": "g-unauth",
            "delivered_at": _iso(now - 200),
            "status_code": 401,
            "event": "pull_request",
            "action": "opened",
        },
        # Noisy ignored event -> skip
        {
            "id": 40,
            "guid": "g-check",
            "delivered_at": _iso(now - 200),
            "status_code": 502,
            "event": "check_run",
            "action": "completed",
        },
        # Ignored PR action -> skip
        {
            "id": 41,
            "guid": "g-label",
            "delivered_at": _iso(now - 200),
            "status_code": 502,
            "event": "pull_request",
            "action": "labeled",
        },
        # Too old (> 72h) -> skip
        {
            "id": 50,
            "guid": "g-old",
            "delivered_at": _iso(now - 80 * 3600),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        # Recently redelivered within cooldown -> skip
        {
            "id": 60,
            "guid": "g-cooldown",
            "delivered_at": _iso(now - 100),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        # Two valid failed deliveries (newer listed first, as GitHub returns)
        {
            "id": 72,
            "guid": "g-sync",
            "delivered_at": _iso(now - 60),
            "status_code": 0,
            "event": "pull_request",
            "action": "synchronize",
        },
        {
            "id": 71,
            "guid": "g-open",
            "delivered_at": _iso(now - 120),
            "status_code": 502,
            "event": "pull_request",
            "action": "opened",
        },
        {
            "id": 73,
            "guid": "g-comment",
            "delivered_at": _iso(now - 30),
            "status_code": 504,
            "event": "issue_comment",
            "action": "created",
        },
    ]

    picked = rc.select_failed_deliveries(
        deliveries,
        now=now,
        recent_redeliveries={"g-cooldown": now - 60},
    )
    assert [d["id"] for d in picked] == [71, 72, 73]


@pytest.mark.asyncio
async def test_replay_failed_github_deliveries_replays_once_with_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = _FakeDB()
    monkeypatch.setattr(rc, "_db", lambda: db)
    monkeypatch.setenv("MIRA_GITHUB_API_URL", "https://ghe.example.test/api/v3")

    now = time.time()
    posted: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["Authorization"] == "Bearer fake-jwt"
        if req.method == "GET" and req.url.path.endswith("/app/hook/deliveries"):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 501,
                        "guid": "guid-501",
                        "delivered_at": _iso(now - 120),
                        "status_code": 502,
                        "event": "pull_request",
                        "action": "opened",
                    }
                ],
            )
        if req.method == "POST" and req.url.path.endswith("/app/hook/deliveries/501/attempts"):
            posted.append(str(req.url))
            return httpx.Response(202)
        return httpx.Response(404)

    app_auth = MagicMock()
    app_auth._generate_jwt.return_value = "fake-jwt"

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first = await rc.replay_failed_github_deliveries(
            app_auth, client=client, now=now, spacing_seconds=0
        )
        second = await rc.replay_failed_github_deliveries(
            app_auth, client=client, now=now + 30, spacing_seconds=0
        )

    assert first == 1
    assert second == 0
    assert posted == ["https://ghe.example.test/api/v3/app/hook/deliveries/501/attempts"]


@pytest.mark.asyncio
async def test_replay_skips_merged_already_reviewed_and_superseded_pr_deliveries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = _FakeDB(last_shas={("github", "luvcie", "mira-t3", 18): "sha-18-done"})
    monkeypatch.setattr(rc, "_db", lambda: db)

    now = time.time()
    posted: list[int] = []

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if req.method == "GET" and path == "/app/hook/deliveries":
            return httpx.Response(
                200,
                json=[
                    # PR #17: already closed/merged -> skip
                    {
                        "id": 601,
                        "guid": "g-17",
                        "delivered_at": _iso(now - 300),
                        "status_code": 502,
                        "event": "pull_request",
                        "action": "opened",
                    },
                    # PR #18: open, but already reviewed at sha-18-done -> skip
                    {
                        "id": 602,
                        "guid": "g-18",
                        "delivered_at": _iso(now - 240),
                        "status_code": 502,
                        "event": "pull_request",
                        "action": "opened",
                    },
                    # PR #19: open & unreviewed, two failed deliveries -> only newest (604) replayed
                    {
                        "id": 603,
                        "guid": "g-19-a",
                        "delivered_at": _iso(now - 180),
                        "status_code": 502,
                        "event": "pull_request",
                        "action": "opened",
                    },
                    {
                        "id": 604,
                        "guid": "g-19-b",
                        "delivered_at": _iso(now - 60),
                        "status_code": 502,
                        "event": "pull_request",
                        "action": "synchronize",
                    },
                ],
            )
        if req.method == "GET" and path.startswith("/app/hook/deliveries/"):
            did = int(path.rsplit("/", 1)[-1])
            pr_map = {
                601: (17, "sha-17"),
                602: (18, "sha-18-done"),
                603: (19, "sha-19-old"),
                604: (19, "sha-19-new"),
            }
            num, sha = pr_map[did]
            return httpx.Response(
                200,
                json={
                    "request": {
                        "payload": {
                            "installation": {"id": 42},
                            "repository": {"name": "mira-t3", "owner": {"login": "luvcie"}},
                            "pull_request": {"number": num, "head": {"sha": sha}},
                        }
                    }
                },
            )
        if req.method == "GET" and path == "/repos/luvcie/mira-t3/pulls/17":
            return httpx.Response(
                200, json={"state": "closed", "draft": False, "head": {"sha": "sha-17"}}
            )
        if req.method == "GET" and path == "/repos/luvcie/mira-t3/pulls/19":
            return httpx.Response(
                200, json={"state": "open", "draft": False, "head": {"sha": "sha-19-new"}}
            )
        if req.method == "POST" and path.endswith("/attempts"):
            did = int(path.split("/")[-2])
            posted.append(did)
            return httpx.Response(202)
        return httpx.Response(404)

    app_auth = MagicMock()
    app_auth._generate_jwt.return_value = "fake-jwt"
    app_auth.get_installation_token = AsyncMock(return_value="tok")

    cfg = MiraConfig(review=ReviewConfig(review_drafts=False))
    with patch("mira.config.load_config", return_value=cfg):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            count = await rc.replay_failed_github_deliveries(
                app_auth, client=client, now=now, spacing_seconds=0
            )

    assert count == 1
    assert posted == [604]


def test_pending_review_enqueue_and_sha_guarded_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _FakeDB()
    monkeypatch.setattr(rc, "_db", lambda: db)

    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=17,
        pr_url="https://github.com/luvcie/mira-t3/pull/17",
        head_sha="sha-1",
    )
    key = rc.pending_key("github", "luvcie", "mira-t3", 17)
    rc._increment_pending_attempt(key, expected_sha="sha-1")
    assert rc.load_pending_reviews()[key]["attempts"] == 1

    # Newer push updates SHA and resets attempts.
    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=17,
        pr_url="https://github.com/luvcie/mira-t3/pull/17",
        head_sha="sha-2",
    )
    assert rc.load_pending_reviews()[key]["head_sha"] == "sha-2"
    assert rc.load_pending_reviews()[key]["attempts"] == 0

    # Stale completion for sha-1 must not clear sha-2.
    rc.clear_pending_review("github", "luvcie", "mira-t3", 17, head_sha="sha-1")
    assert key in rc.load_pending_reviews()

    # Matching sha-2 clears it.
    rc.clear_pending_review("github", "luvcie", "mira-t3", 17, head_sha="sha-2")
    assert rc.load_pending_reviews() == {}


@pytest.mark.asyncio
async def test_drain_pending_reviews_resumes_open_and_drops_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = time.time()
    db = _FakeDB(last_shas={("github", "luvcie", "mira-t3", 2): "sha-already-done"})
    monkeypatch.setattr(rc, "_db", lambda: db)
    monkeypatch.setattr(rc, "should_defer_review_for_offline_t3", AsyncMock(return_value=False))

    # PR #1: open, unreviewed -> should resume (and follows rename old-repo -> new-repo)
    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="old-repo",
        number=1,
        pr_url="https://github.com/luvcie/old-repo/pull/1",
        head_sha="sha-1",
        installation_id=42,
        now=now,
    )
    # PR #2: already reviewed at cur_sha -> drop
    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=2,
        pr_url="https://github.com/luvcie/mira-t3/pull/2",
        head_sha="sha-already-done",
        installation_id=42,
        now=now,
    )
    # PR #3: closed -> drop
    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=3,
        pr_url="https://github.com/luvcie/mira-t3/pull/3",
        head_sha="sha-3",
        installation_id=42,
        now=now,
    )
    # PR #4: draft -> drop
    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=4,
        pr_url="https://github.com/luvcie/mira-t3/pull/4",
        head_sha="sha-4",
        installation_id=42,
        now=now,
    )
    # PR #5: paused label -> drop
    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=5,
        pr_url="https://github.com/luvcie/mira-t3/pull/5",
        head_sha="sha-5",
        installation_id=42,
        now=now,
    )

    def gh_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/repos/luvcie/old-repo/pulls/1":
            return httpx.Response(
                200,
                json={
                    "state": "open",
                    "draft": False,
                    "title": "PR 1",
                    "body": "",
                    "html_url": "https://github.com/luvcie/new-repo/pull/1",
                    "labels": [],
                    "head": {"sha": "sha-1-new", "ref": "feat/one"},
                    "base": {
                        "repo": {"name": "new-repo", "owner": {"login": "luvcie"}, "private": True}
                    },
                },
            )
        if path == "/repos/luvcie/mira-t3/pulls/2":
            return httpx.Response(
                200,
                json={
                    "state": "open",
                    "draft": False,
                    "labels": [],
                    "head": {"sha": "sha-already-done", "ref": "b2"},
                    "base": {"repo": {"name": "mira-t3", "owner": {"login": "luvcie"}}},
                },
            )
        if path == "/repos/luvcie/mira-t3/pulls/3":
            return httpx.Response(200, json={"state": "closed", "head": {"sha": "sha-3"}})
        if path == "/repos/luvcie/mira-t3/pulls/4":
            return httpx.Response(
                200, json={"state": "open", "draft": True, "head": {"sha": "sha-4"}}
            )
        if path == "/repos/luvcie/mira-t3/pulls/5":
            return httpx.Response(
                200,
                json={
                    "state": "open",
                    "draft": False,
                    "labels": [{"name": "mira-paused"}],
                    "head": {"sha": "sha-5"},
                },
            )
        return httpx.Response(404)

    app_auth = MagicMock()
    app_auth.get_installation_token = AsyncMock(return_value="tok")
    app_auth.get_bot_identity = AsyncMock(return_value="lucyfactory-reviewer")

    reviewed: list[tuple[str, str, int, str]] = []

    async def fake_run_pr_review(provider, owner, repo, number, pr_url, *args, **kwargs):
        reviewed.append((owner, repo, number, kwargs.get("head_sha", "")))
        rc.clear_pending_review("github", owner, repo, number, head_sha=kwargs.get("head_sha", ""))

    cfg = MiraConfig(review=ReviewConfig(review_drafts=False))
    with (
        patch("mira.config.load_config", return_value=cfg),
        patch("mira.platforms.handlers.run_pr_review", side_effect=fake_run_pr_review),
        patch("mira.providers.create_provider", return_value=MagicMock()),
        patch("mira.core.review_status.tracker.get_active", return_value=[]),
    ):
        async with httpx.AsyncClient(transport=httpx.MockTransport(gh_handler)) as client:
            count = await rc.drain_pending_reviews(app_auth, client=client, now=now)

    assert count == 1
    assert reviewed == [("luvcie", "new-repo", 1, "sha-1-new")]
    assert rc.load_pending_reviews() == {}


@pytest.mark.asyncio
async def test_run_pr_review_defers_when_t3_offline_and_preserves_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = _FakeDB()
    monkeypatch.setattr(rc, "_db", lambda: db)

    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=99,
        pr_url="https://github.com/luvcie/mira-t3/pull/99",
        head_sha="sha-99",
    )
    notified: list[str] = []
    cfg = MiraConfig(llm=LLMConfig(provider="t3code", model="antigravity::gemini-4-neon"))

    with (
        patch("mira.platforms.handlers.load_config", return_value=cfg),
        patch(
            "mira.platforms.handlers.should_defer_review_for_offline_t3",
            AsyncMock(return_value=True),
        ),
        patch("mira.platforms.handlers.notify_pending_work", side_effect=notified.append),
        patch("mira.platforms.handlers.ReviewEngine") as engine_cls,
    ):
        await run_pr_review(
            MagicMock(),
            "luvcie",
            "mira-t3",
            99,
            "https://github.com/luvcie/mira-t3/pull/99",
            False,
            "mira-bot",
            head_sha="sha-99",
            head_branch="feat/test",
        )

    engine_cls.assert_not_called()
    assert notified == ["t3_offline"]
    assert rc.pending_key("github", "luvcie", "mira-t3", 99) in rc.load_pending_reviews()


def test_is_t3_unreachable_error_unwraps_cause_chain() -> None:
    inner = T3CodeMcpError("Cannot reach T3 Code", error_code="unreachable", retriable=True)
    outer = RuntimeError("review failed")
    outer.__cause__ = inner
    assert rc.is_t3_unreachable_error(outer) is True
    assert rc.is_t3_unreachable_error(ValueError("unrelated")) is False


@pytest.mark.asyncio
async def test_is_t3_reachable_tcp_check() -> None:
    server = await asyncio.start_server(lambda _r, w: w.close(), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        assert await rc.is_t3_reachable(f"http://127.0.0.1:{port}/mcp") is True
    finally:
        server.close()
        await server.wait_closed()
    assert await rc.is_t3_reachable(f"http://127.0.0.1:{port}/mcp", timeout=0.5) is False


@pytest.mark.asyncio
async def test_sleep_jump_watcher_triggers_only_on_wall_clock_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulated wall clock: tick 1 is normal (+30s), tick 2 jumped (+300s = wake from sleep).
    times = iter([1000.0, 1030.0, 1330.0])
    wakes: list[str] = []

    def fake_time() -> float:
        return next(times)

    async def fake_sleep(_secs: float) -> None:
        if len(wakes) >= 1:
            raise asyncio.CancelledError

    monkeypatch.setattr(rc.time, "time", fake_time)
    monkeypatch.setattr(rc.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(rc, "notify_pending_work", lambda reason="": wakes.append(reason))

    with pytest.raises(asyncio.CancelledError):
        await rc._sleep_jump_watcher(check_interval=30.0, jump_threshold=60.0)

    assert wakes == ["wake"]


@pytest.mark.asyncio
async def test_drain_clears_non_renamed_pr_whose_head_sha_advanced_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = time.time()
    db = _FakeDB()
    monkeypatch.setattr(rc, "_db", lambda: db)
    monkeypatch.setattr(rc, "should_defer_review_for_offline_t3", AsyncMock(return_value=False))

    rc.enqueue_pending_review(
        platform="github",
        owner="luvcie",
        repo="mira-t3",
        number=42,
        pr_url="https://github.com/luvcie/mira-t3/pull/42",
        head_sha="sha-old",
        installation_id=42,
        now=now,
    )

    def gh_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/repos/luvcie/mira-t3/pulls/42":
            return httpx.Response(
                200,
                json={
                    "state": "open",
                    "draft": False,
                    "title": "PR 42",
                    "body": "",
                    "html_url": "https://github.com/luvcie/mira-t3/pull/42",
                    "labels": [],
                    "head": {"sha": "sha-new", "ref": "feat/advanced"},
                    "base": {"repo": {"name": "mira-t3", "owner": {"login": "luvcie"}}},
                },
            )
        return httpx.Response(404)

    app_auth = MagicMock()
    app_auth.get_installation_token = AsyncMock(return_value="tok")
    app_auth.get_bot_identity = AsyncMock(return_value="lucyfactory-reviewer")

    async def fake_run_pr_review(provider, owner, repo, number, pr_url, *args, **kwargs):
        rc.clear_pending_review("github", owner, repo, number, head_sha=kwargs.get("head_sha", ""))

    cfg = MiraConfig(review=ReviewConfig(review_drafts=False))
    with (
        patch("mira.config.load_config", return_value=cfg),
        patch("mira.platforms.handlers.run_pr_review", side_effect=fake_run_pr_review),
        patch("mira.providers.create_provider", return_value=MagicMock()),
        patch("mira.core.review_status.tracker.get_active", return_value=[]),
    ):
        async with httpx.AsyncClient(transport=httpx.MockTransport(gh_handler)) as client:
            count = await rc.drain_pending_reviews(app_auth, client=client, now=now)

    assert count == 1
    assert rc.load_pending_reviews() == {}


@pytest.mark.asyncio
async def test_run_pr_review_enqueues_untracked_github_pr_and_never_defers_non_github(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = _FakeDB()
    monkeypatch.setattr(rc, "_db", lambda: db)
    notified: list[str] = []
    cfg = MiraConfig(llm=LLMConfig(provider="t3code", model="antigravity::gemini-4-neon"))

    # Untracked GitHub review (e.g. triggered via @bot review) must be enqueued before deferring.
    with (
        patch("mira.platforms.handlers.load_config", return_value=cfg),
        patch(
            "mira.platforms.handlers.should_defer_review_for_offline_t3",
            AsyncMock(return_value=True),
        ),
        patch("mira.platforms.handlers.notify_pending_work", side_effect=notified.append),
        patch("mira.platforms.handlers.ReviewEngine") as engine_cls,
    ):
        await run_pr_review(
            MagicMock(),
            "luvcie",
            "mira-t3",
            101,
            "https://github.com/luvcie/mira-t3/pull/101",
            False,
            "mira-bot",
            platform="github",
            head_sha="sha-101",
            head_branch="feat/cmd",
        )

    engine_cls.assert_not_called()
    assert notified == ["t3_offline"]
    assert rc.pending_key("github", "luvcie", "mira-t3", 101) in rc.load_pending_reviews()

    # Non-GitHub platform (e.g. GitLab) must NOT be silently dropped by GitHub-only deferral.
    with (
        patch("mira.platforms.handlers.load_config", return_value=cfg),
        patch(
            "mira.platforms.handlers.should_defer_review_for_offline_t3",
            AsyncMock(return_value=True),
        ),
        patch("mira.platforms.handlers.review_tracker.try_start", return_value=False) as try_start,
    ):
        await run_pr_review(
            MagicMock(),
            "luvcie",
            "gl-repo",
            7,
            "https://gitlab.com/luvcie/gl-repo/-/merge_requests/7",
            False,
            "mira-bot",
            platform="gitlab",
            head_sha="sha-gl",
            head_branch="feat/gl",
        )

    try_start.assert_called_once()
