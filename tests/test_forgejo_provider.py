"""Tests for the Forgejo provider API (permissions and check runs).

Forgejo has no Checks API; check runs are adapted onto commit statuses.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import pytest

from mira.exceptions import ConfigError, ProviderError
from mira.models import PRInfo
from mira.platforms import profiles
from mira.providers.forgejo import ForgejoProvider


class _FakeResp:
    def __init__(self, status=200, json_data=None):
        self.status_code = status
        self._json = json_data
        self.text = ""

    def json(self):
        return self._json


class _FakeClient:
    def __init__(self, handler):
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def request(self, method, url, **kw):
        return self._handler(method, url, **kw)


def _patch(handler):
    return patch("mira.providers.forgejo.httpx.AsyncClient", lambda *a, **k: _FakeClient(handler))


def _compare_pr(subpath="") -> PRInfo:
    return PRInfo(
        title="Example",
        description="",
        base_branch="main",
        head_branch="feature",
        url=f"https://git.acme.test{subpath}/alice/private-repo/pulls/1",
        number=1,
        owner="alice",
        repo="private-repo",
        platform="forgejo",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("subpath", ["", "/forgejo"])
async def test_compare_diff_sends_token_to_configured_instance(monkeypatch, subpath):
    monkeypatch.setenv("MIRA_FORGEJO_API_URL", f"https://git.acme.test{subpath}/api/v1/")
    monkeypatch.delenv("MIRA_FORGEJO_BASE_URL", raising=False)
    monkeypatch.delenv("MIRA_PLATFORMS_JSON_PATH", raising=False)
    profiles._load.cache_clear()
    requests = []

    def handler(method, url, **kw):
        requests.append((method, url, kw["headers"]))
        response = _FakeResp()
        response.text = "diff --git a/file b/file"
        return response

    pr = _compare_pr(subpath)
    try:
        with _patch(handler):
            diff = await ForgejoProvider("dummy-token").get_compare_diff(pr, "base", "head")
        assert diff == "diff --git a/file b/file"
        assert requests == [
            (
                "GET",
                f"https://git.acme.test{subpath}/alice/private-repo/compare/base...head.diff",
                {"Authorization": "token dummy-token", "Accept": "text/plain"},
            )
        ]
    finally:
        profiles._load.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 500])
async def test_compare_diff_raises_on_http_failure(status):
    def handler(method, url, **kw):
        return _FakeResp(status=status)

    with _patch(handler), pytest.raises(ProviderError, match=str(status)):
        await ForgejoProvider("tok").get_compare_diff(_compare_pr(), "base", "head")


@pytest.mark.asyncio
async def test_compare_diff_preserves_empty_success():
    with _patch(lambda *a, **kw: _FakeResp(status=200)):
        assert await ForgejoProvider("tok").get_compare_diff(_compare_pr(), "base", "head") == ""


@pytest.mark.asyncio
async def test_compare_diff_skips_identical_shas():
    with _patch(lambda *a, **kw: pytest.fail("unexpected compare request")):
        assert await ForgejoProvider("tok").get_compare_diff(_compare_pr(), "head", "head") == ""


class TestGetRepoPermission:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("raw", "normalized"),
        [
            ("admin", "write"),
            ("owner", "write"),
            ("write", "write"),
            ("read", "read"),
            ("none", "none"),
        ],
    )
    async def test_normalizes_permission_levels(self, raw, normalized):
        def handler(method, url, **kw):
            assert "/collaborators/alice/permission" in url
            return _FakeResp(json_data={"permission": raw})

        with _patch(handler):
            permission = await ForgejoProvider("tok").get_repo_permission(
                "acme", "widgets", "alice"
            )
        assert permission == normalized

    @pytest.mark.asyncio
    async def test_missing_collaborator_is_none(self):
        def handler(method, url, **kw):
            return _FakeResp(status=404, json_data={})

        with _patch(handler):
            permission = await ForgejoProvider("tok").get_repo_permission(
                "acme", "widgets", "alice"
            )
        assert permission == "none"

    @pytest.mark.asyncio
    async def test_unknown_permission_is_none(self):
        def handler(method, url, **kw):
            return _FakeResp(json_data={"permission": "mystery"})

        with _patch(handler):
            permission = await ForgejoProvider("tok").get_repo_permission(
                "acme", "widgets", "alice"
            )
        assert permission is None

    @pytest.mark.asyncio
    async def test_forbidden_lookup_explains_admin_requirement(self):
        def handler(method, url, **kw):
            return _FakeResp(status=403)

        with _patch(handler), pytest.raises(ProviderError, match="repository admin/owner"):
            await ForgejoProvider("tok").get_repo_permission("acme", "widgets", "alice")


class TestCheckRuns:
    """Forgejo has no Checks API: the provider adapts the check lifecycle onto
    commit statuses (same context per SHA → the status is replaced in place)."""

    def _pr_info(self, head_sha: str = "deadbeef") -> PRInfo:
        return PRInfo(
            title="t",
            description="d",
            base_branch="main",
            head_branch="h",
            url="https://codeberg.example.org/o/r/pulls/1",
            number=1,
            owner="o",
            repo="r",
            head_sha=head_sha,
        )

    @pytest.mark.asyncio
    async def test_start_posts_pending_status(self):
        provider = ForgejoProvider("tok")
        pr_info = self._pr_info()
        captured = {}

        def handler(method, url, **kw):
            captured["method"] = method
            captured["url"] = url
            captured["json"] = kw.get("json")
            return _FakeResp(status=201, json_data={})

        with _patch(handler):
            run_id = await provider.start_check_run(
                pr_info,
                title="Code Review In Progress",
                summary="Mira is analyzing your code changes…",
                details_url=pr_info.url,
            )
        assert run_id == 0  # posted sentinel
        assert captured["method"] == "POST"
        assert captured["url"].endswith("/repos/o/r/statuses/deadbeef")
        assert captured["json"] == {
            "state": "pending",
            "context": "Mira",
            "description": "Mira is analyzing your code changes…",
            "target_url": "https://codeberg.example.org/o/r/pulls/1",
        }

    @pytest.mark.asyncio
    async def test_finish_posts_terminal_status(self):
        provider = ForgejoProvider("tok")
        pr_info = self._pr_info()
        captured = {}

        def handler(method, url, **kw):
            captured["url"] = url
            captured["json"] = kw.get("json")
            return _FakeResp(status=201, json_data={})

        with _patch(handler):
            await provider.finish_check_run(
                pr_info,
                0,
                "success",
                title="Code Review Complete",
                summary="Review finished successfully.",
            )
        assert captured["url"].endswith("/repos/o/r/statuses/deadbeef")
        assert captured["json"]["state"] == "success"
        assert captured["json"]["context"] == "Mira"

    @pytest.mark.asyncio
    async def test_finish_failure_and_neutral_states(self):
        provider = ForgejoProvider("tok")
        pr_info = self._pr_info()
        seen: list[dict] = []

        def handler(method, url, **kw):
            seen.append(kw.get("json") or {})
            return _FakeResp(status=201, json_data={})

        with _patch(handler):
            await provider.finish_check_run(pr_info, 0, "failure", summary="It failed")
            await provider.finish_check_run(pr_info, 0, "neutral", summary="Warnings")
        # Forgejo statuses have no neutral state: neutral renders as success.
        assert [j["state"] for j in seen] == ["failure", "success"]
        assert all(j["context"] == "Mira" for j in seen)
        assert seen[0]["description"] == "It failed"

    @pytest.mark.asyncio
    async def test_finish_without_run_id_does_nothing(self):
        provider = ForgejoProvider("tok")
        called = []

        def handler(method, url, **kw):
            called.append(url)
            return _FakeResp(status=201, json_data={})

        with _patch(handler):
            await provider.finish_check_run(self._pr_info(), None, "success")
        assert called == []

    @pytest.mark.asyncio
    async def test_forbidden_start_raises_provider_error(self):
        provider = ForgejoProvider("tok")

        def handler(method, url, **kw):
            return _FakeResp(status=403)

        with _patch(handler), pytest.raises(ProviderError, match="403"):
            await provider.start_check_run(self._pr_info())

    @pytest.mark.asyncio
    async def test_no_head_sha_performs_no_request(self):
        provider = ForgejoProvider("tok")
        called = []

        def handler(method, url, **kw):
            called.append(url)
            return _FakeResp(status=201, json_data={})

        with _patch(handler):
            assert await provider.start_check_run(self._pr_info(head_sha="")) is None
            assert called == []


class TestForgejoURLs:
    @pytest.fixture(autouse=True)
    def isolate_profiles(self, monkeypatch):
        monkeypatch.delenv("MIRA_FORGEJO_API_URL", raising=False)
        monkeypatch.delenv("MIRA_FORGEJO_BASE_URL", raising=False)
        monkeypatch.delenv("MIRA_PLATFORMS_JSON_PATH", raising=False)
        profiles._load.cache_clear()
        yield
        profiles._load.cache_clear()

    def test_default_web_base(self):
        assert ForgejoProvider("dummy-token")._base == "https://codeberg.org"

    @pytest.mark.parametrize(
        ("api_url", "base_url"),
        [
            ("https://git.acme.test/api/v1", "https://git.acme.test"),
            ("https://git.acme.test/api/v1/", "https://git.acme.test"),
            ("https://git.acme.test/forgejo/api/v1/", "https://git.acme.test/forgejo"),
            ("http://localhost:3000/git/api/v1", "http://localhost:3000/git"),
        ],
    )
    def test_infers_web_base(self, monkeypatch, api_url, base_url):
        monkeypatch.setenv("MIRA_FORGEJO_API_URL", api_url)
        assert ForgejoProvider("dummy-token")._base == base_url

    @pytest.mark.parametrize(
        "api_url",
        [
            "https://git.acme.test/custom-api",
            "https://git.acme.test/api/v10",
            "https://[invalid/api/v1",
        ],
    )
    def test_cannot_infer_raises_config_error(self, monkeypatch, api_url):
        monkeypatch.setenv("MIRA_FORGEJO_API_URL", api_url)
        with pytest.raises(ConfigError, match="Cannot infer MIRA_FORGEJO_BASE_URL"):
            ForgejoProvider("dummy-token")

    @pytest.mark.parametrize(
        "api_url", ["https://git.acme.test/api/v1", "https://api.acme.test/custom"]
    )
    def test_explicit_base_takes_precedence(self, monkeypatch, api_url):
        monkeypatch.setenv("MIRA_FORGEJO_API_URL", api_url)
        monkeypatch.setenv("MIRA_FORGEJO_BASE_URL", "https://web.acme.test/forgejo/")
        assert ForgejoProvider("dummy-token")._base == "https://web.acme.test/forgejo"

    @pytest.mark.parametrize("explicit_base", [None, "https://web.acme.test/forgejo"])
    def test_profile_override(self, monkeypatch, tmp_path, explicit_base):
        profile = {"api_url": "https://git.acme.test/forgejo/api/v1"}
        if explicit_base:
            profile["base_url"] = explicit_base
        custom = tmp_path / "platforms.json"
        custom.write_text(json.dumps({"forgejo": profile}))
        monkeypatch.setenv("MIRA_PLATFORMS_JSON_PATH", str(custom))
        assert ForgejoProvider("dummy-token")._base == (
            explicit_base or "https://git.acme.test/forgejo"
        )


class TestRemoveLabel:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [200, 204])
    @pytest.mark.parametrize(
        ("label", "encoded"),
        [
            ("mira-paused", b"mira-paused"),
            ("needs triage", b"needs%20triage"),
            ("team/security", b"team%2Fsecurity"),
            ("label#tag?x=1&more", b"label%23tag%3Fx%3D1%26more"),
            ("literal%2Ftag", b"literal%252Ftag"),
            ("修正", b"%E4%BF%AE%E6%AD%A3"),
        ],
    )
    async def test_removes_only_requested_label(self, monkeypatch, status, label, encoded):
        from urllib.parse import unquote

        labels = {label, "bug", "release-blocker"}
        requests = []
        collection = b"/api/v1/repos/example/app/issues/7/labels"

        def serve(request):
            requests.append(request)
            raw_path = request.url.raw_path.split(b"?", 1)[0]
            if raw_path == collection:
                labels.clear()  # Forgejo's collection DELETE clears every label.
            else:
                assert raw_path.startswith(collection + b"/")
                labels.discard(unquote(raw_path[len(collection) + 1 :].decode()))
            return httpx.Response(status, json=[] if status == 200 else None)

        client_type = httpx.AsyncClient
        monkeypatch.setattr(
            "mira.providers.forgejo.httpx.AsyncClient",
            lambda **kwargs: client_type(transport=httpx.MockTransport(serve), **kwargs),
        )
        provider = ForgejoProvider("synthetic")
        provider._api = "https://forge.example.invalid/api/v1"
        info = PRInfo(
            title="Synthetic",
            description="",
            base_branch="main",
            head_branch="topic",
            url="https://forge.example.invalid/example/app/pulls/7",
            number=7,
            owner="example",
            repo="app",
            platform="forgejo",
        )

        await provider.remove_label(info, label)

        assert labels == {"bug", "release-blocker"}
        assert len(requests) == 1
        assert requests[0].method == "DELETE"
        assert requests[0].url.raw_path == collection + b"/" + encoded
        assert requests[0].url.fragment == ""
        assert requests[0].url.params.multi_items() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [403, 404, 422, 500])
    async def test_remove_label_errors_do_not_fall_back_to_collection(self, monkeypatch, status):
        requests = []

        def serve(request):
            requests.append(request)
            return httpx.Response(status)

        client_type = httpx.AsyncClient
        monkeypatch.setattr(
            "mira.providers.forgejo.httpx.AsyncClient",
            lambda **kwargs: client_type(transport=httpx.MockTransport(serve), **kwargs),
        )
        provider = ForgejoProvider("synthetic")
        provider._api = "https://forge.example.invalid/api/v1"
        info = PRInfo(
            title="Synthetic",
            description="",
            base_branch="main",
            head_branch="topic",
            url="https://forge.example.invalid/example/app/pulls/7",
            number=7,
            owner="example",
            repo="app",
            platform="forgejo",
        )

        with pytest.raises(ProviderError) as error:
            await provider.remove_label(info, "mira-paused")

        assert error.value.status_code == status
        assert len(requests) == 1
        assert requests[0].url.raw_path == b"/api/v1/repos/example/app/issues/7/labels/mira-paused"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("label", ["", ".", ".."])
    async def test_remove_label_rejects_normalizing_identifiers_without_http(
        self, monkeypatch, label
    ):
        requests = []

        def serve(request):
            requests.append(str(request.url))
            return httpx.Response(204)

        client_type = httpx.AsyncClient
        monkeypatch.setattr(
            "mira.providers.forgejo.httpx.AsyncClient",
            lambda **kwargs: client_type(transport=httpx.MockTransport(serve), **kwargs),
        )
        provider = ForgejoProvider("synthetic")
        provider._api = "https://forge.example.invalid/api/v1"
        info = PRInfo(
            title="Synthetic",
            description="",
            base_branch="main",
            head_branch="topic",
            url="https://forge.example.invalid/example/app/pulls/7",
            number=7,
            owner="example",
            repo="app",
            platform="forgejo",
        )
        error = None
        try:
            await provider.remove_label(info, label)
        except ProviderError as exc:
            error = exc

        assert requests == []
        assert isinstance(error, ProviderError)


# ── review threads: resolver and Mira-verified fixes ─────────────────────────

_THREADS_PR = "/api/v1/repos/example/app/pulls/7"


def _threads_pr(number: int = 7, repo: str = "app") -> PRInfo:
    return PRInfo(
        title="Synthetic",
        description="",
        base_branch="main",
        head_branch="topic",
        url=f"https://forge.example.invalid/example/{repo}/pulls/{number}",
        number=number,
        owner="example",
        repo=repo,
        platform="forgejo",
    )


def _review_comment(
    comment_id: int,
    *,
    user: str = "mira",
    resolver: dict | None = None,
    position: int = 0,
    original_position: int = 0,
) -> dict:
    """A PullReviewComment as Forgejo 15 returns it: no "resolved", no "line"."""
    return {
        "id": comment_id,
        "body": f"Issue {comment_id}",
        "path": "src/app.py",
        "position": position,
        "original_position": original_position,
        "commit_id": "abc12345",
        "original_commit_id": "abc12345",
        "diff_hunk": "@@ -1 +1 @@",
        "html_url": f"https://forge.example.invalid/example/app/pulls/7#issuecomment-{comment_id}",
        "pull_request_review_id": 0,
        "pull_request_url": "https://forge.example.invalid/example/app/pulls/7",
        "resolver": resolver,
        "user": {"login": user, "username": user},
        "created_at": "2026-12-01T00:00:00Z",
        "updated_at": "2026-12-01T00:00:00Z",
    }


class TestReviewThreads:
    @pytest.fixture
    def app_db(self, monkeypatch, tmp_path):
        from mira.dashboard import api
        from mira.dashboard.db import AppDatabase

        db = AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
        monkeypatch.setattr(api, "_app_db", db)
        return db

    @pytest.fixture
    def forge(self, monkeypatch):
        """Mira's review (two comments, one resolved in the web UI), another of
        Mira's reviews, and a human's review, served in Forgejo's shapes."""
        reviews = {
            1: (
                "mira",
                [
                    _review_comment(11, position=10),
                    _review_comment(12, resolver={"login": "ashe"}, original_position=4),
                ],
            ),
            2: ("mira", [_review_comment(21, position=30)]),
            3: ("ashe", [_review_comment(31, user="ashe", position=5)]),
        }

        def serve(request):
            path = request.url.path
            path = path[path.index("/api/v1") :]  # any install subpath serves the same PR
            if path == "/api/v1/user":
                return httpx.Response(200, json={"username": "mira"})
            if path == f"{_THREADS_PR}/reviews":
                return httpx.Response(
                    200,
                    json=[
                        {"id": rid, "user": {"login": u, "username": u}, "stale": False}
                        for rid, (u, _) in reviews.items()
                    ],
                )
            for rid, (_, comments) in reviews.items():
                if path == f"{_THREADS_PR}/reviews/{rid}/comments":
                    return httpx.Response(200, json=comments)
            if request.method == "POST":
                raise AssertionError(f"unexpected write {request.method} {path}")
            return httpx.Response(404, json={"message": "not found"})

        client_type = httpx.AsyncClient
        monkeypatch.setattr(
            "mira.providers.forgejo.httpx.AsyncClient",
            lambda **kwargs: client_type(transport=httpx.MockTransport(serve), **kwargs),
        )
        return reviews

    @staticmethod
    def _provider() -> ForgejoProvider:
        provider = ForgejoProvider("synthetic")
        provider._api = "https://forge.example.invalid/api/v1"
        return provider

    async def test_each_comment_is_a_thread_and_resolver_marks_it_resolved(self, app_db, forge):
        threads = await self._provider().get_all_bot_threads(_threads_pr(), "mira")

        by_id = {t.thread_id: t for t in threads}
        assert set(by_id) == {"11", "12", "21"}  # the human's comment is not Mira's thread
        assert by_id["12"].is_resolved  # resolved in Forgejo's web UI
        assert not by_id["11"].is_resolved
        assert not by_id["21"].is_resolved
        # The line is position, or original_position for an old-side comment.
        assert (by_id["11"].line, by_id["12"].line, by_id["21"].line) == (10, 4, 30)

        unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert sorted(t.thread_id for t in unresolved) == ["11", "21"]

    async def test_verified_fixed_threads_stay_resolved_after_a_restart(
        self, app_db, forge, monkeypatch, tmp_path
    ):
        from mira.dashboard import api
        from mira.dashboard.db import AppDatabase

        provider = self._provider()
        assert await provider.resolve_threads(_threads_pr(), ["11"]) == 1

        unresolved = await provider.get_unresolved_bot_threads(_threads_pr(), "mira")
        assert [t.thread_id for t in unresolved] == ["21"]  # not confirmed fixed: still open

        # A restart: a new database connection and a new provider.
        app_db.close()
        monkeypatch.setattr(
            api, "_app_db", AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
        )
        unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert [t.thread_id for t in unresolved] == ["21"]

        # A later verification adds to the record instead of replacing it.
        assert await self._provider().resolve_threads(_threads_pr(), ["21"]) == 1
        assert await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira") == []

    async def test_fixes_are_recorded_per_pull_request(self, app_db, forge):
        await self._provider().resolve_threads(_threads_pr(number=8), ["11", "21"])
        await self._provider().resolve_threads(_threads_pr(repo="other"), ["11", "21"])

        unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert sorted(t.thread_id for t in unresolved) == ["11", "21"]

    async def test_resolve_reports_nothing_resolved_when_it_cannot_save(
        self, app_db, forge, monkeypatch
    ):
        def broken(*_args):
            raise RuntimeError("disk full")

        monkeypatch.setattr(app_db, "set_setting", broken)
        assert await self._provider().resolve_threads(_threads_pr(), ["11"]) == 0
        unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert sorted(t.thread_id for t in unresolved) == ["11", "21"]

    @pytest.mark.parametrize("stored", ["", "{not json", '["11", null]', "true", "FIXED", "fixed "])
    async def test_corrupt_record_blocks_and_missing_one_is_not_fixed(
        self, app_db, forge, caplog, stored
    ):
        from mira.fork import forgejo_fixed_threads

        key = forgejo_fixed_threads._key("forge.example.invalid:443", "example", "app", 7, "11")
        app_db.set_setting(key, stored)

        with caplog.at_level("WARNING"):
            unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert sorted(t.thread_id for t in unresolved) == ["11", "21"]
        assert "corrupt Forgejo fixed-thread record" in caplog.text  # not mistaken for missing

        # Another thread's fix leaves the corrupt record as it is.
        assert await self._provider().resolve_threads(_threads_pr(), ["21"]) == 1
        assert app_db.get_setting(key) == stored
        unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert [t.thread_id for t in unresolved] == ["11"]

    @pytest.mark.parametrize("bad_id", [None, 0, -3, "", "abc", True, {"id": 1}])
    async def test_comment_without_a_usable_id_blocks_and_cannot_be_recorded(
        self, app_db, forge, bad_id
    ):
        comment = _review_comment(1, position=7)
        if bad_id is None:
            del comment["id"]
        else:
            comment["id"] = bad_id
        forge[2] = ("mira", [comment])  # Mira's only other review: one id-less comment

        provider = self._provider()
        assert await provider.resolve_threads(_threads_pr(), ["11"]) == 1
        unresolved = await provider.get_unresolved_bot_threads(_threads_pr(), "mira")
        assert len(unresolved) == 1
        no_id = unresolved[0].thread_id
        assert no_id.startswith("no-id:") and unresolved[0].line == 7

        # Even if verification calls it fixed, it is never recorded: it keeps blocking.
        assert await provider.resolve_threads(_threads_pr(), [no_id]) == 0
        unresolved = await provider.get_unresolved_bot_threads(_threads_pr(), "mira")
        assert [t.thread_id for t in unresolved] == [no_id]

    async def test_fixes_are_recorded_per_forgejo_instance(self, app_db, forge):
        other = self._provider()
        other._api = "https://forge.example.invalid/git/api/v1"  # same host, other install
        assert await other.resolve_threads(_threads_pr(), ["11", "21"]) == 2

        unresolved = await self._provider().get_unresolved_bot_threads(_threads_pr(), "mira")
        assert sorted(t.thread_id for t in unresolved) == ["11", "21"]
        unresolved = await other.get_unresolved_bot_threads(_threads_pr(), "mira")
        assert unresolved == []

    @pytest.mark.parametrize(
        ("api_url", "instance"),
        [
            ("https://forge.example.invalid/api/v1", "forge.example.invalid:443"),
            ("https://forge.example.invalid:443/api/v1/", "forge.example.invalid:443"),
            ("http://Forge.Example.Invalid/api/v1", "forge.example.invalid:80"),
            ("HTTP://forge.example.invalid:443/api/v1", "forge.example.invalid:443"),
            ("https://forge.example.invalid:3000/git/api/v1", "forge.example.invalid:3000/git"),
            # Only the host is lowercased: the path is case-sensitive.
            ("https://FORGE.example.invalid/Git/api/v1", "forge.example.invalid:443/Git"),
            # IPv6 keeps its brackets, so the port can't run into the address.
            ("https://[2001:DB8::1]:3000/api/v1", "[2001:db8::1]:3000"),
            ("https://[2001:db8::1:3000]/api/v1", "[2001:db8::1:3000]:443"),
            ("https://codeberg.org/api/v1", "codeberg.org:443"),
        ],
    )
    def test_instance_id_keeps_host_port_and_subpath(self, api_url, instance):
        from mira.fork import forgejo_fixed_threads

        assert forgejo_fixed_threads.instance_id(api_url) == instance

    @pytest.mark.parametrize(
        ("one", "other"),
        [
            (
                "https://forge.example.invalid/Git/api/v1",
                "https://forge.example.invalid/git/api/v1",
            ),
            ("https://[2001:db8::1]:3000/api/v1", "https://[2001:db8::1:3000]/api/v1"),
            ("https://forge.example.invalid/api/v1", "https://forge.example.invalid:3000/api/v1"),
        ],
    )
    def test_distinct_instances_never_share_a_key(self, one, other):
        from mira.fork import forgejo_fixed_threads as fft

        keys = {fft._key(fft.instance_id(url), "example", "app", 7, "11") for url in (one, other)}
        assert len(keys) == 2

    @pytest.mark.parametrize(
        "api_url",
        [
            "https://user:s3cret-token@/api/v1",  # no host
            "https://user:s3cret-token@forge.example.invalid:99999/api/v1",  # bad port
            "https://user:s3cret-token@forge.example.invalid:0/api/v1",  # port 0
            "https://user:s3cret-token@[::1/api/v1",  # broken IPv6
            "ftp://user:s3cret-token@forge.example.invalid/api/v1",  # no known port
        ],
    )
    async def test_malformed_api_url_is_never_logged(self, app_db, forge, caplog, api_url):
        from mira.fork import forgejo_fixed_threads

        with pytest.raises(ValueError) as raised:
            forgejo_fixed_threads.instance_id(api_url)
        assert "s3cret" not in str(raised.value)

        provider = self._provider()
        provider._api = api_url
        with caplog.at_level("DEBUG"):
            assert await provider.resolve_threads(_threads_pr(), ["11"]) == 0
        assert "s3cret" not in caplog.text
        assert "cannot tell the Forgejo instance" in caplog.text

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (11, "11"),
            ("11", "11"),
            ("0011", "11"),
            (2**63 - 1, str(2**63 - 1)),
            (2**63, None),
            ("9" * 20, None),
            ("9" * 5000, None),  # past int()'s digit limit: rejected, never raised
            ("0" * 5000, None),
            ("１２", None),  # non-ASCII digits
            ("1e3", None),
            (1.0, None),
        ],
    )
    def test_comment_id_validation_fails_closed(self, value, expected):
        from mira.fork import forgejo_fixed_threads

        assert forgejo_fixed_threads.valid_comment_id(value) == expected

    async def test_oversized_comment_id_blocks_instead_of_raising(self, app_db, forge):
        forge[2] = ("mira", [_review_comment(1, position=7) | {"id": "9" * 5000}])

        provider = self._provider()
        unresolved = await provider.get_unresolved_bot_threads(_threads_pr(), "mira")
        assert [t.thread_id.startswith("no-id:") for t in unresolved] == [False, True]
        assert await provider.resolve_threads(_threads_pr(), ["9" * 5000, "11"]) == 1
        unresolved = await provider.get_unresolved_bot_threads(_threads_pr(), "mira")
        assert [t.thread_id.startswith("no-id:") for t in unresolved] == [True]

    def test_concurrent_writers_keep_every_fix(self, app_db, tmp_path, monkeypatch):
        """Writers on separate connections to one database never drop each other's ids."""
        import threading

        from mira.dashboard import api
        from mira.dashboard.db import AppDatabase
        from mira.fork import forgejo_fixed_threads

        dbs = [AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin") for _ in range(4)]
        local = threading.local()
        monkeypatch.setattr(api, "_app_db", None)
        monkeypatch.setattr(forgejo_fixed_threads, "_db", lambda: local.db)
        start = threading.Barrier(len(dbs))
        results: list[int] = []

        def write(n: int) -> None:
            local.db = dbs[n]
            start.wait()
            for i in range(25):
                cid = str(1000 * (n + 1) + i)
                results.append(forgejo_fixed_threads.add("forge.test", "o", "r", 7, [cid]))

        threads = [threading.Thread(target=write, args=(n,)) for n in range(len(dbs))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert results == [1] * 100
        local.db = AppDatabase(url=str(tmp_path / "app.db"), admin_password="admin")
        every = [str(1000 * (n + 1) + i) for n in range(len(dbs)) for i in range(25)]
        assert forgejo_fixed_threads.load("forge.test", "o", "r", 7, every) == set(every)

    async def test_human_review_comment_lines_come_from_position(self, app_db, forge):
        comments = await self._provider().get_human_review_comments(_threads_pr(), "mira")
        assert [(c.author, c.line) for c in comments] == [("ashe", 5)]

    async def test_thread_id_for_comment_is_the_comment_id(self, app_db, forge):
        provider = self._provider()
        assert await provider.get_thread_id_for_comment("21", _threads_pr()) == "21"
        assert await provider.get_thread_id_for_comment("99", _threads_pr()) is None
