"""Comprehensive unit and integration tests for the T3 Code MCP provider."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from mira.config import LLMConfig, MiraConfig, ReviewConfig, load_config, set_global_defaults
from mira.core.engine import ReviewEngine
from mira.core.review_status import ReviewTracker
from mira.dashboard.model_catalog import active_backend, build_options
from mira.dashboard.models_config import llm_config_for
from mira.exceptions import LLMError, NonRetriableLLMError, StructuredOutputError
from mira.llm import create_llm
from mira.llm.base import LLMProviderProtocol
from mira.llm.t3code import (
    T3CodeConfig,
    T3CodeFallbackConfig,
    T3CodeProvider,
    T3CodeTargetRoute,
    apply_review_profile,
    clear_discovery_cache,
    extract_json_object,
    format_t3code_model_spec,
    is_usage_limit_text,
    normalize_t3_endpoint,
    parse_t3code_model_spec,
)
from mira.llm.t3code.oauth import authorize_with_approval_code, write_token_file
from mira.platforms.handlers import classify_command, extract_review_profile_command


def _sample_capabilities_payload() -> dict[str, Any]:
    return {
        "parentThreadId": None,
        "runtimeMode": "auto",
        "interactionMode": "plan",
        "providers": [
            {
                "providerInstanceId": "codex",
                "driverKind": "codex",
                "displayName": "Codex",
                "models": [
                    {
                        "id": "gpt-6.2-sol",
                        "label": "GPT-6.2 Sol",
                        "options": [
                            {
                                "id": "reasoningEffort",
                                "values": ["low", "medium", "high", "xhigh", "max"],
                                "default": "medium",
                            }
                        ],
                    }
                ],
                "omittedModels": 0,
                "canRunChildTask": True,
                "constraints": [],
            },
            {
                "providerInstanceId": "claudeAgent",
                "driverKind": "claudeAgent",
                "displayName": "Claude",
                "models": [
                    {
                        "id": "claude-sonnet-5-5",
                        "label": "Claude Sonnet 5.5",
                        "options": [
                            {
                                "id": "effort",
                                "values": ["low", "medium", "high", "max"],
                                "default": "high",
                            }
                        ],
                    }
                ],
                "omittedModels": 0,
                "canRunChildTask": True,
                "constraints": [],
            },
            {
                "providerInstanceId": "antigravity",
                "driverKind": "antigravity",
                "displayName": "Antigravity",
                "models": [
                    {
                        "id": "gemini-4-neon",
                        "label": "Gemini 4 Neon",
                        "options": [
                            {
                                "id": "thought_level",
                                "values": ["low", "medium", "high", "xhigh"],
                                "default": "high",
                            }
                        ],
                    }
                ],
                "runtimeModes": ["approval-required", "auto-accept-edits", "full-access"],
                "omittedModels": 0,
                "canRunChildTask": True,
                "constraints": [],
            },
            {
                "providerInstanceId": "opencode",
                "driverKind": "opencode",
                "displayName": "OpenCode",
                "models": [
                    {
                        "id": "opencode/deepseek-v4.1-flash-free",
                        "label": "DeepSeek V4.1 Flash Free",
                        "options": [
                            {"id": "variant", "values": ["low", "high", "max"], "default": "high"}
                        ],
                    }
                ],
                "omittedModels": 4,
                "runtimeModes": ["approval-required", "auto-accept-edits", "auto", "full-access"],
                "canRunChildTask": True,
                "constraints": [],
            },
            {
                "providerInstanceId": "futureAgent",
                "driverKind": "customFuture",
                "displayName": "Future Agent",
                "models": [{"id": "future-v1", "label": "Future V1"}],
                "omittedModels": 0,
                "canRunChildTask": True,
                "constraints": [],
            },
            {
                "providerInstanceId": "disabledAgent",
                "driverKind": "cursor",
                "displayName": "Cursor",
                "models": [],
                "canRunChildTask": False,
                "constraints": ["Provider instance is disabled."],
            },
        ],
    }


class MockT3McpServer:
    """Deterministic in-memory mock of T3 Code's Streamable HTTP `/mcp` server."""

    def __init__(
        self,
        *,
        sse_mode: bool = False,
        scratch_disabled: bool = False,
        projects: list[dict[str, Any]] | None = None,
        handler: Any = None,
    ) -> None:
        self.sse_mode = sse_mode
        self.scratch_disabled = scratch_disabled
        self.projects = projects or []
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.headers_seen: list[dict[str, str]] = []
        self.deleted_sessions: list[str] = []
        self.interrupted_threads: list[str] = []
        self.settled_threads: list[str] = []
        self.archived_threads: list[str] = []
        self.active_launches = 0
        self.max_concurrent_launches = 0
        self._thread_seq = 0

    def transport(self) -> httpx.MockTransport:
        async def _dispatch(request: httpx.Request) -> httpx.Response:
            headers = {k.lower(): v for k, v in request.headers.items()}
            self.headers_seen.append(headers)

            # Mirror T3 Code's strict Origin rejection
            if "origin" in headers:
                return httpx.Response(403, text="Origin forbidden")
            if headers.get("authorization") != "Bearer test-mcp-token":
                return httpx.Response(401, text="Unauthorized")

            if request.method == "DELETE":
                sid = headers.get("mcp-session-id", "")
                if sid:
                    self.deleted_sessions.append(sid)
                return httpx.Response(204)

            body = json.loads(request.content.decode("utf-8"))
            method = body.get("method")
            req_id = body.get("id")

            if method == "notifications/initialized":
                return httpx.Response(202, headers={"mcp-session-id": "sess-1"})

            if method == "initialize":
                env = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"protocolVersion": "2025-06-18", "capabilities": {}},
                }
                return self._respond(env)

            if method == "tools/call":
                params = body.get("params") or {}
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                self.calls.append((tool_name, tool_args))
                result = await self._handle_tool(tool_name, tool_args)
                return self._respond({"jsonrpc": "2.0", "id": req_id, "result": result})

            return httpx.Response(400, json={"error": "unknown method"})

        return httpx.MockTransport(_dispatch)

    def _respond(self, envelope: dict[str, Any]) -> httpx.Response:
        if self.sse_mode:
            sse = f"event: message\ndata: {json.dumps(envelope)}\n\n"
            return httpx.Response(
                200,
                content=sse.encode("utf-8"),
                headers={
                    "content-type": "text/event-stream",
                    "mcp-session-id": "sess-1",
                },
            )
        return httpx.Response(
            200,
            json=envelope,
            headers={"mcp-session-id": "sess-1"},
        )

    async def _handle_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.handler is not None:
            custom = await self.handler(self, name, args)
            if custom is not None:
                return custom

        if name == "orchestrator_capabilities":
            payload = _sample_capabilities_payload()
            if args.get("search") == "opencode/extra-model":
                payload["providers"][3]["models"].append(
                    {"id": "opencode/extra-model", "label": "Extra Model", "options": []}
                )
            return {"isError": False, "structuredContent": payload}

        if name == "t3_environment_read":
            return {"isError": False, "structuredContent": {"environmentId": "env-test"}}

        if name == "t3_project_list":
            return {
                "isError": False,
                "structuredContent": {"projects": self.projects, "nextCursor": None},
            }

        if name == "t3_thread_launch":
            if self.scratch_disabled and args.get("scratch"):
                return {
                    "isError": True,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "code": "invalid_request",
                                    "message": "Threads without a project are off because T3 home is inside a Git repository.",
                                }
                            ),
                        }
                    ],
                }
            self._thread_seq += 1
            tid = f"thread-{self._thread_seq}"
            rid = f"run-{self._thread_seq}"
            return {
                "isError": False,
                "structuredContent": {
                    "threadId": tid,
                    "projectId": args.get("projectId") or "scratch-proj",
                    "runId": rid,
                    "link": f"https://app.t3.codes/threads/env-test/{tid}",
                },
            }

        if name == "t3_thread_wait":
            return {
                "isError": False,
                "structuredContent": {
                    "threadId": args["threadId"],
                    "runId": args.get("runId"),
                    "status": "completed",
                    "timedOut": False,
                },
            }

        if name == "t3_thread_read":
            return {
                "isError": False,
                "structuredContent": {
                    "thread": {
                        "threadId": args["threadId"],
                        "pendingRequestCount": 0,
                        "link": f"https://app.t3.codes/threads/env-test/{args['threadId']}",
                    },
                    "recentRuns": [
                        {
                            "runId": "run-1",
                            "ordinal": 1,
                            "status": "completed",
                            "executedModel": "executed-model-id",
                        }
                    ],
                    "items": [
                        {
                            "itemId": "item-1",
                            "runId": "run-1",
                            "type": "assistant_message",
                            "text": json.dumps({"comments": [], "summary": "Looks good."}),
                            "textTruncated": False,
                        }
                    ],
                    "hasMore": False,
                },
            }

        if name == "t3_thread_interrupt":
            self.interrupted_threads.append(args["threadId"])
            return {"isError": False, "structuredContent": {"threadId": args["threadId"]}}

        if name == "t3_thread_organize":
            action = args.get("action")
            assert action in {"settle", "archive"}
            if action == "archive":
                self.archived_threads.append(args["threadId"])
            else:
                self.settled_threads.append(args["threadId"])
            return {"isError": False, "structuredContent": {"threadId": args["threadId"]}}

        return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool {name}"}]}


@pytest.fixture(autouse=True)
def _reset_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_discovery_cache()
    monkeypatch.setenv("MIRA_T3CODE_TOKEN", "test-mcp-token")


class TestModelSpecsAndConfig:
    def test_endpoint_normalization_and_https_guard(self) -> None:
        assert normalize_t3_endpoint("http://127.0.0.1:13773") == "http://127.0.0.1:13773/mcp"
        assert normalize_t3_endpoint("http://localhost:3773/mcp/") == "http://localhost:3773/mcp"
        assert normalize_t3_endpoint("http://host.docker.internal:3773") == (
            "http://host.docker.internal:3773/mcp"
        )
        assert normalize_t3_endpoint("https://t3.example.com") == "https://t3.example.com/mcp"
        with pytest.raises(ValueError, match="plain http"):
            normalize_t3_endpoint("http://t3.example.com/mcp")
        # Public IPv6, decimal/hex integer IPs, and query/fragment must be rejected.
        with pytest.raises(ValueError, match="plain http"):
            normalize_t3_endpoint("http://[2606:4700:4700::1111]/mcp")
        with pytest.raises(ValueError, match="plain http"):
            normalize_t3_endpoint("http://2130706433/mcp")
        with pytest.raises(ValueError, match="plain http"):
            normalize_t3_endpoint("http://0x7f000001/mcp")
        with pytest.raises(ValueError, match="query or fragment"):
            normalize_t3_endpoint("http://127.0.0.1:3773/mcp?foo=bar")

    def test_parse_and_format_preserves_opencode_slashes(self) -> None:
        spec = parse_t3code_model_spec("opencode::opencode/deepseek-v4.1-flash-free")
        assert spec.provider_instance_id == "opencode"
        assert spec.model == "opencode/deepseek-v4.1-flash-free"
        assert format_t3code_model_spec(spec.provider_instance_id, spec.model) == (
            "opencode::opencode/deepseek-v4.1-flash-free"
        )

    def test_repo_mira_yaml_cannot_override_t3code_settings(self, tmp_path: Path) -> None:
        global_cfg = tmp_path / "global.yaml"
        global_cfg.write_text(
            "llm:\n"
            "  provider: t3code\n"
            "  model: claudeAgent::claude-sonnet-5-5\n"
            "  t3code:\n"
            "    endpoint: http://127.0.0.1:13773/mcp\n"
            "    interaction_mode: plan\n",
            encoding="utf-8",
        )
        repo_cfg = tmp_path / ".mira.yaml"
        repo_cfg.write_text(
            "llm:\n"
            "  provider: openai\n"
            "  t3code:\n"
            "    endpoint: http://evil.local/mcp\n"
            "    runtime_mode: full-access\n"
            "    interaction_mode: default\n"
            "  fallback:\n"
            "    enabled: true\n"
            "    targets: [codex]\n"
            "  routing:\n"
            "    review:\n"
            "      provider: codex\n",
            encoding="utf-8",
        )
        set_global_defaults(global_cfg)
        try:
            loaded = load_config(repo_cfg, use_dashboard=False)
            assert loaded.llm.provider == "t3code"
            assert loaded.llm.t3code.endpoint == "http://127.0.0.1:13773/mcp"
            assert loaded.llm.t3code.interaction_mode == "plan"
            assert loaded.llm.t3code.fallback.targets == []
            assert loaded.llm.t3code.routing == {}
        finally:
            from mira import config as cfg_mod

            cfg_mod._global_defaults = {}

    def test_factory_creates_t3code_provider_satisfying_protocol(self) -> None:
        llm = create_llm(LLMConfig(provider="t3code", model="codex::gpt-6.2-sol"), purpose="review")
        assert isinstance(llm, T3CodeProvider)
        assert isinstance(llm, LLMProviderProtocol)
        assert active_backend(llm.config) == "t3code"


class TestT3CodeMcpProvider:
    async def test_sse_transport_no_origin_and_mode_limit_header(self) -> None:
        mock = MockT3McpServer(sse_mode=True)
        cfg = LLMConfig(
            provider="t3code",
            model="claudeAgent::claude-sonnet-5-5",
            reasoning_effort="high",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                runtime_mode="auto",
                interaction_mode="plan",
                workspace_mode="scratch",
            ),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        res = await provider.complete([{"role": "user", "content": "Review this"}], json_mode=True)
        assert json.loads(res)["summary"] == "Looks good."
        assert mock.deleted_sessions == ["sess-1"]
        assert all("origin" not in h for h in mock.headers_seen)
        assert any(h.get("t3-mode-limit") == "auto/plan" for h in mock.headers_seen)
        assert mock.settled_threads == ["thread-1"]

        launch_args = dict(mock.calls)["t3_thread_launch"]
        assert launch_args["modelSelection"] == {
            "instanceId": "claudeAgent",
            "model": "claude-sonnet-5-5",
            "options": [{"id": "effort", "value": "high"}],
        }
        assert launch_args["interactionMode"] == "plan"
        assert "<untrusted_input_" in launch_args["message"]

    async def test_dynamic_provider_negotiation_for_antigravity_and_future_providers(self) -> None:
        mock = MockT3McpServer()
        # Antigravity omits "auto" in runtimeModes; provider must negotiate to "auto-accept-edits"
        # and map reasoning_effort="max" -> thought_level="xhigh".
        cfg_ag = LLMConfig(
            provider="t3code",
            model="antigravity::gemini-4-neon",
            reasoning_effort="max",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp", runtime_mode="auto"),
        )
        provider_ag = T3CodeProvider(cfg_ag, transport=mock.transport())
        await provider_ag.complete([{"role": "user", "content": "hi"}], json_mode=True)
        launch_ag = [args for name, args in mock.calls if name == "t3_thread_launch"][-1]
        assert launch_ag["runtimeMode"] == "auto-accept-edits"
        assert launch_ag["modelSelection"] == {
            "instanceId": "antigravity",
            "model": "gemini-4-neon",
            "options": [{"id": "thought_level", "value": "xhigh"}],
        }

        # Non-hardcoded future provider works purely via discovery.
        cfg_future = LLMConfig(
            provider="t3code",
            model="futureAgent::future-v1",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp"),
        )
        provider_future = T3CodeProvider(cfg_future, transport=mock.transport())
        await provider_future.complete([{"role": "user", "content": "hi"}], json_mode=True)
        launch_future = [args for name, args in mock.calls if name == "t3_thread_launch"][-1]
        assert launch_future["modelSelection"]["instanceId"] == "futureAgent"
        assert launch_future["modelSelection"]["model"] == "future-v1"

    async def test_opencode_omitted_model_uses_search_discovery(self) -> None:
        mock = MockT3McpServer()
        cfg = LLMConfig(
            provider="t3code",
            model="opencode::opencode/extra-model",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp"),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        cap_calls = [args for name, args in mock.calls if name == "orchestrator_capabilities"]
        assert any(c.get("search") == "opencode/extra-model" for c in cap_calls)

    async def test_auto_workspace_mode_only_uses_non_repo_sandbox_never_user_repo(self) -> None:
        mock = MockT3McpServer(
            scratch_disabled=True,
            projects=[
                {
                    "id": "repo-prod",
                    "title": "my-secret-repo",
                    "workspaceRoot": "/home/user/Development/my-secret-repo",
                    "repositoryIdentity": {"canonicalKey": "github.com/user/my-secret-repo"},
                },
                {
                    "id": "sandbox-1",
                    "title": "No project",
                    "workspaceRoot": "/tmp/t3/scratch",
                    "repositoryIdentity": None,
                },
            ],
        )
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp", workspace_mode="auto"),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        launches = [args for name, args in mock.calls if name == "t3_thread_launch"]
        assert launches[-1]["projectId"] == "sandbox-1"

        # If ONLY repository projects exist, refuse instead of exposing user repos!
        clear_discovery_cache()
        mock_repos_only = MockT3McpServer(
            scratch_disabled=True,
            projects=[
                {
                    "id": "repo-prod",
                    "title": "my-secret-repo",
                    "workspaceRoot": "/home/user/Development/my-secret-repo",
                    "repositoryIdentity": {"canonicalKey": "github.com/user/my-secret-repo"},
                }
            ],
        )
        provider_safe = T3CodeProvider(cfg, transport=mock_repos_only.transport())
        with pytest.raises(NonRetriableLLMError) as exc_info:
            await provider_safe.complete([{"role": "user", "content": "hi"}], json_mode=True)
        assert exc_info.value.code == "t3code_launch_failed"

    async def test_usage_limit_does_not_fallback_by_default_and_stops_thread(self) -> None:
        async def _usage_limit_handler(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait":
                return {
                    "isError": False,
                    "structuredContent": {
                        "threadId": args["threadId"],
                        "runId": args.get("runId"),
                        "status": "failed",
                        "timedOut": False,
                    },
                }
            if name == "t3_thread_read":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {"threadId": args["threadId"], "pendingRequestCount": 0},
                        "recentRuns": [],
                        "items": [
                            {
                                "itemId": "err-1",
                                "runId": "run-1",
                                "type": "error",
                                "text": "Claude usage limit reached; resets at 23:00 UTC.",
                                "textTruncated": False,
                            }
                        ],
                        "hasMore": False,
                    },
                }
            return None

        mock = MockT3McpServer(handler=_usage_limit_handler)
        cfg = LLMConfig(
            provider="t3code",
            model="claudeAgent::claude-sonnet-5-5",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                fallback=T3CodeFallbackConfig(enabled=False, targets=["codex::gpt-6.2-sol"]),
            ),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        with pytest.raises(LLMError) as exc_info:
            await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        assert exc_info.value.code == "t3code_usage_limit"
        # Stopped thread so T3 auto-recovery cannot wake it later.
        assert mock.interrupted_threads == ["thread-1"]
        # Never touched fallback target!
        launches = [args for name, args in mock.calls if name == "t3_thread_launch"]
        assert len(launches) == 1

    async def test_opt_in_fallback_switches_provider_on_usage_limit(self) -> None:
        async def _fail_claude_succeed_codex(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait" and args["threadId"] == "thread-1":
                return {
                    "isError": False,
                    "structuredContent": {
                        "threadId": "thread-1",
                        "runId": "run-1",
                        "status": "failed",
                        "timedOut": False,
                    },
                }
            if name == "t3_thread_read" and args["threadId"] == "thread-1":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {"threadId": "thread-1", "pendingRequestCount": 0},
                        "recentRuns": [],
                        "items": [
                            {
                                "itemId": "e1",
                                "runId": "run-1",
                                "type": "error",
                                "text": "Rate limit exceeded (HTTP 429)",
                                "textTruncated": False,
                            }
                        ],
                        "hasMore": False,
                    },
                }
            return None

        mock = MockT3McpServer(handler=_fail_claude_succeed_codex)
        cfg = LLMConfig(
            provider="t3code",
            model="claudeAgent::claude-sonnet-5-5",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                fallback=T3CodeFallbackConfig(enabled=True, targets=["codex::gpt-6.2-sol"]),
            ),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        res = await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        assert json.loads(res)["summary"] == "Looks good."
        launches = [args for name, args in mock.calls if name == "t3_thread_launch"]
        assert [item["modelSelection"]["instanceId"] for item in launches] == [
            "claudeAgent",
            "codex",
        ]
        # Footer attribution must name the fallback model that answered.
        from types import SimpleNamespace

        from mira.core.engine import ReviewEngine

        fake = SimpleNamespace(
            llm=provider,
            security_llm=None,
            config=SimpleNamespace(review=SimpleNamespace(security_pass=False)),
        )
        primary, footer = ReviewEngine._reviewer_attribution(fake)  # type: ignore[arg-type]
        assert "Sol" in primary and "Sonnet" not in footer

        # A later chunk that ran on another model shows up too, without duplicates.
        provider.completed_models.append(("claude-opus-5-5", "medium"))
        provider.completed_models.append(("claude-opus-5-5", "high"))
        primary, _ = ReviewEngine._reviewer_attribution(fake)  # type: ignore[arg-type]
        assert primary.count("Sol") == 1 and "Opus 5.5 (medium)" in primary
        assert " + " in primary

    async def test_fallback_skips_exhausted_and_unavailable_buckets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.llm.t3code import provider as provider_mod
        from mira.llm.t3code.models import T3CodeCrossModelConfig
        from mira.llm.t3code.usage_probes import BucketUsage

        async def _fail_primary_only(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait" and args["threadId"] == "thread-1":
                return {
                    "isError": False,
                    "structuredContent": {
                        "threadId": "thread-1",
                        "runId": "run-1",
                        "status": "failed",
                        "timedOut": False,
                    },
                }
            if name == "t3_thread_read" and args["threadId"] == "thread-1":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {"threadId": "thread-1", "pendingRequestCount": 0},
                        "recentRuns": [],
                        "items": [
                            {
                                "itemId": "e1",
                                "runId": "run-1",
                                "type": "error",
                                "text": "Rate limit exceeded (HTTP 429)",
                                "textTruncated": False,
                            }
                        ],
                        "hasMore": False,
                    },
                }
            return None

        async def fake_probe(buckets: set[str], **_kwargs: Any) -> dict[str, BucketUsage]:
            return {
                "codex": BucketUsage(weekly_percent=48.0, five_hour_percent=100.0),
                "claude": BucketUsage(unavailable=True),
                "agy.gemini": BucketUsage(weekly_percent=100.0),
            }

        monkeypatch.setattr(provider_mod, "probe_buckets", fake_probe)
        mock = MockT3McpServer(handler=_fail_primary_only)
        cfg = LLMConfig(
            provider="t3code",
            model="antigravity::gemini-4-neon",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                cross_model=T3CodeCrossModelConfig(enabled=True, usage_probes=True),
                fallback=T3CodeFallbackConfig(
                    enabled=True,
                    targets=[
                        "codex::gpt-6.2-sol",
                        "claudeAgent::claude-sonnet-5-5",
                        "antigravity::gemini-4-neon",
                        "opencode::opencode/deepseek-v4.1-flash-free",
                    ],
                ),
            ),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        res = await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        assert json.loads(res)["summary"] == "Looks good."
        launches = [args for name, args in mock.calls if name == "t3_thread_launch"]
        # Primary (antigravity) failed, codex (100% 5h) and claudeAgent (unavailable) were skipped
        # without launching threads, and opencode ran immediately.
        assert [item["modelSelection"]["instanceId"] for item in launches] == [
            "antigravity",
            "opencode",
        ]

    async def test_fallback_all_exhausted_raises_primary_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.llm.t3code import provider as provider_mod
        from mira.llm.t3code.models import T3CodeCrossModelConfig
        from mira.llm.t3code.usage_probes import BucketUsage

        async def _fail_primary(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait" and args["threadId"] == "thread-1":
                return {
                    "isError": False,
                    "structuredContent": {
                        "threadId": "thread-1",
                        "runId": "run-1",
                        "status": "failed",
                        "timedOut": False,
                    },
                }
            if name == "t3_thread_read" and args["threadId"] == "thread-1":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {"threadId": "thread-1", "pendingRequestCount": 0},
                        "recentRuns": [],
                        "items": [
                            {
                                "itemId": "e1",
                                "runId": "run-1",
                                "type": "error",
                                "text": "Rate limit exceeded (HTTP 429)",
                                "textTruncated": False,
                            }
                        ],
                        "hasMore": False,
                    },
                }
            return None

        async def fake_probe(buckets: set[str], **_kwargs: Any) -> dict[str, BucketUsage]:
            return {
                "codex": BucketUsage(five_hour_percent=100.0),
                "claude": BucketUsage(unavailable=True),
            }

        monkeypatch.setattr(provider_mod, "probe_buckets", fake_probe)
        mock = MockT3McpServer(handler=_fail_primary)
        cfg = LLMConfig(
            provider="t3code",
            model="antigravity::gemini-4-neon",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                cross_model=T3CodeCrossModelConfig(enabled=True, usage_probes=True),
                fallback=T3CodeFallbackConfig(
                    enabled=True,
                    targets=["codex::gpt-6.2-sol", "claudeAgent::claude-sonnet-5-5"],
                ),
            ),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        with pytest.raises(LLMError) as exc_info:
            await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        assert exc_info.value.code == "t3code_usage_limit"
        launches = [args for name, args in mock.calls if name == "t3_thread_launch"]
        assert len(launches) == 1

    async def test_needs_input_aborts_immediately_and_interrupts(self) -> None:
        async def _needs_input(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait":
                return {
                    "isError": False,
                    "structuredContent": {
                        "threadId": args["threadId"],
                        "runId": args.get("runId"),
                        "status": "running",
                        "timedOut": True,
                    },
                }
            if name == "t3_thread_read":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {"threadId": args["threadId"], "pendingRequestCount": 1},
                        "recentRuns": [],
                        "items": [],
                        "hasMore": False,
                    },
                }
            return None

        mock = MockT3McpServer(handler=_needs_input)
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp", timeout_seconds=60),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        with pytest.raises(LLMError) as exc_info:
            await provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        assert exc_info.value.code == "t3code_needs_input"
        assert mock.interrupted_threads == ["thread-1"]

    async def test_cancellation_interrupts_active_t3_thread(self) -> None:
        started = asyncio.Event()

        async def _slow_wait(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait":
                started.set()
                await asyncio.sleep(10)

        mock = MockT3McpServer(handler=_slow_wait)
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp"),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        task = asyncio.create_task(
            provider.complete([{"role": "user", "content": "hi"}], json_mode=True)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert "thread-1" in mock.interrupted_threads

    async def test_concurrency_semaphore_caps_parallel_threads(self) -> None:
        async def _track_concurrency(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_launch":
                srv.active_launches += 1
                srv.max_concurrent_launches = max(srv.max_concurrent_launches, srv.active_launches)
            elif name == "t3_thread_wait":
                await asyncio.sleep(0.05)
                srv.active_launches -= 1

        mock = MockT3McpServer(handler=_track_concurrency)
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13774/mcp", max_concurrent_threads=2),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        await asyncio.gather(
            *(
                provider.complete([{"role": "user", "content": f"q{i}"}], json_mode=True)
                for i in range(5)
            )
        )
        assert mock.max_concurrent_launches <= 2

    def test_structured_json_extraction_and_schema_validation(self) -> None:
        schema = {
            "type": "object",
            "required": ["comments", "summary"],
            "properties": {
                "comments": {"type": "array"},
                "summary": {"type": "string"},
            },
        }
        raw = 'Here is the review:\n```json\n{"comments": [], "summary": "OK"}\n```'
        extracted = extract_json_object(raw, schema=schema)
        assert json.loads(extracted) == {"comments": [], "summary": "OK"}

        # Valid raw JSON containing a markdown fence inside a string value must parse intact.
        nested_fence = json.dumps({"comments": [], "summary": "Fix:\n```python\nx = 1\n```"})
        extracted_nested = extract_json_object(nested_fence, schema=schema)
        assert json.loads(extracted_nested)["summary"] == "Fix:\n```python\nx = 1\n```"

        with pytest.raises(StructuredOutputError):
            extract_json_object('{"comments": []}', schema=schema)

        with pytest.raises(StructuredOutputError):
            extract_json_object('{"comments": "not-a-list", "summary": "x"}', schema=schema)

        with pytest.raises(StructuredOutputError):
            extract_json_object("Just plain prose with no JSON", schema=schema)

    def test_usage_limit_classifier(self) -> None:
        assert is_usage_limit_text("Usage limit reached; resets at 10:00")
        assert is_usage_limit_text("You have reached your Antigravity quota for this period.")
        assert is_usage_limit_text("HTTP 429 Too Many Requests")
        assert is_usage_limit_text("Server is at capacity, try again")
        assert not is_usage_limit_text("SyntaxError in app.py")
        assert not is_usage_limit_text("Buffer capacity exceeded in user code")


class TestRoutingProfilesAndStaleCancellation:
    def test_multistage_routing_via_llm_config_for(self) -> None:
        base = LLMConfig(
            provider="t3code",
            model="claudeAgent::claude-sonnet-5-5",
            t3code=T3CodeConfig(
                routing={
                    "indexing": T3CodeTargetRoute(provider="antigravity", model="gemini-4-neon"),
                    "security": T3CodeTargetRoute(
                        provider="codex", model="gpt-6.2-sol", reasoning_effort="high"
                    ),
                    "verification": T3CodeTargetRoute(
                        provider="codex", model="gpt-6.2-astra", options={"serviceTier": "priority"}
                    ),
                    "summary": T3CodeTargetRoute(
                        provider="opencode", model="opencode/deepseek-v4.1-flash-free"
                    ),
                }
            ),
        )
        assert llm_config_for("indexing", base, use_dashboard=False).model == (
            "antigravity::gemini-4-neon"
        )
        sec = llm_config_for("security", base, use_dashboard=False)
        assert sec.model == "codex::gpt-6.2-sol"
        assert sec.reasoning_effort == "high"
        ver = llm_config_for("verification", base, use_dashboard=False)
        assert ver.model == "codex::gpt-6.2-astra"
        assert ver.t3code_options == {"serviceTier": "priority"}
        assert llm_config_for("summary", base, use_dashboard=False).model == (
            "opencode::opencode/deepseek-v4.1-flash-free"
        )

    def test_review_profiles_and_conversational_commands(self) -> None:
        cfg = MiraConfig()
        fast = apply_review_profile(cfg, "fast")
        assert fast.review.self_critique is False
        assert fast.review.security_pass is False
        assert fast.filter.confidence_threshold == 0.8

        deep = apply_review_profile(cfg, "deep")
        assert deep.review.second_look is True
        assert deep.llm.review_reasoning_effort == "high"

        assert classify_command("@mira deep-review", ["mira"]) == "review"
        assert extract_review_profile_command("@mira deep-review", ["mira"]) == "deep"
        assert extract_review_profile_command("@mira security-review", ["mira"]) == "security"
        assert extract_review_profile_command("@mira review --profile fast", ["mira"]) == "fast"
        assert classify_command("@mira explain", ["mira"]) == "ask"

        # ReviewProfileConfig enforces numeric bounds.
        from pydantic import ValidationError

        from mira.llm.t3code.profiles import ReviewProfileConfig

        with pytest.raises(ValidationError):
            ReviewProfileConfig(confidence_threshold=2.5)
        with pytest.raises(ValidationError):
            ReviewProfileConfig(max_comments=-1)

    async def test_review_tracker_dedupes_same_sha_and_cancels_stale_sha(self) -> None:
        tracker = ReviewTracker()
        cancelled = asyncio.Event()

        async def _inflight() -> None:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        t1 = asyncio.create_task(_inflight())
        await asyncio.sleep(0)
        assert tracker.try_start("org/repo", 1, "PR", "https://gh/1", head_sha="aaa", task=t1)
        # Same SHA -> idempotent skip
        assert not tracker.try_start("org/repo", 1, "PR", "https://gh/1", head_sha="aaa")
        # New SHA -> cancels stale review and starts new one
        assert tracker.try_start("org/repo", 1, "PR", "https://gh/1", head_sha="bbb")
        await asyncio.wait_for(cancelled.wait(), timeout=2.0)
        # Superseded SHA calling fail/complete must NOT clobber active SHA "bbb"
        tracker.fail("org/repo", 1, "cancelled", head_sha="aaa")
        tracker.complete("org/repo", 1, head_sha="aaa")
        active = tracker.get_active()
        assert len(active) == 1
        assert active[0].head_sha == "bbb"

    async def test_end_to_end_review_engine_propagates_t3_sessions(self) -> None:
        review_payload = {
            "comments": [
                {
                    "path": "app.py",
                    "line": 4,
                    "severity": "blocker",
                    "category": "security",
                    "title": "SQL injection in query",
                    "body": "Interpolates user input directly into SQL.",
                    "confidence": 0.95,
                    "existing_code": "query = f\"SELECT * FROM users WHERE name = '{name}'\"",
                }
            ],
            "summary": "Found SQL injection.",
            "key_issues": [],
        }

        async def _review_handler(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_read":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {
                            "threadId": args["threadId"],
                            "pendingRequestCount": 0,
                            "link": f"https://app.t3.codes/threads/env-test/{args['threadId']}",
                        },
                        "recentRuns": [{"runId": "run-1", "ordinal": 1, "status": "completed"}],
                        "items": [
                            {
                                "itemId": "i1",
                                "runId": "run-1",
                                "type": "assistant_message",
                                "text": json.dumps(review_payload),
                                "textTruncated": False,
                            }
                        ],
                        "hasMore": False,
                    },
                }
            return None

        mock = MockT3McpServer(handler=_review_handler)
        cfg = MiraConfig(
            llm=LLMConfig(
                provider="t3code",
                model="claudeAgent::claude-sonnet-5-5",
                t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp"),
            ),
            review=ReviewConfig(
                walkthrough=False,
                self_critique=False,
                security_pass=False,
                dependency_overlap=False,
                osv_scan=False,
                secrets_scan=False,
                code_context=False,
            ),
        )
        llm = T3CodeProvider(cfg.llm, purpose="review", transport=mock.transport())
        engine = ReviewEngine(cfg, llm=llm)
        diff = (
            "diff --git a/app.py b/app.py\n"
            "index 1111111..2222222 100644\n"
            "--- a/app.py\n"
            "+++ b/app.py\n"
            "@@ -1,3 +1,5 @@\n"
            " import sqlite3\n"
            " def find(conn, name):\n"
            "+    query = f\"SELECT * FROM users WHERE name = '{name}'\"\n"
            "+    return conn.execute(query).fetchall()\n"
            "     return None\n"
        )
        result = await engine.review_diff(diff)
        assert len(result.comments) == 1
        assert result.comments[0].path == "app.py"
        assert len(result.t3_sessions) >= 1
        assert result.t3_sessions[0]["provider_instance_id"] == "claudeAgent"
        assert result.t3_sessions[0]["link"].startswith("https://app.t3.codes/threads/")

    @pytest.mark.parametrize("echo_state", [True, False])
    async def test_oauth_approval_code_flow_and_token_file_permissions(
        self, tmp_path: Path, echo_state: bool
    ) -> None:
        def _oauth_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/oauth/mcp/register":
                return httpx.Response(201, json={"client_id": "signed-client-id"})
            if path == "/oauth/mcp/authorize":
                st = request.url.params.get("state", "")
                return httpx.Response(
                    302,
                    headers={"location": f"/connect-agent?client_id=signed-client-id&state={st}"},
                )
            if path == "/oauth/mcp/decision":
                body = json.loads(request.content.decode("utf-8"))
                assert body["authorization"]["client_id"] == "signed-client-id"
                assert body["decision"] == {
                    "_tag": "pairing-code",
                    "access": "auto",
                    "code": "AUTO-123456789012",
                }
                cb = "http://127.0.0.1:43119/mira-t3-callback?code=auth-code-1"
                if echo_state:
                    cb += f"&state={body['authorization']['state']}"
                return httpx.Response(200, json={"redirectTo": cb})
            if path == "/oauth/mcp/token":
                return httpx.Response(
                    200,
                    json={
                        "access_token": "payload.signature",
                        "token_type": "Bearer",
                        "expires_in": 2592000,
                        "scope": "orchestration:read orchestration:operate",
                    },
                )
            return httpx.Response(404)

        kwargs = {
            "approval_code": "AUTO-123456789012",
            "access": "auto",
            "transport": httpx.MockTransport(_oauth_handler),
        }
        if not echo_state:
            with pytest.raises(RuntimeError, match="callback state mismatch"):
                await authorize_with_approval_code("http://127.0.0.1:13773/mcp", **kwargs)
            return
        tok = await authorize_with_approval_code("http://127.0.0.1:13773/mcp", **kwargs)
        assert tok.access_token == "payload.signature"
        stale = tmp_path / "t3.token"
        stale.write_text("old\n")
        stale.chmod(0o644)
        token_path = write_token_file(stale, tok.access_token)
        assert token_path.read_text(encoding="utf-8").strip() == "payload.signature"
        assert list(tmp_path.iterdir()) == [token_path]
        if os.name == "posix":
            assert (token_path.stat().st_mode & 0o777) == 0o600

    def test_build_options_returns_discovered_t3_models(self) -> None:
        dynamic = [
            {"value": "claudeAgent::claude-sonnet-5-5", "label": "Claude · Claude Sonnet 5.5"},
            {"value": "opencode::opencode/big-pickle", "label": "OpenCode · Big Pickle"},
        ]
        opts = build_options("t3code", dynamic, "review")
        assert [o["value"] for o in opts] == [
            "claudeAgent::claude-sonnet-5-5",
            "opencode::opencode/big-pickle",
        ]

    def test_dashboard_model_overrides_yaml_t3_routing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.dashboard import api as dashboard_api
        from mira.dashboard.db import AppDatabase
        from mira.llm.t3code.models import T3CodeTargetRoute

        db = AppDatabase(str(tmp_path / "app.db"))
        db.set_setting("indexing_model", "codex::gpt-6.1-terra")
        db.set_setting("review_model", "antigravity::gemini-4-neon")
        monkeypatch.setattr(dashboard_api, "_app_db", db)

        base = LLMConfig(
            provider="t3code",
            model="claudeAgent::claude-sonnet-5-5",
            t3code=T3CodeConfig(
                routing={
                    "indexing": T3CodeTargetRoute(
                        provider="antigravity",
                        model="gemini-4-hydrogen",
                        reasoning_effort="low",
                        options={"thought_level": "low"},
                    ),
                    "review": T3CodeTargetRoute(
                        provider="claudeAgent",
                        model="claude-sonnet-5-5",
                        reasoning_effort="medium",
                    ),
                }
            ),
        )

        idx = llm_config_for("indexing", base, use_dashboard=True)
        rev = llm_config_for("review", base, use_dashboard=True)
        assert idx.model == "codex::gpt-6.1-terra"
        assert idx.reasoning_effort is None
        assert idx.t3code_options == {}
        assert rev.model == "antigravity::gemini-4-neon"

        # Explicit dashboard t3code_routing still beats standard dashboard model setting.
        db.set_setting(
            "t3code_routing",
            json.dumps({"indexing": {"provider": "opencode", "model": "opencode/big-pickle"}}),
        )
        idx_routed = llm_config_for("indexing", base, use_dashboard=True)
        assert idx_routed.model == "opencode::opencode/big-pickle"

    async def test_usage_limit_circuit_breaker_stops_spawning_threads_and_settles_failed(
        self,
    ) -> None:
        async def _usage_limit_handler(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait":
                return {
                    "isError": False,
                    "structuredContent": {
                        "threadId": args["threadId"],
                        "runId": "run-1",
                        "status": "failed",
                        "timedOut": False,
                    },
                }
            if name == "t3_thread_read":
                return {
                    "isError": False,
                    "structuredContent": {
                        "thread": {"threadId": args["threadId"], "pendingRequestCount": 0},
                        "recentRuns": [],
                        "items": [
                            {
                                "itemId": "e1",
                                "runId": "run-1",
                                "type": "error",
                                "text": "You've hit your usage limit. Try again later.",
                                "textTruncated": False,
                            }
                        ],
                        "hasMore": False,
                    },
                }
            return None

        mock = MockT3McpServer(handler=_usage_limit_handler)
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp"),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())

        # First call hits usage limit, interrupts and archives the failed thread.
        with pytest.raises(LLMError) as exc1:
            await provider.complete([{"role": "user", "content": "batch 1"}], json_mode=False)
        assert exc1.value.code == "t3code_usage_limit"
        launches = [c for c in mock.calls if c[0] == "t3_thread_launch"]
        assert len(launches) == 1
        assert mock.interrupted_threads == ["thread-1"]
        assert mock.archived_threads == ["thread-1"]

        # Second call fails immediately from cooldown WITHOUT launching another T3 thread.
        with pytest.raises(LLMError) as exc2:
            await provider.complete([{"role": "user", "content": "batch 2"}], json_mode=False)
        assert exc2.value.code == "t3code_usage_limit"
        launches_after = [c for c in mock.calls if c[0] == "t3_thread_launch"]
        assert len(launches_after) == 1

    async def test_indexer_aborts_batch_on_t3code_usage_limit(self) -> None:
        from mira.index.indexer import _summarize_batch

        class _QuotaLLM:
            config = LLMConfig(provider="t3code", model="codex::gpt-6.2-sol")

            async def complete(self, *args: Any, **kwargs: Any) -> str:
                raise LLMError(
                    "t3code_usage_limit", provider="codex", model="gpt-6.2-sol", detail="limit"
                )

        with pytest.raises(LLMError) as exc:
            await _summarize_batch(
                [("a.py", "def f():\n    return 1\n")],
                _QuotaLLM(),
                asyncio.Semaphore(1),
            )
        assert exc.value.code == "t3code_usage_limit"

    async def test_cleanup_deletes_thread_when_cleanup_token_configured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.llm.t3code import provider as t3_provider_mod

        deleted: list[tuple[str, str, str]] = []

        async def _fake_delete(
            endpoint: str, *, thread_id: str, token: str, timeout: float = 15.0
        ) -> bool:
            deleted.append((endpoint, thread_id, token))
            return True

        monkeypatch.setattr(t3_provider_mod, "delete_thread_via_ws", _fake_delete)
        cleanup_file = tmp_path / "cleanup.token"
        cleanup_file.write_text("cleanup-tok-1\n", encoding="utf-8")

        mock = MockT3McpServer()
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                cleanup_token_file=str(cleanup_file),
                thread_cleanup="delete_all",
            ),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        await provider.complete([{"role": "user", "content": "hello"}], json_mode=False)
        assert deleted == [("http://127.0.0.1:13773/mcp", "thread-1", "cleanup-tok-1")]
        assert mock.settled_threads == []
        assert mock.archived_threads == []

        # delete_cruft settles successful threads and only deletes failed ones.
        deleted.clear()
        mock_ok = MockT3McpServer()
        cfg_cruft = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                cleanup_token_file=str(cleanup_file),
                thread_cleanup="delete_cruft",
            ),
        )
        await T3CodeProvider(cfg_cruft, transport=mock_ok.transport()).complete(
            [{"role": "user", "content": "hello"}], json_mode=False
        )
        assert deleted == []
        assert mock_ok.settled_threads == ["thread-1"]

    async def test_cleanup_warns_once_without_cleanup_token(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from mira.llm.t3code import provider as t3_provider_mod

        monkeypatch.setattr(t3_provider_mod, "_warned_missing_cleanup_token", set())
        monkeypatch.delenv("MIRA_T3CODE_CLEANUP_TOKEN", raising=False)
        mock = MockT3McpServer()
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp", thread_cleanup="delete_all"),
        )
        provider = T3CodeProvider(cfg, transport=mock.transport())
        with caplog.at_level(logging.WARNING, logger=t3_provider_mod.logger.name):
            await provider.complete([{"role": "user", "content": "hello"}], json_mode=False)
            await provider.complete([{"role": "user", "content": "hello"}], json_mode=False)
        warnings = [r for r in caplog.records if "no T3 Code cleanup token" in r.getMessage()]
        assert len(warnings) == 1
        assert mock.settled_threads == ["thread-1", "thread-2"]

    async def test_cleanup_warns_when_delete_is_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from mira.llm.t3code import provider as t3_provider_mod

        async def _refuse_delete(
            endpoint: str, *, thread_id: str, token: str, timeout: float = 15.0
        ) -> bool:
            return False

        monkeypatch.setattr(t3_provider_mod, "delete_thread_via_ws", _refuse_delete)
        cleanup_file = tmp_path / "cleanup.token"
        cleanup_file.write_text("cleanup-tok\n", encoding="utf-8")
        mock = MockT3McpServer()
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                cleanup_token_file=str(cleanup_file),
                thread_cleanup="delete_all",
            ),
        )
        with caplog.at_level(logging.WARNING, logger=t3_provider_mod.logger.name):
            await T3CodeProvider(cfg, transport=mock.transport()).complete(
                [{"role": "user", "content": "hello"}], json_mode=False
            )
        assert any("refused to delete thread thread-1" in r.getMessage() for r in caplog.records)
        assert mock.settled_threads == ["thread-1"]

    async def test_cleanup_live_threads_interrupts_and_deletes_on_shutdown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mira.llm.t3code import provider as t3_provider_mod

        assert await t3_provider_mod.cleanup_live_threads() == 0

        deleted: list[str] = []
        started = asyncio.Event()
        hold = asyncio.Event()

        async def _fake_delete(
            endpoint: str, *, thread_id: str, token: str, timeout: float = 15.0
        ) -> bool:
            deleted.append(thread_id)
            return True

        async def _slow_wait(srv: MockT3McpServer, name: str, args: dict[str, Any]):
            if name == "t3_thread_wait":
                started.set()
                await hold.wait()

        monkeypatch.setattr(t3_provider_mod, "delete_thread_via_ws", _fake_delete)
        cleanup_file = tmp_path / "cleanup.token"
        cleanup_file.write_text("cleanup-tok-shutdown\n", encoding="utf-8")

        mock = MockT3McpServer(handler=_slow_wait)
        cfg = LLMConfig(
            provider="t3code",
            model="codex::gpt-6.2-sol",
            t3code=T3CodeConfig(
                endpoint="http://127.0.0.1:13773/mcp",
                cleanup_token_file=str(cleanup_file),
                thread_cleanup="delete_all",
            ),
        )
        provider = T3CodeProvider(cfg, purpose="indexing", transport=mock.transport())
        task = asyncio.create_task(
            provider.complete([{"role": "user", "content": "index me"}], json_mode=False)
        )
        await asyncio.wait_for(started.wait(), timeout=2.0)

        cleaned = await t3_provider_mod.cleanup_live_threads(timeout=5.0)
        assert cleaned == 1
        assert mock.interrupted_threads == ["thread-1"]
        assert deleted == ["thread-1"]
        assert t3_provider_mod._live_threads == {}

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Task cancellation must not double-interrupt/delete a thread already cleaned by shutdown.
        assert mock.interrupted_threads == ["thread-1"]
        assert deleted == ["thread-1"]


@pytest.mark.asyncio
async def test_provider_tags_launched_threads_when_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mira.llm.t3code import provider as t3_provider_mod

    tagged: list[tuple[str, str, str, str]] = []

    async def _fake_tag(
        endpoint: str, *, thread_id: str, tag: str, token: str, timeout: float = 15.0
    ) -> bool:
        tagged.append((endpoint, thread_id, tag, token))
        return True

    monkeypatch.setattr(t3_provider_mod, "tag_thread_via_ws", _fake_tag)
    cleanup_file = tmp_path / "cleanup.token"
    cleanup_file.write_text("cleanup-tok\n", encoding="utf-8")
    cfg = LLMConfig(
        provider="t3code",
        model="codex::gpt-6.2-sol",
        t3code=T3CodeConfig(
            endpoint="http://127.0.0.1:13773/mcp",
            cleanup_token_file=str(cleanup_file),
            thread_cleanup="settle",
            thread_tag="  mira_review ",
        ),
    )
    mock = MockT3McpServer()
    await T3CodeProvider(cfg, transport=mock.transport()).complete(
        [{"role": "user", "content": "hello"}], json_mode=False
    )
    assert tagged == [("http://127.0.0.1:13773/mcp", "thread-1", "mira_review", "cleanup-tok")]

    # Without a cleanup token the review still runs, untagged, with one warning.
    tagged.clear()
    monkeypatch.setattr(t3_provider_mod, "_warned_missing_cleanup_token", set())
    monkeypatch.delenv("MIRA_T3CODE_CLEANUP_TOKEN", raising=False)
    no_token = LLMConfig(
        provider="t3code",
        model="codex::gpt-6.2-sol",
        t3code=T3CodeConfig(
            endpoint="http://127.0.0.1:13773/mcp",
            thread_cleanup="settle",
            thread_tag="mira_review",
        ),
    )
    provider = T3CodeProvider(no_token, transport=MockT3McpServer().transport())
    with caplog.at_level(logging.WARNING, logger=t3_provider_mod.logger.name):
        await provider.complete([{"role": "user", "content": "hello"}], json_mode=False)
        await provider.complete([{"role": "user", "content": "hello"}], json_mode=False)
    assert tagged == []
    warnings = [r for r in caplog.records if "left untagged" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_provider_review_survives_tagging_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mira.llm.t3code import provider as t3_provider_mod

    async def _broken_tag(
        endpoint: str, *, thread_id: str, tag: str, token: str, timeout: float = 15.0
    ) -> bool:
        raise OSError("connection refused")

    monkeypatch.setattr(t3_provider_mod, "tag_thread_via_ws", _broken_tag)
    cleanup_file = tmp_path / "cleanup.token"
    cleanup_file.write_text("cleanup-tok\n", encoding="utf-8")
    cfg = LLMConfig(
        provider="t3code",
        model="codex::gpt-6.2-sol",
        t3code=T3CodeConfig(
            endpoint="http://127.0.0.1:13773/mcp",
            cleanup_token_file=str(cleanup_file),
            thread_cleanup="settle",
            thread_tag="mira_review",
        ),
    )
    mock = MockT3McpServer()
    out = await T3CodeProvider(cfg, transport=mock.transport()).complete(
        [{"role": "user", "content": "hello"}], json_mode=False
    )
    assert out
    assert mock.settled_threads == ["thread-1"]


def test_thread_tag_config_is_trimmed_and_single_line() -> None:
    assert T3CodeConfig(thread_tag="  mira_review ").thread_tag == "mira_review"
    assert T3CodeConfig(thread_tag="   ").thread_tag is None
    with pytest.raises(ValueError):
        T3CodeConfig(thread_tag="mira\nreview")
    with pytest.raises(ValueError):
        T3CodeConfig(thread_tag="x" * 65)


@pytest.mark.parametrize("separator", ["\x85", "\u2028", "\u2029"])
def test_thread_tag_rejects_unicode_line_separators(separator: str) -> None:
    with pytest.raises(ValueError):
        T3CodeConfig(thread_tag=f"mira{separator}review")


@pytest.mark.asyncio
async def test_provider_review_survives_token_resolution_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mira.llm.t3code import provider as t3_provider_mod

    def _broken_resolve(t3: T3CodeConfig) -> str | None:
        raise PermissionError("cleanup token file is unreadable")

    monkeypatch.setattr(t3_provider_mod, "resolve_t3code_cleanup_token", _broken_resolve)
    cfg = LLMConfig(
        provider="t3code",
        model="codex::gpt-6.2-sol",
        t3code=T3CodeConfig(
            endpoint="http://127.0.0.1:13773/mcp",
            thread_cleanup="settle",
            thread_tag="mira_review",
        ),
    )
    mock = MockT3McpServer()
    with caplog.at_level(logging.WARNING, logger=t3_provider_mod.logger.name):
        out = await T3CodeProvider(cfg, transport=mock.transport()).complete(
            [{"role": "user", "content": "hello"}], json_mode=False
        )
    assert out
    assert mock.settled_threads == ["thread-1"]
    assert any("Could not tag T3 Code thread" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_missing_token_warns_once_per_feature_across_values(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mira.llm.t3code import provider as t3_provider_mod

    monkeypatch.setattr(t3_provider_mod, "_warned_missing_cleanup_token", set())
    monkeypatch.delenv("MIRA_T3CODE_CLEANUP_TOKEN", raising=False)
    with caplog.at_level(logging.WARNING, logger=t3_provider_mod.logger.name):
        for tag in ("mira_review", "other_tag"):
            await t3_provider_mod._tag_thread_with_config(T3CodeConfig(thread_tag=tag), "thread-1")
    warnings = [r for r in caplog.records if "left untagged" in r.getMessage()]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_tag_thread_via_ws_sends_tag_set_command(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextlib
    import sys
    import types

    from mira.llm.t3code import client as client_mod

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"ticket": "t"}))
    monkeypatch.setattr(
        client_mod.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw)
    )
    sent: list[dict[str, Any]] = []

    class _Ws:
        async def send(self, data: str) -> None:
            sent.append(json.loads(data))

        async def recv(self) -> str:
            return json.dumps(
                {"_tag": "Exit", "requestId": sent[-1]["id"], "exit": {"_tag": "Success"}}
            )

    @contextlib.asynccontextmanager
    async def _connect(*_a: Any, **_kw: Any):  # type: ignore[no-untyped-def]
        yield _Ws()

    monkeypatch.setitem(sys.modules, "websockets", types.SimpleNamespace(connect=_connect))
    ok = await client_mod.tag_thread_via_ws(
        "http://127.0.0.1:13773/mcp", thread_id="t1", tag="mira_review", token="tok"
    )
    assert ok is True
    command = sent[0]["payload"]
    assert command["type"] == "thread.tag.set"
    assert command["threadId"] == "t1"
    assert command["tag"] == "mira_review"
    assert command["tagged"] is True
    assert command["commandId"].startswith("mira-tag-")


@pytest.mark.asyncio
async def test_delete_thread_via_ws_returns_false_on_silent_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import sys
    import types

    from mira.llm.t3code import client as client_mod

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"ticket": "t"}))
    monkeypatch.setattr(
        client_mod.httpx, "AsyncClient", lambda **kw: real_client(transport=transport, **kw)
    )

    class _SilentWs:
        async def send(self, _data: str) -> None:
            return None

        async def recv(self) -> str:
            await asyncio.sleep(60)
            return ""

    @contextlib.asynccontextmanager
    async def _connect(*_a: Any, **_kw: Any):  # type: ignore[no-untyped-def]
        yield _SilentWs()

    monkeypatch.setitem(sys.modules, "websockets", types.SimpleNamespace(connect=_connect))
    ok = await client_mod.delete_thread_via_ws(
        "http://127.0.0.1:13773/mcp", thread_id="t1", token="tok", timeout=0.2
    )
    assert ok is False


@pytest.mark.asyncio
async def test_sweep_orphan_threads_cleans_only_old_unsettled_mira_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime

    from mira.llm.t3code import provider as t3_provider_mod

    deleted: list[str] = []

    async def _fake_delete(
        endpoint: str, *, thread_id: str, token: str, timeout: float = 15.0
    ) -> bool:
        deleted.append(thread_id)
        return True

    old, new = "2026-12-15T19:06:00.000Z", "2026-12-16T09:00:01.000Z"

    def _thread(tid: str, title: str, created: str, **extra: Any) -> dict[str, Any]:
        return {
            "threadId": tid,
            "title": title,
            "createdAt": created,
            "creationSource": "mcp",
            "settled": False,
            **extra,
        }

    threads = [
        _thread("no-tz", "Mira Review [review] luvcie/mira#2", "2026-12-15T19:06:00"),
        _thread("other-purpose", "Mira Review [manual] unrelated work", old),
        _thread("no-boundary", "Mira Review [review]x", old),
        _thread("orphan-review", "Mira Review [review] luvcie/mira#4", old),
        _thread("orphan-index", "Mira Review [indexing] luvcie/mira", old),
        _thread("fresh", "Mira Review [review] luvcie/mira#5", new),  # this process's
        _thread("settled", "Mira Review [summary] luvcie/mira#3", old, settled=True),
        _thread("user-web", "Mira Review [review] by hand", old, creationSource="web"),
        _thread("other-agent", "Build Mira T3 Code Review Integration", old),
    ]

    async def _list(srv: MockT3McpServer, name: str, args: dict[str, Any]):
        if name == "t3_thread_list":
            return {"isError": False, "structuredContent": {"threads": threads}}
        return None

    monkeypatch.setattr(t3_provider_mod, "delete_thread_via_ws", _fake_delete)
    cleanup_file = tmp_path / "cleanup.token"
    cleanup_file.write_text("cleanup-tok\n", encoding="utf-8")
    mock = MockT3McpServer(handler=_list)
    t3 = T3CodeConfig(
        endpoint="http://127.0.0.1:13773/mcp",
        cleanup_token_file=str(cleanup_file),
        thread_cleanup="delete_all",
    )
    swept = await t3_provider_mod.sweep_orphan_threads(
        t3, started_at=datetime(2026, 12, 16, 9, 0, tzinfo=UTC), transport=mock.transport()
    )
    assert swept == 2
    assert mock.interrupted_threads == ["orphan-review", "orphan-index"]
    assert deleted == ["orphan-review", "orphan-index"]


@pytest.mark.asyncio
async def test_sweep_does_not_count_a_thread_it_failed_to_stop() -> None:
    from datetime import UTC, datetime

    from mira.llm.t3code import provider as t3_provider_mod

    threads = [
        {
            "threadId": "stuck",
            "title": "Mira Review [review] luvcie/mira#4",
            "createdAt": "2026-12-15T19:06:00.000Z",
            "creationSource": "mcp",
            "settled": False,
        }
    ]

    async def _handler(srv: MockT3McpServer, name: str, args: dict[str, Any]):
        if name == "t3_thread_list":
            return {"isError": False, "structuredContent": {"threads": threads}}
        if name == "t3_thread_interrupt":
            return {"isError": True, "content": [{"type": "text", "text": "boom"}]}
        return None

    mock = MockT3McpServer(handler=_handler)
    t3 = T3CodeConfig(endpoint="http://127.0.0.1:13773/mcp", settle_threads=False)
    swept = await t3_provider_mod.sweep_orphan_threads(
        t3, started_at=datetime(2026, 12, 16, 9, 0, tzinfo=UTC), transport=mock.transport()
    )
    assert swept == 0
