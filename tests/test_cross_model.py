"""Tests for cross-model and usage-aware reviewer routing and built-in usage probes."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

from mira.config import LLMConfig
from mira.fork.stage_routing import apply_stage_override as _apply_stage_override
from mira.llm.t3code import cross_model
from mira.llm.t3code.cross_model import (
    AuthoringContext,
    BucketUsage,
    _extract_families_from_matches,
    _match_project_id,
    _project_identity_verified,
    _thread_matches_pr,
    format_short_model_label,
    infer_usage_bucket,
    model_family,
    select_cross_model_targets,
)
from mira.llm.t3code.models import (
    T3CodeConfig,
    T3CodeCrossModelCandidate,
    T3CodeCrossModelConfig,
)
from mira.llm.t3code.usage_probes import (
    _read_codex_rollout_fallback,
    _run_capped_subprocess,
    _scrubbed_env,
    parse_agy_usage_report,
    parse_grok_billing_result,
    probe_claude_usage,
    probe_codex_usage,
)
from mira.models import ReviewComment, Severity
from mira.providers.formatting import format_comment_body


def _sample_config() -> T3CodeCrossModelConfig:
    return T3CodeCrossModelConfig(
        enabled=True,
        stages=["review", "security"],
        max_usage_percent=85.0,
        default_target=T3CodeCrossModelCandidate(
            provider="antigravity",
            model="gemini-4-neon",
            reasoning_effort="medium",
            usage_bucket="agy.gemini",
        ),
        candidates=[
            T3CodeCrossModelCandidate(
                provider="antigravity",
                model="gemini-4-neon",
                reasoning_effort="medium",
                usage_bucket="agy.gemini",
            ),
            T3CodeCrossModelCandidate(
                provider="antigravity",
                model="claude-opus-5-5",
                reasoning_effort="medium",
                usage_bucket="agy.claude",
            ),
            T3CodeCrossModelCandidate(
                provider="codex",
                model="gpt-6.2-sol",
                reasoning_effort="high",
                usage_bucket="codex",
            ),
            T3CodeCrossModelCandidate(
                provider="cursor",
                model="grok-4.7",
                usage_bucket="grok",
            ),
            T3CodeCrossModelCandidate(
                provider="claudeAgent",
                model="claude-opus-5-5",
                reasoning_effort="medium",
                usage_bucket="claude",
            ),
        ],
    )


def test_model_family_and_short_labels() -> None:
    assert model_family("antigravity::gemini-4-neon") == "gemini"
    assert model_family("gemini-pro-orchestrator-neon") == "gemini"
    assert model_family("codex::gpt-6.2-sol") == "openai"
    assert model_family("codex::gpt-6.1-terra") == "openai"
    assert model_family("antigravity::claude-opus-5-5") == "claude"
    assert model_family("claudeAgent::claude-opus-5-5") == "claude"
    assert model_family("cursor::grok-4.7") == "grok"

    assert format_short_model_label("codex::gpt-6.2-sol", "high") == "6.2 Sol (high)"
    assert format_short_model_label("antigravity::claude-opus-5-5", "medium") == "Opus 5.5 (medium)"
    assert format_short_model_label("antigravity::gemini-4-neon", "medium") == "4 Neon (medium)"
    assert format_short_model_label("cursor::grok-4.7") == "Grok 4.7"
    assert format_short_model_label("cursor::grok-4.7", "default") == "Grok 4.7"
    assert format_short_model_label("cursor::grok-4.7", "off") == "Grok 4.7"


def test_select_avoids_orchestrator_and_subagent_and_prefers_antigravity_opus() -> None:
    cfg = _sample_config()
    usage = {
        "agy.gemini": BucketUsage(weekly_percent=91.0, five_hour_percent=26.0),
        "agy.claude": BucketUsage(weekly_percent=0.0, five_hour_percent=0.0),
        "claude": BucketUsage(weekly_percent=0.0, five_hour_percent=0.0),
        "codex": BucketUsage(weekly_percent=2.0, five_hour_percent=0.0),
        "grok": BucketUsage(weekly_percent=32.0),
    }
    authoring = AuthoringContext(
        primary_families=frozenset({"gemini"}),
        all_families=frozenset({"gemini", "openai"}),
    )
    selected = select_cross_model_targets(cfg, authoring=authoring, usage=usage)
    # Antigravity Opus 5.5 beats claudeAgent Opus 5.5 on tie (0% == 0%, earlier in list).
    assert selected["review"].to_model_spec() == "antigravity::claude-opus-5-5"
    # Security picks Grok 4.7 (different family from author + review, under 85%).
    assert selected["security"].to_model_spec() == "cursor::grok-4.7"


def test_select_relaxes_to_exclude_implementer_when_third_families_exceed_cap() -> None:
    cfg = _sample_config()
    usage = {
        "agy.gemini": BucketUsage(weekly_percent=10.0),
        "agy.claude": BucketUsage(weekly_percent=95.0),
        "claude": BucketUsage(weekly_percent=92.0),
        "grok": BucketUsage(weekly_percent=90.0),
        "codex": BucketUsage(weekly_percent=5.0),
    }
    authoring = AuthoringContext(
        primary_families=frozenset({"gemini"}),
        all_families=frozenset({"gemini", "openai"}),
    )
    selected = select_cross_model_targets(cfg, authoring=authoring, usage=usage)
    # Opus and Grok are over 85%, so it relaxes orchestrator family and picks Codex
    # rather than reviewing Gemini with Gemini.
    assert selected["review"].to_model_spec() == "codex::gpt-6.2-sol"


def test_select_teammate_pr_uses_default_when_under_cap_and_spills_over_when_over_cap() -> None:
    cfg = _sample_config()
    teammate = AuthoringContext()

    under_cap = {
        "agy.gemini": BucketUsage(weekly_percent=40.0, five_hour_percent=10.0),
        "agy.claude": BucketUsage(weekly_percent=0.0),
        "codex": BucketUsage(weekly_percent=2.0),
    }
    sel_ok = select_cross_model_targets(cfg, authoring=teammate, usage=under_cap)
    assert sel_ok["review"].to_model_spec() == "antigravity::gemini-4-neon"
    assert sel_ok["security"].to_model_spec() == "antigravity::claude-opus-5-5"

    over_cap = {
        "agy.gemini": BucketUsage(weekly_percent=91.0, five_hour_percent=26.0),
        "agy.claude": BucketUsage(weekly_percent=0.0),
        "codex": BucketUsage(weekly_percent=2.0),
    }
    sel_spill = select_cross_model_targets(cfg, authoring=teammate, usage=over_cap)
    assert sel_spill["review"].to_model_spec() == "antigravity::claude-opus-5-5"
    assert sel_spill["security"].to_model_spec() == "codex::gpt-6.2-sol"


def test_measured_healthy_beats_unmeasured_and_unavailable() -> None:
    cfg = _sample_config()
    usage = {
        "codex": BucketUsage(weekly_percent=60.0),
        "claude": BucketUsage(unavailable=True),
        # agy.claude omitted => unmeasured (probe didn't run)
        "grok": BucketUsage(weekly_percent=90.0),
    }
    selected = select_cross_model_targets(
        cfg,
        authoring=AuthoringContext(
            primary_families=frozenset({"gemini"}),
            all_families=frozenset({"gemini"}),
        ),
        usage=usage,
    )
    # Measured healthy Codex (60%) beats unmeasured agy.claude and unavailable claude.
    assert selected["review"].to_model_spec() == "codex::gpt-6.2-sol"
    # Second stage prefers unmeasured agy.claude over unavailable claude or over-cap grok.
    assert selected["security"].to_model_spec() == "antigravity::claude-opus-5-5"


def test_extract_families_detects_orchestrator_plus_coding_subagents_and_skips_reviewers() -> None:
    parent = {
        "threadId": "orch-1",
        "title": "demo-app orchestrator",
        "model": "gpt-6.1-terra",
        "parentThreadId": None,
        "updatedAt": "2026-12-12T22:00:00Z",
    }
    coder = {
        "threadId": "sub-1",
        "title": "Implement HUD layout PR",
        "model": "gemini-4-neon",
        "parentThreadId": "orch-1",
        "updatedAt": "2026-12-12T21:45:00Z",
    }
    reviewer_sub = {
        "threadId": "sub-review",
        "title": "Code review audit of HUD PR",
        "model": "claude-opus-5-5",
        "parentThreadId": "orch-1",
        "updatedAt": "2026-12-12T21:50:00Z",
    }
    old_sub = {
        "threadId": "sub-old",
        "title": "Old task",
        "model": "grok-4.7",
        "parentThreadId": "orch-1",
        "updatedAt": "2026-12-01T10:00:00Z",
    }
    ctx = _extract_families_from_matches(
        [parent],
        all_threads=[parent, coder, reviewer_sub, old_sub],
        by_id={
            "orch-1": parent,
            "sub-1": coder,
            "sub-review": reviewer_sub,
            "sub-old": old_sub,
        },
        subagent_window_seconds=7200,
    )
    assert ctx.primary_families == frozenset({"gemini"})
    assert ctx.all_families == frozenset({"gemini", "openai"})


def test_match_project_id_and_pr_matching_cross_repo_guard() -> None:
    projects = [
        {
            "id": "p-demo",
            "title": "demo-app",
            "workspaceRoot": "/home/dev/demo-app",
            "repositoryIdentity": {"canonicalKey": "github.com/octo-org/demo-app"},
        },
        {
            "id": "p-other",
            "title": "other-app",
            "workspaceRoot": "/home/dev/other-app",
            "repositoryIdentity": {"canonicalKey": "github.com/octo-org/other-app"},
        },
    ]
    assert _match_project_id(projects, owner="octo-org", repo="demo-app") == "p-demo"
    assert _match_project_id(projects, owner="octo-org", repo="missing") is None

    # Without project scope, bare PR number without repo must NOT match.
    assert not _thread_matches_pr(
        {"linkedPullRequest": {"number": 7}},
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        scoped_to_project=False,
    )
    # With project scope, bare PR number matches.
    assert _thread_matches_pr(
        {"linkedPullRequest": {"number": 7}},
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        scoped_to_project=True,
    )
    # Repo-qualified metadata matches even without project scope.
    assert _thread_matches_pr(
        {"linkedPullRequest": {"number": 7, "repository": "octo-org/demo-app"}},
        owner="octo-org",
        repo="demo-app",
        number=7,
        pr_url="https://github.com/octo-org/demo-app/pull/7",
        scoped_to_project=False,
    )


def test_apply_stage_override_updates_reasoning_effort_cleanly() -> None:
    base = LLMConfig(
        provider="t3code",
        model="antigravity::gemini-4-neon",
        review_reasoning_effort="medium",
        reasoning_effort="medium",
    )
    grok = T3CodeCrossModelCandidate(provider="cursor", model="grok-4.7")
    overridden = _apply_stage_override(base, grok)
    assert overridden.model == "cursor::grok-4.7"
    assert overridden.reasoning_effort is None
    assert overridden.t3code_options == {}

    sol = T3CodeCrossModelCandidate(provider="codex", model="gpt-6.2-sol", reasoning_effort="high")
    overridden_sol = _apply_stage_override(base, sol)
    assert overridden_sol.model == "codex::gpt-6.2-sol"
    assert overridden_sol.reasoning_effort == "high"


def test_format_comment_body_custom_fix_prompt_label_and_escaping() -> None:
    comment = ReviewComment(
        path="src/app.ts",
        line=10,
        end_line=None,
        severity=Severity.WARNING,
        category="bug",
        title="Null check missing",
        body="Guard against null.",
        confidence=0.9,
        agent_prompt="Add null check at line 10.",
    )
    body = format_comment_body(comment, bot_name="mira-bot", fix_prompt_label="Suggested fix steps")
    assert "<summary>Suggested fix steps</summary>" in body
    assert "Prompt for AI Agents" not in body

    escaped = format_comment_body(comment, fix_prompt_label="Fix <steps> & notes\nline2")
    assert "<summary>Fix &lt;steps&gt; &amp; notes line2</summary>" in escaped


def test_scrubbed_env_drops_mira_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIRA_GITHUB_PRIVATE_KEY", "super-secret-pem")
    monkeypatch.setenv("MIRA_WEBHOOK_SECRET", "whsec_123")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    env = _scrubbed_env()
    assert "MIRA_GITHUB_PRIVATE_KEY" not in env
    assert "MIRA_WEBHOOK_SECRET" not in env
    assert "GITHUB_TOKEN" not in env
    assert "OPENAI_API_KEY" not in env
    assert "HOME" in env


@pytest.mark.asyncio
async def test_builtin_codex_claude_agy_and_grok_usage_probes(tmp_path: Path) -> None:
    # 1. Codex WHAM live API + rollout fallback + 401 unavailable guard
    codex_dir = tmp_path / ".codex"
    codex_dir.mkdir()
    (codex_dir / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "tok", "account_id": "acc"}}),
        encoding="utf-8",
    )

    def wham_ok(req: httpx.Request) -> httpx.Response:
        assert req.headers["ChatGPT-Account-Id"] == "acc"
        return httpx.Response(
            200,
            json={
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 12,
                        "limit_window_seconds": 18000,
                        "reset_at": 1,
                    },
                    "secondary_window": {
                        "used_percent": 34,
                        "limit_window_seconds": 604800,
                        "reset_at": 2,
                    },
                }
            },
        )

    codex_res = await probe_codex_usage(home=tmp_path, transport=httpx.MockTransport(wham_ok))
    assert codex_res["codex"] == BucketUsage(weekly_percent=34.0, five_hour_percent=12.0)

    sessions = codex_dir / "sessions"
    sessions.mkdir()
    (sessions / "rollout.jsonl").write_text(
        json.dumps(
            {
                "rate_limits": {
                    "primary": {"used_percent": 5, "window_minutes": 300},
                    "secondary": {"used_percent": 41, "window_minutes": 10080},
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    # 500 falls back to fresh rollout
    codex_fb = await probe_codex_usage(
        home=tmp_path,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500)),
    )
    assert codex_fb["codex"] == BucketUsage(weekly_percent=41.0, five_hour_percent=5.0)

    # 401 must mark codex unavailable rather than masking expired auth with old rollout
    codex_401 = await probe_codex_usage(
        home=tmp_path,
        transport=httpx.MockTransport(lambda _r: httpx.Response(401)),
    )
    assert codex_401["codex"].unavailable is True

    # 2. Claude OAuth probe
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    (claude_dir / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "ctok", "expiresAt": 9_999_999_999_000}}),
        encoding="utf-8",
    )

    def claude_ok(req: httpx.Request) -> httpx.Response:
        assert req.headers["anthropic-beta"] == "oauth-2025-04-20"
        return httpx.Response(
            200,
            json={
                "five_hour": {"utilization": 8.5},
                "seven_day": {"utilization": 22.0},
            },
        )

    claude_res = await probe_claude_usage(
        config_dir=claude_dir, transport=httpx.MockTransport(claude_ok)
    )
    assert claude_res["claude"] == BucketUsage(weekly_percent=22.0, five_hour_percent=8.5)

    # 3. Antigravity (max aggregation across buckets) & Grok parsers
    agy = parse_agy_usage_report(
        {
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini models",
                            "buckets": [
                                {"window": "5h", "remaining_fraction": 0.85},
                                {"window": "5h", "remaining_fraction": 0.70},
                                {"window": "weekly", "remaining_fraction": 0.9},
                            ],
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [{"window": "weekly", "remaining_fraction": 0.0}],
                        },
                    ]
                },
            },
        }
    )
    assert agy["agy.gemini"] == BucketUsage(weekly_percent=10.0, five_hour_percent=30.0)
    assert agy["agy.claude"] == BucketUsage(weekly_percent=100.0, five_hour_percent=None)

    grok = parse_grok_billing_result(
        {
            "config": {
                "isUnifiedBillingUser": True,
                "creditUsagePercent": 32,
                "currentPeriod": {"type": "USAGE_PERIOD_TYPE_WEEKLY"},
            }
        }
    )
    assert grok == BucketUsage(weekly_percent=32.0, five_hour_percent=None)


def test_infer_usage_bucket_uses_provider_from_qualified_model() -> None:
    cand = T3CodeCrossModelCandidate(provider="claudeAgent", model="codex::gpt-6.2-sol")
    assert infer_usage_bucket(cand) == "codex"


def test_default_target_honored_without_candidates() -> None:
    target = T3CodeCrossModelCandidate(provider="codex", model="gpt-6.2-sol")
    cfg = T3CodeCrossModelConfig(enabled=True, default_target=target, candidates=[])
    sel = select_cross_model_targets(cfg, authoring=AuthoringContext())
    assert sel["review"] is target
    assert sel["security"] is target


def test_match_project_skips_conflicting_identity_and_requires_owner_unscoped() -> None:
    projects = [
        {
            "id": "p-fork",
            "title": "repo",
            "workspaceRoot": "/home/dev/repo",
            "repositoryIdentity": {"displayName": "other-owner/repo"},
        },
        {"id": "p-local", "title": "repo", "workspaceRoot": "/home/dev/x/repo"},
    ]
    assert _match_project_id(projects, owner="owner", repo="repo") == "p-local"
    assert _match_project_id(projects[:1], owner="owner", repo="repo") is None
    # A basename-only match must not scope bare PR numbers.
    url = "https://github.com/owner/repo/pull/42"
    assert not _project_identity_verified(projects, "p-local", url)
    verified = [{"id": "p", "repositoryIdentity": {"canonicalKey": "github.com/Owner/Repo"}}]
    assert _project_identity_verified(verified, "p", url)
    # Same owner/repo on another forge host is a different repository.
    assert not _project_identity_verified(
        verified, "p", "https://gitlab.com/owner/repo/-/merge_requests/42"
    )
    nested = [{"id": "g", "repositoryIdentity": {"canonicalKey": "gitlab.com/grp/sub/repo"}}]
    assert _project_identity_verified(
        nested, "g", "https://gitlab.com/grp/sub/repo/-/merge_requests/1"
    )

    pr = {"pr_url": "https://github.com/owner/repo/pull/42", "owner": "owner", "repo": "repo"}
    bare = {"linkedPullRequest": {"number": 42, "repository": "repo"}}
    assert not _thread_matches_pr(bare, number=42, scoped_to_project=False, **pr)
    assert _thread_matches_pr(bare, number=42, scoped_to_project=True, **pr)


def test_codex_rollout_fallback_expires_windows_and_keeps_single_window(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    rollout = sessions / "rollout.jsonl"
    now = time.time()

    def write(event: dict) -> None:
        rollout.write_text(json.dumps(event) + "\n", encoding="utf-8")

    # 6-day-old sample: 5h window expired, weekly still live.
    write(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 6 * 86400)),
            "rate_limits": {
                "primary": {"used_percent": 100, "window_minutes": 300},
                "secondary": {"used_percent": 60, "window_minutes": 10080},
            },
        }
    )
    assert _read_codex_rollout_fallback(tmp_path) == BucketUsage(
        weekly_percent=60.0, five_hour_percent=None
    )

    # Known reset already passed discards that window.
    write({"rate_limits": {"primary": {"used_percent": 90, "resets_at": now - 10}}})
    assert _read_codex_rollout_fallback(tmp_path) is None

    # Primary-only sample with null secondary is still usable.
    write({"rate_limits": {"primary": {"used_percent": 100}, "secondary": None}})
    assert _read_codex_rollout_fallback(tmp_path) == BucketUsage(
        weekly_percent=None, five_hour_percent=100.0
    )


@pytest.mark.asyncio
async def test_run_capped_subprocess_kills_descendant_holding_stdout(tmp_path: Path) -> None:
    pidfile = tmp_path / "pid"
    started = time.monotonic()
    out = await _run_capped_subprocess(
        ["/bin/sh", "-c", f"sleep 30 & echo $! > {pidfile}; echo hi"],
        cwd=str(tmp_path),
        env={"PATH": os.environ.get("PATH", "")},
        timeout=0.5,
    )
    assert out is None
    assert time.monotonic() - started < 5
    pid = int(pidfile.read_text())
    for _ in range(50):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            break
        if state == "Z":
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        raise AssertionError("descendant sleep survived cleanup")


def test_codex_rollout_fallback_keeps_latest_sample_per_window(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 60))
    events = [
        {
            "timestamp": ts,
            "rate_limits": {"secondary": {"used_percent": 70, "window_minutes": 10080}},
        },
        {"timestamp": ts, "rate_limits": {"primary": {"used_percent": 20, "window_minutes": 300}}},
    ]
    (sessions / "rollout.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    assert _read_codex_rollout_fallback(tmp_path) == BucketUsage(
        weekly_percent=70.0, five_hour_percent=20.0
    )


def test_codex_rollout_fallback_merges_windows_across_files(tmp_path: Path) -> None:
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    now = time.time()
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - 60))
    older, newer = sessions / "a.jsonl", sessions / "b.jsonl"
    older.write_text(
        json.dumps({"timestamp": ts, "rate_limits": {"secondary": {"used_percent": 70}}}) + "\n"
    )
    newer.write_text(
        json.dumps({"timestamp": ts, "rate_limits": {"primary": {"used_percent": 20}}}) + "\n"
    )
    os.utime(older, (now - 120, now - 120))
    assert _read_codex_rollout_fallback(tmp_path) == BucketUsage(
        weekly_percent=70.0, five_hour_percent=20.0
    )


def _all_stage_usage_first_config() -> T3CodeCrossModelConfig:
    return T3CodeCrossModelConfig(
        enabled=True,
        stages=[
            "review",
            "security",
            "verification",
            "summary",
            "dependency",
            "indexing",
            "chat",
        ],
        max_usage_percent=85.0,
        max_usage_gap=20.0,
        candidates=[
            T3CodeCrossModelCandidate(
                provider="antigravity",
                model="gemini-4-neon",
                reasoning_effort="medium",
                usage_bucket="agy.gemini",
            ),
            T3CodeCrossModelCandidate(
                provider="antigravity",
                model="claude-opus-5-5",
                reasoning_effort="medium",
                usage_bucket="agy.claude",
            ),
            T3CodeCrossModelCandidate(
                provider="codex",
                model="gpt-6.3-astra",
                reasoning_effort="high",
                usage_bucket="codex",
            ),
            T3CodeCrossModelCandidate(
                provider="cursor",
                model="grok-4.7",
                usage_bucket="grok",
            ),
        ],
        light_candidates=[
            T3CodeCrossModelCandidate(
                provider="antigravity",
                model="gemini-4-hydrogen",
                reasoning_effort="low",
                usage_bucket="agy.gemini",
            ),
            T3CodeCrossModelCandidate(
                provider="antigravity",
                model="claude-sonnet-5-5",
                reasoning_effort="low",
                usage_bucket="agy.claude",
            ),
            T3CodeCrossModelCandidate(
                provider="codex",
                model="gpt-6-luna",
                reasoning_effort="low",
                usage_bucket="codex",
            ),
            T3CodeCrossModelCandidate(
                provider="cursor",
                model="grok-4.7",
                usage_bucket="grok",
            ),
        ],
    )


def test_usage_first_routes_all_stages_for_external_and_local_prs() -> None:
    cfg = _all_stage_usage_first_config()
    usage = {
        "agy.gemini": BucketUsage(weekly_percent=2.0, five_hour_percent=5.0),
        "agy.claude": BucketUsage(weekly_percent=6.0, five_hour_percent=0.0),
        "grok": BucketUsage(weekly_percent=45.0),
        "codex": BucketUsage(weekly_percent=75.0, five_hour_percent=73.0),
    }

    # External / teammate PR (no local authoring thread): never burns high-usage codex/grok.
    ext = select_cross_model_targets(cfg, authoring=AuthoringContext(), usage=usage)
    assert ext["review"].to_model_spec() == "antigravity::gemini-4-neon"
    assert ext["security"].to_model_spec() == "antigravity::claude-opus-5-5"
    assert ext["verification"].to_model_spec() == "antigravity::claude-opus-5-5"
    assert ext["indexing"].to_model_spec() == "antigravity::gemini-4-hydrogen"
    assert ext["summary"].to_model_spec() == "antigravity::gemini-4-hydrogen"
    assert ext["dependency"].to_model_spec() == "antigravity::gemini-4-hydrogen"
    assert ext["chat"].to_model_spec() == "antigravity::gemini-4-neon"

    # Local Gemini PR: avoids Gemini inside the low-usage band without jumping to grok/codex.
    gem_pr = select_cross_model_targets(
        cfg,
        authoring=AuthoringContext(
            primary_families=frozenset({"gemini"}),
            all_families=frozenset({"gemini"}),
        ),
        usage=usage,
    )
    assert gem_pr["review"].to_model_spec() == "antigravity::claude-opus-5-5"
    assert gem_pr["security"].to_model_spec() == "antigravity::claude-opus-5-5"
    assert gem_pr["verification"].to_model_spec() == "antigravity::claude-opus-5-5"
    # Non-adversarial utility stages still use lowest usage.
    assert gem_pr["indexing"].to_model_spec() == "antigravity::gemini-4-hydrogen"
    assert gem_pr["summary"].to_model_spec() == "antigravity::gemini-4-hydrogen"

    # Local Gemini + Claude PR: usage beats cross-model when every other family is far busier.
    both_pr = select_cross_model_targets(
        cfg,
        authoring=AuthoringContext(
            primary_families=frozenset({"gemini"}),
            all_families=frozenset({"gemini", "claude"}),
        ),
        usage=usage,
    )
    assert both_pr["review"].to_model_spec() == "antigravity::claude-opus-5-5"


def test_sort_percent_protects_five_hour_burst_window() -> None:
    cfg = _all_stage_usage_first_config()
    usage = {
        "agy.gemini": BucketUsage(weekly_percent=5.0, five_hour_percent=80.0),
        "agy.claude": BucketUsage(weekly_percent=10.0, five_hour_percent=0.0),
        "codex": BucketUsage(weekly_percent=75.0, five_hour_percent=73.0),
    }
    sel = select_cross_model_targets(cfg, authoring=AuthoringContext(), usage=usage)
    assert sel["review"].to_model_spec() == "antigravity::claude-opus-5-5"
    assert sel["indexing"].to_model_spec() == "antigravity::claude-sonnet-5-5"


def test_build_stage_llms_applies_dynamic_overrides_without_static_routes() -> None:
    from mira.config import MiraConfig
    from mira.fork.stage_routing import build_stage_llms

    cfg = MiraConfig(llm=LLMConfig(provider="t3code", model="antigravity::gemini-4-neon"))
    overrides = {
        "review": T3CodeCrossModelCandidate(provider="antigravity", model="gemini-4-neon"),
        "security": T3CodeCrossModelCandidate(provider="antigravity", model="claude-opus-5-5"),
        "verification": T3CodeCrossModelCandidate(provider="antigravity", model="claude-opus-5-5"),
        "summary": T3CodeCrossModelCandidate(provider="antigravity", model="gemini-4-hydrogen"),
        "dependency": T3CodeCrossModelCandidate(provider="antigravity", model="gemini-4-hydrogen"),
        "indexing": T3CodeCrossModelCandidate(provider="antigravity", model="gemini-4-hydrogen"),
    }
    built = build_stage_llms(
        cfg,
        create_llm=lambda llm_cfg: llm_cfg,
        llm_config_for=lambda stage, base: base.model_copy(update={"t3code_purpose": stage}),
        stage_overrides=overrides,
    )
    assert built["llm"].model == "antigravity::gemini-4-neon"
    assert built["security_llm"].model == "antigravity::claude-opus-5-5"
    assert built["verification_llm"].model == "antigravity::claude-opus-5-5"
    assert built["verification_llm"].t3code_purpose == "verification"
    assert built["summary_llm"].model == "antigravity::gemini-4-hydrogen"
    assert built["dependency_llm"].model == "antigravity::gemini-4-hydrogen"
    assert built["indexing_llm"].model == "antigravity::gemini-4-hydrogen"


@pytest.mark.asyncio
async def test_create_stage_llm_routes_standalone_stages_by_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mira.config import MiraConfig
    from mira.fork.stage_routing import create_stage_llm
    from mira.llm.t3code import cross_model as cm_mod

    async def fake_probe(_buckets, **_kwargs):
        return {
            "agy.gemini": BucketUsage(weekly_percent=70.0),
            "agy.claude": BucketUsage(weekly_percent=4.0),
            "codex": BucketUsage(weekly_percent=75.0),
        }

    monkeypatch.setattr(cm_mod, "probe_buckets", fake_probe)
    cfg = MiraConfig(
        llm=LLMConfig(
            provider="t3code",
            model="antigravity::gemini-4-neon",
            t3code={"cross_model": _all_stage_usage_first_config()},
        )
    )
    idx_cfg = await create_stage_llm(
        cfg,
        "indexing",
        create_llm=lambda c: c,
        llm_config_for=lambda stage, base: base.model_copy(update={"t3code_purpose": stage}),
    )
    chat_cfg = await create_stage_llm(
        cfg,
        "chat",
        create_llm=lambda c: c,
        llm_config_for=lambda stage, base: base.model_copy(update={"t3code_purpose": stage}),
    )
    assert idx_cfg.model == "antigravity::claude-sonnet-5-5"
    assert chat_cfg.model == "antigravity::claude-opus-5-5"


def test_select_avoids_exhausted_100_percent_buckets_in_favor_of_free_unmeasured_candidates() -> (
    None
):
    from mira.llm.t3code.usage_probes import infer_usage_bucket_for_spec

    assert infer_usage_bucket_for_spec("cursor::grok-4.7") == "grok"
    assert infer_usage_bucket_for_spec("codex::gpt-6.3-astra") == "codex"
    assert infer_usage_bucket_for_spec("antigravity::gemini-helium") == "agy.gemini"
    assert infer_usage_bucket_for_spec("antigravity::claude-opus-5-5") == "agy.claude"
    assert infer_usage_bucket_for_spec("claudeAgent::claude-sonnet-5-5") == "claude"
    assert infer_usage_bucket_for_spec("opencode::opencode/deepseek-v4.1-flash-free") == "opencode"

    cfg = T3CodeCrossModelConfig(
        enabled=True,
        stages=["review", "security", "summary"],
        max_usage_percent=85.0,
        max_usage_gap=20.0,
        candidates=[
            T3CodeCrossModelCandidate(
                provider="antigravity", model="gemini-4-neon", usage_bucket="agy.gemini"
            ),
            T3CodeCrossModelCandidate(
                provider="antigravity", model="claude-opus-5-5", usage_bucket="agy.claude"
            ),
            T3CodeCrossModelCandidate(
                provider="codex", model="gpt-6.3-astra", usage_bucket="codex"
            ),
            T3CodeCrossModelCandidate(provider="cursor", model="grok-4.7", usage_bucket="grok"),
            T3CodeCrossModelCandidate(
                provider="claudeAgent", model="claude-opus-5-5", usage_bucket="claude"
            ),
            T3CodeCrossModelCandidate(
                provider="opencode",
                model="opencode/deepseek-v4.1-flash-free",
                usage_bucket="opencode",
            ),
        ],
    )
    # All paid buckets at 100% or unavailable: must pick unmeasured opencode, never 100% grok/codex.
    all_exhausted = {
        "agy.gemini": BucketUsage(weekly_percent=100.0, five_hour_percent=100.0),
        "agy.claude": BucketUsage(weekly_percent=100.0),
        "codex": BucketUsage(weekly_percent=48.0, five_hour_percent=100.0),
        "grok": BucketUsage(weekly_percent=100.0),
        "claude": BucketUsage(unavailable=True),
    }
    selected = select_cross_model_targets(
        cfg,
        authoring=AuthoringContext(
            primary_families=frozenset({"deepseek"}),
            all_families=frozenset({"deepseek"}),
        ),
        usage=all_exhausted,
    )
    assert selected["review"].to_model_spec() == "opencode::opencode/deepseek-v4.1-flash-free"
    assert selected["security"].to_model_spec() == "opencode::opencode/deepseek-v4.1-flash-free"
    assert selected["summary"].to_model_spec() == "opencode::opencode/deepseek-v4.1-flash-free"

    # When a paid bucket has healthy quota (<85%), it still beats unmeasured opencode.
    some_healthy = {
        **all_exhausted,
        "codex": BucketUsage(weekly_percent=40.0, five_hour_percent=20.0),
    }
    selected_paid = select_cross_model_targets(
        cfg,
        authoring=AuthoringContext(
            primary_families=frozenset({"gemini"}),
            all_families=frozenset({"gemini"}),
        ),
        usage=some_healthy,
    )
    assert selected_paid["review"].to_model_spec() == "codex::gpt-6.3-astra"


def test_match_project_by_the_prs_repository_whatever_the_folder_is_called() -> None:
    projects = [
        {
            "id": "p-other-forge",
            "title": "dotfiles",
            "repositoryIdentity": {"canonicalKey": "github.com/octo/dotfiles"},
        },
        {
            "id": "p-dotfiles",
            "title": ".dotfiles",
            "workspaceRoot": "/home/dev/.dotfiles",
            "repositoryIdentity": {"canonicalKey": "forge.example.test/octo/dotfiles"},
        },
    ]
    url = "https://forge.example.test/octo/dotfiles/pulls/7"
    assert _match_project_id(projects, "dotfiles", owner="octo", pr_url=url) == "p-dotfiles"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wait", "linked_after", "looks", "families"),
    [
        (0, 1, 1, {"claude"}),
        (0, 2, 1, set()),  # no waiting by default
        (60, 3, 3, {"claude"}),  # stops as soon as the thread is linked
        (12, 99, 4, set()),  # looks at 0, 5, 10 and 12 seconds, then gives up
    ],
)
async def test_author_lookup_waits_for_the_thread_to_be_linked(
    monkeypatch: pytest.MonkeyPatch,
    wait: int,
    linked_after: int,
    looks: int,
    families: set[str],
) -> None:
    now = 0.0
    seen = 0

    async def look_up(*_: object, **__: object) -> AuthoringContext:
        nonlocal seen
        seen += 1
        if seen < linked_after:
            return AuthoringContext()
        return AuthoringContext(frozenset({"claude"}), frozenset({"claude"}), ("t1",))

    async def sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    monkeypatch.setattr(cross_model, "_look_up_authoring_families", look_up)
    monkeypatch.setattr(cross_model.asyncio, "sleep", sleep)
    monkeypatch.setattr(cross_model.time, "monotonic", lambda: now)

    cfg = T3CodeConfig(cross_model=T3CodeCrossModelConfig(author_wait_seconds=wait))
    authoring = await cross_model.detect_authoring_model_families(
        cfg,
        owner="octo",
        repo="demo",
        pr_url="https://github.com/octo/demo/pull/7",
        pr_number=7,
    )
    assert (seen, authoring.all_families) == (looks, families)
    assert now <= wait
