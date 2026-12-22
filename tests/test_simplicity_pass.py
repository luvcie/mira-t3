"""Tests for the independent simplicity / anti-over-engineering review pass."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mira.analysis.severity import classify_severity
from mira.config import LLMConfig, MiraConfig
from mira.fork.attribution import reviewer_attribution
from mira.fork.simplicity_pass import (
    build_simplicity_review_prompt,
    simplicity_relevant_files,
    simplicity_review_pass,
    simplicity_target_files,
)
from mira.fork.stage_routing import build_stage_llms
from mira.llm.t3code.cross_model import AuthoringContext, BucketUsage, select_cross_model_targets
from mira.llm.t3code.models import T3CodeCrossModelCandidate, T3CodeCrossModelConfig
from mira.models import FileChangeType, FileDiff, HunkInfo, ReviewComment, Severity
from mira.providers.formatting import format_comment_body, parse_bot_comment_metadata


def _file(path: str, added_lines: int = 30, *, is_binary: bool = False) -> FileDiff:
    hunk_lines = "\n".join(f"+line_{i} = {i}" for i in range(1, max(added_lines, 1) + 1))
    return FileDiff(
        path=path,
        change_type=FileChangeType.MODIFIED,
        hunks=[
            HunkInfo(
                source_start=1,
                source_length=0,
                target_start=1,
                target_length=added_lines,
                content=f"@@ -1,0 +1,{added_lines} @@\n{hunk_lines}",
            )
        ],
        added_lines=added_lines,
        is_binary=is_binary,
    )


def test_simplicity_file_filtering_and_min_added_lines_gate() -> None:
    files = [
        _file("uv.lock", added_lines=500),
        _file("README.md", added_lines=100),
        _file("img.png", added_lines=50, is_binary=True),
        _file("src/app.py", added_lines=10),
    ]
    assert [f.path for f in simplicity_relevant_files(files)] == ["src/app.py"]
    assert simplicity_target_files(files, min_added_lines=25) == []
    assert [f.path for f in simplicity_target_files(files, min_added_lines=10)] == ["src/app.py"]


@pytest.mark.asyncio
async def test_simplicity_pass_skips_small_diffs_without_llm_call() -> None:
    llm = MagicMock()
    llm.complete_with_tools = AsyncMock()
    res = await simplicity_review_pass(
        llm,
        [_file("src/small.py", added_lines=5)],
        pr_title="Small fix",
        min_added_lines=25,
    )
    assert list(res) == []
    llm.complete_with_tools.assert_not_called()


@pytest.mark.asyncio
async def test_simplicity_pass_forces_category_and_caps_severity_at_warning() -> None:
    payload = {
        "comments": [
            {
                "path": "src/app.py",
                "line": 2,
                "severity": "blocker",
                "category": "maintainability",
                "title": "Dead helper function",
                "body": "Never called anywhere in the repo.",
                "confidence": 0.9,
                "existing_code": "line_2 = 2",
            },
            {
                "path": "src/app.py",
                "line": 5,
                "severity": "suggestion",
                "category": "simplicity",
                "title": "Single-caller wrapper",
                "body": "Inline directly at the sole call site.",
                "confidence": 0.85,
                "existing_code": "line_5 = 5",
            },
        ],
        "key_issues": [],
        "summary": "",
    }
    simp_llm = MagicMock()
    simp_llm.count_tokens.return_value = 200
    simp_llm.complete_with_tools = AsyncMock(return_value=json.dumps(payload))
    main_llm = MagicMock()

    with patch("mira.fork.simplicity_pass.load_config", return_value=MiraConfig()):
        res = await simplicity_review_pass(
            main_llm,
            [_file("src/app.py", added_lines=30)],
            pr_title="Feature",
            simplicity_llm=simp_llm,
            min_added_lines=25,
        )

    assert len(res) == 2
    assert all(c.category == "simplicity" for c in res)
    assert all(c.source_pass == "simplicity" for c in res)
    assert res[0].severity == Severity.WARNING  # capped from blocker
    assert res[1].severity == Severity.SUGGESTION
    simp_llm.complete_with_tools.assert_awaited_once()


def test_simplicity_severity_and_formatting_round_trip() -> None:
    # Mentioning security/style keywords inside a simplicity body must not misclassify it.
    c = ReviewComment(
        path="src/x.py",
        line=10,
        end_line=None,
        severity=Severity.SUGGESTION,
        category="simplicity",
        title="Remove unused import and hardcoded wrapper",
        body="This unused import and hardcoded fallback wrapper can be deleted.",
        confidence=0.9,
    )
    classified = classify_severity(c)
    assert classified.severity == Severity.SUGGESTION

    body = format_comment_body(c)
    assert "**Simplicity**" in body
    meta = parse_bot_comment_metadata(body)
    assert meta["category"] == "simplicity"


def test_simplicity_stage_usage_first_routing_and_build_stage_llms() -> None:
    cm_cfg = T3CodeCrossModelConfig(
        enabled=True,
        stages=["review", "security", "simplicity"],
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
        ],
    )
    usage = {
        "agy.gemini": BucketUsage(weekly_percent=2.0),
        "agy.claude": BucketUsage(weekly_percent=6.0),
        "codex": BucketUsage(weekly_percent=75.0),
    }
    sel = select_cross_model_targets(cm_cfg, authoring=AuthoringContext(), usage=usage)
    assert sel["review"].to_model_spec() == "antigravity::gemini-4-neon"
    assert sel["simplicity"].to_model_spec() == "antigravity::claude-opus-5-5"

    cfg = MiraConfig(llm=LLMConfig(provider="t3code", model="antigravity::gemini-4-neon"))
    built = build_stage_llms(
        cfg,
        create_llm=lambda c: c,
        llm_config_for=lambda stage, base: base.model_copy(update={"t3code_purpose": stage}),
        stage_overrides=sel,
    )
    assert built["simplicity_llm"].model == "antigravity::claude-opus-5-5"
    assert built["simplicity_llm"].t3code_purpose == "simplicity"


def test_reviewer_attribution_groups_passes_by_model() -> None:
    def _fake(model: str) -> object:
        obj = MagicMock()
        obj.completed_models = [(model, "medium")]
        return obj

    # Logic + Security on same model, Simplicity on a different model.
    primary, footer = reviewer_attribution(
        _fake("antigravity::gemini-4-neon"),
        _fake("antigravity::gemini-4-neon"),
        security_pass=True,
        simplicity_llm=_fake("antigravity::claude-opus-5-5"),
        simplicity_pass=True,
    )
    assert primary == "4 Neon (medium)"
    assert footer == "Logic + Security by 4 Neon (medium) · Simplicity by Opus 5.5 (medium)"

    # All three passes on the same model still list every pass that ran.
    _, footer_all_same = reviewer_attribution(
        _fake("antigravity::gemini-4-neon"),
        _fake("antigravity::gemini-4-neon"),
        security_pass=True,
        simplicity_llm=_fake("antigravity::gemini-4-neon"),
        simplicity_pass=True,
    )
    assert footer_all_same == "Logic + Security + Simplicity by 4 Neon (medium)"

    # Single-pass review stays "Reviewed by ...".
    _, footer_single = reviewer_attribution(
        _fake("antigravity::gemini-4-neon"),
        None,
        security_pass=False,
        simplicity_llm=_fake("antigravity::claude-opus-5-5"),
        simplicity_pass=False,
    )
    assert footer_single == "Reviewed by 4 Neon (medium)"

    # Security-only profile names only Security.
    _, footer_sec_only = reviewer_attribution(
        _fake("antigravity::gemini-4-neon"),
        _fake("antigravity::claude-opus-5-5"),
        security_pass=True,
        security_only=True,
    )
    assert footer_sec_only == "Security by Opus 5.5 (medium)"


def test_simplicity_prompt_renders_never_cut_rules() -> None:
    messages = build_simplicity_review_prompt([_file("src/a.py", added_lines=30)], pr_title="Demo")
    joined = "\n".join(m["content"] for m in messages)
    assert "Never cut" in joined
    assert "shortcut:" in joined
    assert "src/a.py" in joined
    assert "file-private / non-exported" in joined
    assert "grep_repo" in joined
    assert "Never** flag an exported or public symbol" in joined


@pytest.mark.asyncio
async def test_self_critique_prompt_includes_anti_tug_of_war_rules() -> None:
    from mira.core.passes import self_critique

    captured: list[str] = []

    async def fake_complete(*, messages, **_kwargs):
        captured.append(messages[0]["content"])
        return json.dumps({"verdicts": [{"index": 0, "evidence": "proven", "reason": "ok"}]})

    critic_llm = MagicMock()
    critic_llm.complete_with_tools = AsyncMock(side_effect=fake_complete)
    draft = ReviewComment(
        path="src/a.py",
        line=1,
        end_line=None,
        severity=Severity.WARNING,
        category="simplicity",
        title="Unused helper",
        body="Dead helper added in diff.",
        confidence=0.9,
        existing_code="def unused(): pass",
    )
    kept = await self_critique(critic_llm, [draft], indexing_llm=critic_llm)
    assert len(kept) == 1
    assert "anti-tug-of-war" in captured[0]
    assert "For `simplicity` comments" in captured[0]
    assert "speculative guards" in captured[0]
