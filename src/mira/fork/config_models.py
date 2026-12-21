"""Config models for fork-only features, re-exported from mira.config."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AutoMergeConfig(BaseModel):
    """Deployment-only Greptile-style safe auto-approve and auto-merge policy.

    Strictly opt-in (``enabled: false`` by default) and stripped from untrusted
    per-repository ``.mira.yaml`` overlays so a PR branch can never enable or
    loosen its own merge rules.
    """

    enabled: bool = False
    approve: bool = True
    approve_message: str = (
        "Auto-approved by [Mira](https://miracode.ai/) "
        "({model}, confidence {score}/5, 0 issues found)."
    )
    merge: bool = True
    # auto: squash when commits were pushed after the first Mira review, else merge.
    # repo: the forge's own setting (Forgejo default_merge_style, GitHub's allowed methods).
    method: Literal["repo", "merge", "squash", "rebase", "auto"] = "repo"
    min_confidence: int = Field(default=5, ge=1, le=5)
    require_walkthrough: bool = True
    allow_suggestions: bool = False
    allow_forks: bool = False
    require_ci_success: bool = True
    # Forges auto-merge may act on. Forgejo is opt-in, so a GitHub setup is unchanged.
    platforms: list[Literal["github", "forgejo"]] = Field(default=["github"])
    # Entries without a prefix are GitHub-only; write "forgejo:owner/repo" for Forgejo.
    # allowed_authors works the same way ("forgejo:login").
    repos: list[str] = Field(default_factory=list)
    # When CI is still running after the review, keep re-checking for this long.
    ci_wait_minutes: int = Field(default=30, ge=0, le=240)
    allowed_authors: list[str] = Field(default_factory=list)
    block_labels: list[str] = Field(
        default_factory=lambda: ["do-not-merge", "manual-review", "wip", "mira-paused"]
    )
    exclude_paths: list[str] = Field(
        default_factory=lambda: [
            ".github/workflows/**",
            # Forgejo Actions reads its workflows from these.
            ".forgejo/workflows/**",
            ".gitea/workflows/**",
            ".mira.yaml",
            ".mira.yml",
            "**/migrations/**",
        ]
    )
