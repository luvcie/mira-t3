"""Config models for fork-only features, re-exported from mira.config."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MergeMethod = Literal["repo", "merge", "squash", "rebase", "auto"]


class AutoMergeOverride(BaseModel):
    """Settings one repository replaces in ``auto_merge``; anything left out is inherited."""

    # A typo would otherwise leave the repo on the deployment default without a word.
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    approve: bool | None = None
    approve_message: str | None = None
    request_changes: bool | None = None
    merge: bool | None = None
    merge_authors: list[str] | None = None
    method: MergeMethod | None = None
    min_confidence: int | None = Field(default=None, ge=1, le=5)
    require_walkthrough: bool | None = None
    allow_suggestions: bool | None = None
    allow_forks: bool | None = None
    require_ci_success: bool | None = None
    ci_wait_minutes: int | None = Field(default=None, ge=0, le=240)
    allowed_authors: list[str] | None = None
    block_labels: list[str] | None = None
    exclude_paths: list[str] | None = None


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
    # Submit a "changes requested" review when a review finds blockers, warnings or key issues.
    # Only Mira's next approval clears it, so this needs approve.
    request_changes: bool = False
    merge: bool = True
    # Merge only these authors' PRs and just approve everyone else's. Empty = merge every
    # PR that passes. Written like allowed_authors, which still decides who is eligible.
    merge_authors: list[str] = Field(default_factory=list)
    # auto: squash when commits were pushed after the first Mira review, else merge.
    # repo: the forge's own setting (Forgejo default_merge_style, GitHub's allowed methods).
    method: MergeMethod = "repo"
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
    # Per-repo replacements for the settings above, keyed like ``repos``. They don't add a
    # repo to ``repos``: when that list is set, the repo has to be in it as well.
    overrides: dict[str, AutoMergeOverride] = Field(default_factory=dict)

    @field_validator("overrides")
    @classmethod
    def _normalize_override_keys(
        cls, overrides: dict[str, AutoMergeOverride]
    ) -> dict[str, AutoMergeOverride]:
        cleaned: dict[str, AutoMergeOverride] = {}
        for raw, override in overrides.items():
            scope, sep, rest = raw.strip().lower().rpartition(":")
            forge = scope if sep else "github"
            parts = rest.split("/")
            if (
                forge not in ("github", "forgejo")
                or len(parts) != 2
                or any(not part or part.split() != [part] for part in parts)
            ):
                raise ValueError(
                    "auto_merge.overrides keys must be 'owner/repo' (GitHub) "
                    f"or 'forgejo:owner/repo', got {raw!r}"
                )
            key = f"{forge}:{rest}"
            if key in cleaned:
                raise ValueError(f"auto_merge.overrides names {key!r} twice")
            cleaned[key] = override
        return cleaned

    def for_repo(self, repo_full: str, platform: str) -> AutoMergeConfig:
        """This policy with ``repo_full``'s overrides applied."""
        override = self.overrides.get(f"{platform}:{repo_full.lower()}")
        if override is None:
            return self
        return self.model_copy(update=override.model_dump(exclude_none=True))

    @model_validator(mode="after")
    def _requested_changes_can_be_cleared(self) -> AutoMergeConfig:
        policies = [self]
        for key in self.overrides:
            platform, _, repo_full = key.partition(":")
            policies.append(self.for_repo(repo_full, platform))
        if any(policy.request_changes and not policy.approve for policy in policies):
            raise ValueError("auto_merge.request_changes needs approve: only an approval clears it")
        return self
