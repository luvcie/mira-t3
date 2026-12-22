"""Per-stage model routing and cross-model selection for reviews (fork feature).

Kept out of upstream modules so syncing with miracodeai/mira stays conflict-light.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from mira.fork.t3_routes import _T3_PROVIDER_ALIASES

logger = logging.getLogger(__name__)


def is_t3_provider(provider: Any) -> bool:
    return isinstance(provider, str) and provider.strip().lower() in _T3_PROVIDER_ALIASES


def apply_stage_override(stage_cfg: Any, candidate: Any) -> Any:
    """Apply a cross-model candidate target onto a resolved stage LLMConfig."""
    effort = None if candidate.reasoning_effort == "off" else candidate.reasoning_effort
    updates: dict[str, Any] = {
        "model": candidate.to_model_spec(),
        "reasoning_effort": effort,
        "review_reasoning_effort": effort,
        "t3code_options": dict(candidate.options),
    }
    return stage_cfg.model_copy(update=updates)


def has_stage_route(config: Any, stage: str, *, use_dashboard: bool = True) -> bool:
    """Return True if a dedicated stage route is set in YAML or dashboard DB."""
    if (
        stage == "verification"
        and isinstance(config.llm.verification_model, str)
        and config.llm.verification_model.strip()
    ):
        return True
    if (
        stage == "summary"
        and isinstance(config.llm.summary_model, str)
        and config.llm.summary_model.strip()
    ):
        return True
    if not is_t3_provider(config.llm.provider):
        return False
    if stage in config.llm.t3code.routing:
        return True
    if not use_dashboard:
        return False
    from mira.dashboard.models_config import _load_t3_dashboard_overrides

    _eff, db_routing = _load_t3_dashboard_overrides(config.llm, use_dashboard=True)
    return stage in db_routing


def build_stage_llms(
    config: Any,
    *,
    create_llm: Callable[[Any], Any],
    llm_config_for: Callable[[str, Any], Any],
    stage_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build per-stage LLM providers honoring multi-model routing when configured."""
    overrides = stage_overrides or {}

    def _for_stage(stage: str) -> Any:
        cfg = llm_config_for(stage, config.llm)
        if stage in overrides:
            cfg = apply_stage_override(cfg, overrides[stage])
        return cfg

    llm = create_llm(_for_stage("review"))
    indexing_llm = create_llm(_for_stage("indexing"))
    security_llm = create_llm(_for_stage("security"))

    optional = optional_stage_llms(
        config,
        create_llm=create_llm,
        stage_config=_for_stage,
        stage_overrides=overrides,
    )
    return {
        "llm": llm,
        "indexing_llm": indexing_llm,
        "security_llm": security_llm,
        **optional,
    }


async def resolve_cross_model_stage_overrides(
    config: Any,
    *,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_branch: str = "",
) -> dict[str, Any]:
    """Best-effort cross-model + usage-aware stage override lookup."""
    if not is_t3_provider(config.llm.provider) or not config.llm.t3code.cross_model.enabled:
        return {}
    from mira.llm.t3code.cross_model import resolve_cross_model_overrides

    try:
        return await resolve_cross_model_overrides(
            config.llm.t3code,
            owner=owner,
            repo=repo,
            pr_url=pr_url,
            pr_number=number,
            head_branch=head_branch,
        )
    except Exception as exc:
        logger.warning("Cross-model selection failed for %s (using defaults): %s", pr_url, exc)
        return {}


async def create_stage_llm(
    config: Any,
    stage: str,
    *,
    create_llm: Callable[[Any], Any],
    llm_config_for: Callable[..., Any],
    use_dashboard: bool = True,
    fallback_llm: Any = None,
) -> Any:
    """Create an LLM for a standalone stage, applying usage-aware routing when enabled."""
    override = None
    if (
        is_t3_provider(config.llm.provider)
        and config.llm.t3code.cross_model.enabled
        and stage in config.llm.t3code.cross_model.stages
    ):
        from mira.llm.t3code.cross_model import resolve_usage_stage_override

        try:
            override = await resolve_usage_stage_override(config.llm.t3code, stage)
        except Exception as exc:
            logger.warning(
                "Usage-aware selection failed for stage=%s (using default): %s", stage, exc
            )
    if override is None and fallback_llm is not None:
        return fallback_llm
    stage_cfg = (
        llm_config_for(stage, config.llm)
        if use_dashboard
        else llm_config_for(stage, config.llm, use_dashboard=False)
    )
    if override is not None:
        stage_cfg = apply_stage_override(stage_cfg, override)
    return create_llm(stage_cfg)


def optional_stage_llms(
    config: Any,
    *,
    create_llm: Callable[[Any], Any],
    stage_config: Callable[[str], Any],
    use_dashboard: bool = True,
    stage_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simplicity/verification/summary/dependency LLMs, built when routed or overridden."""
    overrides = stage_overrides or {}
    return {
        f"{stage}_llm": (
            create_llm(stage_config(stage))
            if (stage in overrides or has_stage_route(config, stage, use_dashboard=use_dashboard))
            else None
        )
        for stage in ("simplicity", "verification", "summary", "dependency")
    }


async def prepare_review_stage_llms(
    config: Any,
    *,
    build: Callable[..., dict[str, Any]],
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_branch: str = "",
    provider: Any = None,
    apply_profile: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Apply the review profile and cross-model overrides, then build the stage LLMs.

    With `provider` and no `head_branch`, the PR's head branch is fetched only when
    cross-model selection needs it.
    """
    if apply_profile and isinstance(config.review.profile, str) and config.review.profile.strip():
        from mira.llm.t3code.profiles import apply_review_profile

        config = apply_review_profile(config, config.review.profile)
    cross_model = is_t3_provider(config.llm.provider) and config.llm.t3code.cross_model.enabled
    if cross_model and not head_branch and provider is not None:
        try:
            head_branch = getattr(await provider.get_pr_info(pr_url), "head_branch", "") or ""
        except Exception:
            head_branch = ""
    overrides = await resolve_cross_model_stage_overrides(
        config, owner=owner, repo=repo, number=number, pr_url=pr_url, head_branch=head_branch
    )
    return config, build(config, stage_overrides=overrides)
