"""Warn when T3 Code offers a newer version of a model Mira is pinned to.

Pins are model specs such as ``codex::gpt-6.2-astra``. A catalog model is "newer" when
it comes from the same provider instance, has the same name apart from its version
numbers (``gpt-*-astra``), and a higher version (``6.3`` > ``6.2``).
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

CHECK_INTERVAL_SECONDS = 24 * 3600
_VERSION_TOKEN = re.compile(r"v?(\d+(?:\.\d+)*)")


def _line_and_version(model_id: str) -> tuple[tuple[str, ...], tuple[int, ...]]:
    line: list[str] = []
    version: list[int] = []
    # Date stamps (2026-12-01, 20261201) mark builds, not versions.
    normalized = re.sub(r"[-_]\d{4}[-_]\d{2}[-_]\d{2}(?=[-_/]|$)", "", model_id.strip().lower())
    for token in re.split(r"[-_/]", normalized):
        match = _VERSION_TOKEN.fullmatch(token)
        if match is None:
            line.append(token)
        elif not re.fullmatch(r"\d{6,}", match.group(1)):
            version.extend(int(part) for part in match.group(1).split("."))
    return tuple(line), tuple(version)


def newer_models(pinned: list[str], available: list[str]) -> dict[str, str]:
    """Map each pinned spec to the newest available spec of the same model line."""
    from mira.llm.t3code.models import parse_t3code_model_spec

    catalog: dict[tuple[str, tuple[str, ...]], tuple[tuple[int, ...], str]] = {}
    for spec in available:
        parsed = parse_t3code_model_spec(spec)
        if not parsed.provider_instance_id or not parsed.model:
            continue
        line, version = _line_and_version(parsed.model)
        key = (parsed.provider_instance_id, line)
        if version and (key not in catalog or version > catalog[key][0]):
            catalog[key] = (version, spec)

    updates: dict[str, str] = {}
    for spec in dict.fromkeys(p for p in pinned if p):
        parsed = parse_t3code_model_spec(spec)
        if not parsed.provider_instance_id or not parsed.model:
            continue
        line, version = _line_and_version(parsed.model)
        best = catalog.get((parsed.provider_instance_id, line))
        if version and best is not None and best[0] > version:
            updates[spec] = best[1]
    return updates


def pinned_model_specs(effective_llm: Any, routing: dict[str, str]) -> list[str]:
    """Every model spec Mira may run: stage routes, fallback chain and cross-model pool."""
    t3 = effective_llm.t3code
    specs = [s for s in routing.values() if s]
    if t3.fallback.enabled:
        specs += list(t3.fallback.targets)
    pool = t3.cross_model
    for candidate in [pool.default_target, *pool.candidates, *pool.light_candidates]:
        if candidate is not None:
            specs.append(f"{candidate.provider}::{candidate.model}")
    return specs


async def find_model_updates() -> dict[str, str]:
    """Compare Mira's pinned models with T3 Code's live catalog."""
    from mira.config import load_config
    from mira.dashboard.models_config import _load_t3_dashboard_overrides
    from mira.llm.t3code.models import T3CodeTargetRoute, format_t3code_model_spec
    from mira.llm.t3code.provider import T3CodeProvider

    config = load_config()
    effective_llm, db_routing = _load_t3_dashboard_overrides(config.llm, use_dashboard=True)
    routing: dict[str, str] = {
        stage: route.to_model_spec() or "" for stage, route in effective_llm.t3code.routing.items()
    }
    for stage, value in db_routing.items():
        if isinstance(value, str) and value.strip():
            routing[stage] = value.strip()
        elif isinstance(value, dict):
            try:
                routing[stage] = T3CodeTargetRoute.model_validate(value).to_model_spec() or ""
            except Exception:
                continue
    snapshot = await asyncio.wait_for(
        T3CodeProvider(effective_llm).discover_capabilities(), timeout=15.0
    )
    available = [
        format_t3code_model_spec(prov.provider_instance_id, model.id)
        for prov in snapshot.available_providers()
        for model in prov.models
    ]
    return newer_models(pinned_model_specs(effective_llm, routing), available)


async def warn_about_model_updates_forever() -> None:
    """Log a warning for each outdated pin at startup, then once a day."""
    while True:
        try:
            for pinned, newer in (await find_model_updates()).items():
                logger.warning(
                    "Newer model available: %s is pinned but T3 Code offers %s", pinned, newer
                )
        except Exception as exc:
            logger.info("Model update check skipped: %s", exc)
        await asyncio.sleep(CHECK_INTERVAL_SECONDS)
