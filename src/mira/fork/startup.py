"""Fork background jobs started with the webhook server (hooked from platforms/server.py)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)


def _spawn(coro: Coroutine[Any, Any, Any], name: str) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro, name=name)
    task.add_done_callback(
        lambda t: (
            logger.warning("%s failed: %s", name, t.exception())
            if not t.cancelled() and t.exception()
            else None
        )
    )
    return task


def start_background_tasks(
    app_auth: Any = None, *, bot_name: str = "miracodeai"
) -> list[asyncio.Task[Any]]:
    """Start fork-only startup jobs; the server cancels the returned tasks on shutdown."""
    from mira.config import load_config
    from mira.fork.stage_routing import is_t3_provider

    started_at = datetime.now(UTC)
    try:
        config = load_config()
    except Exception as exc:
        logger.warning("Fork startup jobs skipped, config failed to load: %s", exc)
        return []

    from mira.fork.ci_wait_store import resume_pending_waits
    from mira.fork.review_catchup import run_catchup_coordinator

    tasks: list[asyncio.Task[Any]] = [
        _spawn(resume_pending_waits(app_auth), "Auto-merge CI wait resume"),
        _spawn(
            run_catchup_coordinator(app_auth, bot_name=bot_name),
            "Missed PR catch-up coordinator",
        ),
    ]
    if is_t3_provider(config.llm.provider):
        from mira.llm.t3code.provider import sweep_orphan_threads

        tasks.append(
            _spawn(
                sweep_orphan_threads(config.llm.t3code, started_at=started_at),
                "T3 Code leftover thread sweep",
            )
        )
        from mira.fork.model_updates import warn_about_model_updates_forever

        tasks.append(_spawn(warn_about_model_updates_forever(), "Newer model check"))
    return tasks
