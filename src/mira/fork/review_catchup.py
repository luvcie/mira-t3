"""Event-driven missed-PR catch-up without periodic GitHub polling.

Handles three real-world gaps for self-hosted / laptop Mira deployments:
1. Machine was off or asleep when GitHub sent a webhook -> replays failed
   GitHub App webhook deliveries via ``GET /app/hook/deliveries`` and
   ``POST /app/hook/deliveries/{id}/attempts`` on startup and system wake.
2. Mira restarted/crashed right after returning 200 OK -> persists accepted
   PR review jobs in ``_app_db`` (``fork.pending_reviews``) and resumes any
   unfinished ones on startup.
3. Mira started or received a webhook before T3 Code was open -> waits locally
   for T3 Code's endpoint to accept connections, then drains pending reviews
   and replays missed deliveries once.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from functools import partial
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

PENDING_REVIEWS_KEY = "fork.pending_reviews"
REDELIVERED_GUIDS_KEY = "fork.redelivered_guids"

_PENDING_MAX_AGE_SECONDS = 72 * 3600
_PENDING_MAX_ATTEMPTS = 3
_DELIVERY_MAX_AGE_SECONDS = 72 * 3600
_DELIVERY_MAX_ATTEMPTS = 3
_DELIVERY_REDELIVER_COOLDOWN_SECONDS = 600.0
_DELIVERY_MAX_PER_PASS = 25
_DELIVERY_SPACING_SECONDS = 0.25

_STARTUP_SETTLE_SECONDS = 3.0
_WAKE_CHECK_INTERVAL_SECONDS = 30.0
_WAKE_JUMP_THRESHOLD_SECONDS = 60.0
_T3_WAIT_INTERVAL_SECONDS = 10.0
_T3_ONLINE_SETTLE_SECONDS = 1.0

# Only replay events Mira's GitHub webhook dispatcher actually handles.
# Maps event name -> allowed actions (None means any/no action).
_REPLAYABLE_EVENTS: dict[str, frozenset[str] | None] = {
    "pull_request": frozenset({"opened", "reopened", "synchronize", "ready_for_review", "closed"}),
    "issue_comment": frozenset({"created"}),
    "pull_request_review_comment": frozenset({"created"}),
    "pull_request_review": frozenset({"submitted"}),
    "push": None,
    "repository": frozenset({"renamed"}),
    "installation": frozenset({"created", "deleted"}),
    "installation_repositories": frozenset({"added", "removed"}),
}

_store_lock = threading.Lock()
_coordinator_active = False
_wakeup_event: asyncio.Event | None = None
_wakeup_loop: asyncio.AbstractEventLoop | None = None
_pending_reason: str = ""


def _db() -> Any:
    from mira.dashboard.api import _app_db

    return _app_db


def _github_api_url() -> str:
    return os.environ.get("MIRA_GITHUB_API_URL", "https://api.github.com").rstrip("/")


def pending_key(platform: str, owner: str, repo: str, number: int) -> str:
    return f"{platform}:{owner}/{repo}#{number}".lower()


def _load_json_setting(key: str) -> dict[str, Any]:
    db = _db()
    if db is None:
        return {}
    try:
        data = json.loads(db.get_setting(key) or "{}")
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_setting(key: str, data: dict[str, Any]) -> None:
    db = _db()
    if db is not None:
        db.set_setting(key, json.dumps(data))


def load_pending_reviews() -> dict[str, dict[str, Any]]:
    with _store_lock:
        raw = _load_json_setting(PENDING_REVIEWS_KEY)
        return {k: dict(v) for k, v in raw.items() if isinstance(v, dict)}


def enqueue_pending_review(
    *,
    platform: str,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_sha: str,
    head_branch: str = "",
    pr_title: str = "",
    is_private: bool = False,
    bot_name: str = "miracodeai",
    installation_id: int = 0,
    now: float | None = None,
) -> None:
    """Persist an accepted PR review before 200 OK so restarts or offline T3 never lose it."""
    if not (platform and owner and repo and number > 0 and pr_url):
        return
    key = pending_key(platform, owner, repo, number)
    ts = time.time() if now is None else now
    try:
        with _store_lock:
            entries = _load_json_setting(PENDING_REVIEWS_KEY)
            existing = entries.get(key)
            same_sha = isinstance(existing, dict) and existing.get("head_sha") == head_sha
            entries[key] = {
                "platform": platform,
                "owner": owner,
                "repo": repo,
                "number": int(number),
                "pr_url": pr_url,
                "head_sha": head_sha,
                "head_branch": head_branch,
                "pr_title": pr_title,
                "is_private": bool(is_private),
                "bot_name": bot_name,
                "installation_id": int(installation_id or 0),
                "queued_at": ts,
                "attempts": int(existing.get("attempts", 0)) if same_sha else 0,
            }
            _write_json_setting(PENDING_REVIEWS_KEY, entries)
    except Exception as exc:
        logger.warning("Could not persist pending review for %s: %s", key, exc)


def ensure_pending_review(
    *,
    platform: str,
    owner: str,
    repo: str,
    number: int,
    pr_url: str,
    head_sha: str,
    head_branch: str = "",
    pr_title: str = "",
    is_private: bool = False,
    bot_name: str = "miracodeai",
) -> None:
    """Persist a pending review if missing, preserving any stored installation_id."""
    if not (platform and owner and repo and number > 0 and pr_url):
        return
    key = pending_key(platform, owner, repo, number)
    try:
        with _store_lock:
            entries = _load_json_setting(PENDING_REVIEWS_KEY)
            existing = entries.get(key)
            if isinstance(existing, dict):
                if head_sha and existing.get("head_sha") != head_sha:
                    existing["head_sha"] = head_sha
                    existing["attempts"] = 0
                    existing["queued_at"] = time.time()
                    _write_json_setting(PENDING_REVIEWS_KEY, entries)
                return
            entries[key] = {
                "platform": platform,
                "owner": owner,
                "repo": repo,
                "number": int(number),
                "pr_url": pr_url,
                "head_sha": head_sha,
                "head_branch": head_branch,
                "pr_title": pr_title,
                "is_private": bool(is_private),
                "bot_name": bot_name,
                "installation_id": 0,
                "queued_at": time.time(),
                "attempts": 0,
            }
            _write_json_setting(PENDING_REVIEWS_KEY, entries)
    except Exception as exc:
        logger.warning("Could not ensure pending review for %s: %s", key, exc)


def clear_pending_review(
    platform: str,
    owner: str,
    repo: str,
    number: int,
    *,
    head_sha: str = "",
) -> None:
    """Remove a pending review unless a newer commit SHA has already superseded it."""
    key = pending_key(platform, owner, repo, number)
    try:
        with _store_lock:
            entries = _load_json_setting(PENDING_REVIEWS_KEY)
            existing = entries.get(key)
            if not isinstance(existing, dict):
                return
            stored_sha = str(existing.get("head_sha") or "")
            if head_sha and stored_sha and stored_sha != head_sha:
                return
            entries.pop(key, None)
            _write_json_setting(PENDING_REVIEWS_KEY, entries)
    except Exception as exc:
        logger.warning("Could not clear pending review for %s: %s", key, exc)


def _increment_pending_attempt(key: str, *, expected_sha: str, new_sha: str = "") -> None:
    try:
        with _store_lock:
            entries = _load_json_setting(PENDING_REVIEWS_KEY)
            existing = entries.get(key)
            if not isinstance(existing, dict):
                return
            if expected_sha and existing.get("head_sha") not in ("", expected_sha):
                return
            existing["attempts"] = int(existing.get("attempts", 0)) + 1
            if new_sha:
                existing["head_sha"] = new_sha
            _write_json_setting(PENDING_REVIEWS_KEY, entries)
    except Exception as exc:
        logger.warning("Could not update attempt count for %s: %s", key, exc)


def _drop_pending_key(key: str, *, expected_sha: str = "") -> None:
    try:
        with _store_lock:
            entries = _load_json_setting(PENDING_REVIEWS_KEY)
            existing = entries.get(key)
            if not isinstance(existing, dict):
                return
            stored_sha = str(existing.get("head_sha") or "")
            if expected_sha and stored_sha and stored_sha != expected_sha:
                return
            entries.pop(key, None)
            _write_json_setting(PENDING_REVIEWS_KEY, entries)
    except Exception as exc:
        logger.warning("Could not drop pending review %s: %s", key, exc)


def is_coordinator_active() -> bool:
    """Return True while the live server's catch-up coordinator is running."""
    return _coordinator_active


def notify_pending_work(reason: str = "pending") -> None:
    """Wake the catch-up coordinator (safe to call from any coroutine or thread)."""
    global _pending_reason
    _pending_reason = reason
    event = _wakeup_event
    loop = _wakeup_loop
    if event is None or loop is None:
        return
    with suppress(RuntimeError):
        loop.call_soon_threadsafe(event.set)


async def is_t3_reachable(endpoint: str, *, timeout: float = 2.0) -> bool:
    """Lightweight TCP reachability check for T3 Code's endpoint (no MCP session created)."""
    parsed = urlparse(endpoint)
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        _reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port),
            timeout=timeout,
        )
    except (OSError, TimeoutError):
        return False
    writer.close()
    with suppress(Exception):
        await writer.wait_closed()
    return True


def is_t3_unreachable_error(exc: BaseException) -> bool:
    """Return True if an exception (or its cause chain) indicates T3 Code is offline."""
    from mira.llm.t3code.client import T3CodeMcpError

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, T3CodeMcpError) and cur.error_code == "unreachable":
            return True
        if (
            getattr(cur, "code", None) == "t3code_mcp_error"
            and "cannot reach t3 code" in str(cur).lower()
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


async def should_defer_review_for_offline_t3(config: Any) -> bool:
    """Return True when live server should defer a review because T3 Code is closed."""
    if not is_coordinator_active():
        return False
    from mira.fork.stage_routing import is_t3_provider

    if not is_t3_provider(config.llm.provider):
        return False
    return not await is_t3_reachable(config.llm.t3code.endpoint)


def _parse_iso_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)).timestamp()


def _is_replayable_event(event: Any, action: Any) -> bool:
    if not isinstance(event, str) or event not in _REPLAYABLE_EVENTS:
        return False
    allowed = _REPLAYABLE_EVENTS[event]
    if allowed is None:
        return True
    return action is None or (isinstance(action, str) and action in allowed)


def _is_retriable_delivery_status(status_code: Any) -> bool:
    if status_code is None:
        return True
    if isinstance(status_code, bool) or not isinstance(status_code, int):
        return False
    return status_code == 0 or status_code in (408, 429) or status_code >= 500


def select_failed_deliveries(
    deliveries: list[dict[str, Any]],
    *,
    now: float | None = None,
    max_age_seconds: float = _DELIVERY_MAX_AGE_SECONDS,
    max_attempts: int = _DELIVERY_MAX_ATTEMPTS,
    recent_redeliveries: dict[str, float] | None = None,
    cooldown_seconds: float = _DELIVERY_REDELIVER_COOLDOWN_SECONDS,
    max_per_pass: int = _DELIVERY_MAX_PER_PASS,
) -> list[dict[str, Any]]:
    """Select failed, unrecovered, retriable GitHub App webhook deliveries to replay.

    Groups attempts by ``guid`` so an event that already succeeded on any attempt
    (or already hit ``max_attempts`` failures) is never replayed.
    """
    now_ts = time.time() if now is None else now
    cooldown_map = recent_redeliveries or {}

    by_guid: dict[str, list[dict[str, Any]]] = {}
    for item in deliveries:
        if not isinstance(item, dict):
            continue
        guid = item.get("guid")
        delivery_id = item.get("id")
        if not isinstance(guid, str) or not guid or not isinstance(delivery_id, int):
            continue
        by_guid.setdefault(guid, []).append(item)

    selected: list[tuple[float, int, dict[str, Any]]] = []
    for guid, attempts in by_guid.items():
        if any(
            isinstance(a.get("status_code"), int) and 200 <= a["status_code"] < 300
            for a in attempts
        ):
            continue
        if len(attempts) >= max_attempts:
            continue
        last_redelivered = cooldown_map.get(guid)
        if (
            isinstance(last_redelivered, (int, float))
            and (now_ts - last_redelivered) < cooldown_seconds
        ):
            continue

        latest = max(
            attempts,
            key=lambda a: (_parse_iso_ts(a.get("delivered_at")) or 0.0, int(a["id"])),
        )
        if not _is_replayable_event(latest.get("event"), latest.get("action")):
            continue
        if not _is_retriable_delivery_status(latest.get("status_code")):
            continue
        delivered_ts = _parse_iso_ts(latest.get("delivered_at"))
        if delivered_ts is not None and (now_ts - delivered_ts) > max_age_seconds:
            continue
        selected.append((delivered_ts or 0.0, int(latest["id"]), latest))

    # Chronological (oldest-first) so PR opened arrives before later synchronize commits.
    selected.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in selected[:max_per_pass]]


def _load_recent_redeliveries(now_ts: float) -> dict[str, float]:
    with _store_lock:
        raw = _load_json_setting(REDELIVERED_GUIDS_KEY)
        return {
            str(k): float(v)
            for k, v in raw.items()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and (now_ts - float(v)) <= _DELIVERY_MAX_AGE_SECONDS
        }


def _record_redelivered_guid(guid: str, now_ts: float) -> None:
    try:
        with _store_lock:
            raw = _load_json_setting(REDELIVERED_GUIDS_KEY)
            pruned = {
                str(k): float(v)
                for k, v in raw.items()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and (now_ts - float(v)) <= _DELIVERY_MAX_AGE_SECONDS
            }
            pruned[guid] = now_ts
            _write_json_setting(REDELIVERED_GUIDS_KEY, pruned)
    except Exception as exc:
        logger.debug("Could not persist redelivered GUID %s: %s", guid, exc)


async def _should_skip_pr_delivery(
    app_auth: Any,
    delivery_id: int,
    *,
    http: httpx.AsyncClient,
    jwt_headers: dict[str, str],
    seen_prs: set[tuple[str, str, int]],
    config: Any,
) -> tuple[bool, tuple[str, str, int] | None]:
    """Inspect a failed ``pull_request`` delivery before replaying it.

    Returns ``(should_skip, pr_key)``. Skips deliveries whose PR is already
    closed/merged, draft, already reviewed at its current head SHA, or already
    covered by a newer failed delivery in the same catch-up pass.
    """
    api_url = _github_api_url()
    detail_resp = await http.get(
        f"{api_url}/app/hook/deliveries/{delivery_id}",
        headers=jwt_headers,
    )
    if detail_resp.status_code != 200:
        return False, None
    detail = detail_resp.json()
    req_payload = (detail.get("request") or {}).get("payload")
    if not isinstance(req_payload, dict):
        return False, None

    repo_obj = req_payload.get("repository") or {}
    owner = str((repo_obj.get("owner") or {}).get("login") or "")
    repo = str(repo_obj.get("name") or "")
    pr_obj = req_payload.get("pull_request") or {}
    number = int(pr_obj.get("number") or 0)
    if not (owner and repo and number > 0):
        return False, None

    pr_key = (owner.lower(), repo.lower(), number)
    if pr_key in seen_prs:
        return True, pr_key

    payload_sha = str((pr_obj.get("head") or {}).get("sha") or "")
    db = _db()
    if db is not None and payload_sha:
        try:
            if db.get_last_reviewed_sha("github", owner, repo, number) == payload_sha:
                return True, pr_key
        except Exception:
            pass

    inst_id = int((req_payload.get("installation") or {}).get("id") or 0)
    try:
        if inst_id <= 0:
            inst_id = await _resolve_installation_id(app_auth, owner, repo, http=http)
        token = await app_auth.get_installation_token(inst_id)
        pr_resp = await http.get(
            f"{api_url}/repos/{owner}/{repo}/pulls/{number}",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
            follow_redirects=True,
        )
    except Exception:
        return False, pr_key

    if pr_resp.status_code == 404:
        return True, pr_key
    if pr_resp.status_code != 200:
        return False, pr_key

    live_pr = pr_resp.json()
    if live_pr.get("state") != "open":
        return True, pr_key
    if bool(live_pr.get("draft")) and not config.review.review_drafts:
        return True, pr_key
    live_sha = str((live_pr.get("head") or {}).get("sha") or "")
    if db is not None and live_sha:
        try:
            if db.get_last_reviewed_sha("github", owner, repo, number) == live_sha:
                return True, pr_key
        except Exception:
            pass
    return False, pr_key


async def replay_failed_github_deliveries(
    app_auth: Any,
    *,
    client: httpx.AsyncClient | None = None,
    now: float | None = None,
    spacing_seconds: float = _DELIVERY_SPACING_SECONDS,
) -> int:
    """Ask GitHub to redeliver recent failed webhook deliveries for this GitHub App."""
    if app_auth is None or not hasattr(app_auth, "_generate_jwt"):
        return 0
    from mira.config import load_config

    now_ts = time.time() if now is None else now
    api_url = _github_api_url()
    headers = {
        "Authorization": f"Bearer {app_auth._generate_jwt()}",
        "Accept": "application/vnd.github+json",
    }

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0)
    try:
        resp = await http.get(f"{api_url}/app/hook/deliveries?per_page=100", headers=headers)
        if resp.status_code != 200:
            logger.debug("Could not list GitHub App webhook deliveries (HTTP %d)", resp.status_code)
            return 0
        payload = resp.json()
        if not isinstance(payload, list):
            return 0

        recent = _load_recent_redeliveries(now_ts)
        candidates = select_failed_deliveries(payload, now=now_ts, recent_redeliveries=recent)
        if not candidates:
            return 0

        config = load_config()
        # Filter stale/closed/already-reviewed PR deliveries newest-first so only
        # the latest open unreviewed delivery per PR is replayed.
        seen_prs: set[tuple[str, str, int]] = set()
        to_replay: list[dict[str, Any]] = []
        for item in reversed(candidates):
            delivery_id = int(item["id"])
            guid = str(item["guid"])
            if item.get("event") == "pull_request" and item.get("action") != "closed":
                skip, pr_key = await _should_skip_pr_delivery(
                    app_auth,
                    delivery_id,
                    http=http,
                    jwt_headers=headers,
                    seen_prs=seen_prs,
                    config=config,
                )
                if pr_key is not None:
                    seen_prs.add(pr_key)
                if skip:
                    _record_redelivered_guid(guid, now_ts)
                    logger.info(
                        "Skipping stale GitHub webhook delivery %d (%s/%s)",
                        delivery_id,
                        item.get("event"),
                        item.get("action") or "-",
                    )
                    continue
            to_replay.append(item)
        to_replay.reverse()

        replayed = 0
        for item in to_replay:
            delivery_id = int(item["id"])
            guid = str(item["guid"])
            post_resp = await http.post(
                f"{api_url}/app/hook/deliveries/{delivery_id}/attempts",
                headers=headers,
            )
            if post_resp.status_code in (200, 201, 202, 204):
                _record_redelivered_guid(guid, now_ts)
                replayed += 1
                logger.info(
                    "Replayed missed GitHub webhook delivery %d (%s/%s)",
                    delivery_id,
                    item.get("event"),
                    item.get("action") or "-",
                )
            else:
                logger.warning(
                    "Failed to redeliver GitHub webhook %d (HTTP %d)",
                    delivery_id,
                    post_resp.status_code,
                )
            if spacing_seconds > 0 and replayed < len(to_replay):
                await asyncio.sleep(spacing_seconds)
        return replayed
    except Exception as exc:
        logger.warning("GitHub failed-delivery replay skipped: %s", exc)
        return 0
    finally:
        if owns_client:
            await http.aclose()


async def _resolve_installation_id(
    app_auth: Any, owner: str, repo: str, *, http: httpx.AsyncClient
) -> int:
    api_url = _github_api_url()
    resp = await http.get(
        f"{api_url}/repos/{owner}/{repo}/installation",
        headers={
            "Authorization": f"Bearer {app_auth._generate_jwt()}",
            "Accept": "application/vnd.github+json",
        },
        follow_redirects=True,
    )
    resp.raise_for_status()
    return int(resp.json()["id"])


async def drain_pending_reviews(
    app_auth: Any,
    *,
    bot_name: str = "miracodeai",
    client: httpx.AsyncClient | None = None,
    now: float | None = None,
) -> int:
    """Resume PR reviews that were persisted before a restart or while T3 Code was offline."""
    from mira.config import load_config
    from mira.platforms.github.webhook import PAUSE_LABEL
    from mira.platforms.handlers import run_pr_review
    from mira.platforms.mentions import mention_names
    from mira.providers import create_provider

    entries = load_pending_reviews()
    if not entries or app_auth is None:
        return 0

    now_ts = time.time() if now is None else now
    config = load_config()
    api_url = _github_api_url()
    db = _db()
    drained = 0

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=20.0)
    try:
        for key, entry in entries.items():
            platform = str(entry.get("platform") or "")
            owner = str(entry.get("owner") or "")
            repo = str(entry.get("repo") or "")
            stored_sha = str(entry.get("head_sha") or "")
            try:
                number = int(entry.get("number") or 0)
                queued_at = float(entry.get("queued_at") or 0.0)
                attempts = int(entry.get("attempts") or 0)
            except (TypeError, ValueError):
                _drop_pending_key(key)
                continue

            if platform != "github" or not (owner and repo and number > 0):
                continue
            if (now_ts - queued_at) > _PENDING_MAX_AGE_SECONDS or attempts >= _PENDING_MAX_ATTEMPTS:
                _drop_pending_key(key, expected_sha=stored_sha)
                continue

            try:
                inst_id = int(entry.get("installation_id") or 0)
                if inst_id <= 0:
                    inst_id = await _resolve_installation_id(app_auth, owner, repo, http=http)
                token = await app_auth.get_installation_token(inst_id)
                pr_resp = await http.get(
                    f"{api_url}/repos/{owner}/{repo}/pulls/{number}",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json",
                    },
                    follow_redirects=True,
                )
                if pr_resp.status_code == 404:
                    _drop_pending_key(key, expected_sha=stored_sha)
                    continue
                pr_resp.raise_for_status()
                pr = pr_resp.json()
            except Exception as exc:
                logger.warning("Could not refresh pending PR %s: %s", key, exc)
                continue

            if pr.get("state") != "open":
                _drop_pending_key(key, expected_sha=stored_sha)
                continue
            if bool(pr.get("draft")) and not config.review.review_drafts:
                _drop_pending_key(key, expected_sha=stored_sha)
                continue

            base_repo = (pr.get("base") or {}).get("repo") or {}
            cur_owner = str((base_repo.get("owner") or {}).get("login") or owner)
            cur_repo = str(base_repo.get("name") or repo)
            cur_sha = str((pr.get("head") or {}).get("sha") or stored_sha)
            cur_branch = str((pr.get("head") or {}).get("ref") or entry.get("head_branch") or "")
            cur_title = str(pr.get("title") or entry.get("pr_title") or "")
            cur_url = str(
                pr.get("html_url")
                or entry.get("pr_url")
                or f"https://github.com/{cur_owner}/{cur_repo}/pull/{number}"
            )
            is_private = bool(base_repo.get("private", entry.get("is_private", False)))
            effective_bot = str(entry.get("bot_name") or bot_name)

            # Respect pause label and @bot ignore added while offline.
            pr_labels = pr.get("labels") or []
            if any(isinstance(lbl, dict) and lbl.get("name") == PAUSE_LABEL for lbl in pr_labels):
                _drop_pending_key(key, expected_sha=stored_sha)
                continue
            pr_body = str(pr.get("body") or "")
            names = mention_names(effective_bot, await app_auth.get_bot_identity())
            if any(
                re.search(rf"@{re.escape(n)}[ \t]+ignore\b", pr_body, re.IGNORECASE) for n in names
            ):
                _drop_pending_key(key, expected_sha=stored_sha)
                continue

            if db is not None and cur_sha:
                try:
                    last_sha = db.get_last_reviewed_sha("github", cur_owner, cur_repo, number)
                except Exception:
                    last_sha = ""
                if last_sha == cur_sha:
                    _drop_pending_key(key, expected_sha=stored_sha)
                    continue

            from mira.core.review_status import tracker as review_tracker

            repo_full_lower = f"{cur_owner}/{cur_repo}".lower()
            if any(
                j.repo.lower() == repo_full_lower
                and j.pr_number == number
                and (not cur_sha or not j.head_sha or j.head_sha == cur_sha)
                for j in review_tracker.get_active()
            ):
                continue

            if await should_defer_review_for_offline_t3(config):
                logger.info(
                    "T3 Code went offline during catch-up; pausing remaining pending reviews"
                )
                notify_pending_work("t3_offline")
                break

            _increment_pending_attempt(key, expected_sha=stored_sha, new_sha=cur_sha)
            provider = create_provider("github", partial(app_auth.get_installation_token, inst_id))
            logger.info("Resuming pending review for %s (%s)", cur_url, cur_sha[:8] or "head")
            try:
                await run_pr_review(
                    provider,
                    cur_owner,
                    cur_repo,
                    number,
                    cur_url,
                    is_private,
                    effective_bot,
                    platform="github",
                    pr_title=cur_title,
                    head_sha=cur_sha,
                    head_branch=cur_branch,
                )
                # If the repo was renamed, also clear the old key.
                if (cur_owner, cur_repo) != (owner, repo):
                    _drop_pending_key(key, expected_sha=cur_sha or stored_sha)
                drained += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if (cur_owner, cur_repo) != (owner, repo) and not is_t3_unreachable_error(exc):
                    _drop_pending_key(key, expected_sha=cur_sha or stored_sha)
                logger.warning("Pending review resume failed for %s: %s", cur_url, exc)
    finally:
        if owns_client:
            await http.aclose()
    return drained


async def _wait_for_backend_ready(
    *,
    wait_interval: float = _T3_WAIT_INTERVAL_SECONDS,
    online_settle: float = _T3_ONLINE_SETTLE_SECONDS,
) -> None:
    """Wait locally until T3 Code's endpoint accepts connections (no-op for other providers)."""
    from mira.config import load_config
    from mira.fork.stage_routing import is_t3_provider

    waited = False
    while True:
        try:
            config = load_config()
        except Exception:
            return
        if not is_t3_provider(config.llm.provider):
            return
        if await is_t3_reachable(config.llm.t3code.endpoint):
            if waited:
                logger.info(
                    "T3 Code is online at %s; running deferred catch-up", config.llm.t3code.endpoint
                )
                if online_settle > 0:
                    await asyncio.sleep(online_settle)
            return
        if not waited:
            logger.info(
                "T3 Code is offline at %s; waiting locally before running PR catch-up",
                config.llm.t3code.endpoint,
            )
            waited = True
        await asyncio.sleep(wait_interval)


async def run_catchup_once(
    app_auth: Any,
    *,
    bot_name: str = "miracodeai",
    reason: str = "startup",
) -> tuple[int, int]:
    """Wait for backend readiness, then replay missed deliveries and drain pending reviews."""
    await _wait_for_backend_ready()
    replayed = await replay_failed_github_deliveries(app_auth)
    drained = await drain_pending_reviews(app_auth, bot_name=bot_name)
    if replayed or drained:
        logger.info(
            "PR catch-up (%s) complete: replayed=%d delivery(s), resumed=%d pending review(s)",
            reason,
            replayed,
            drained,
        )
    return replayed, drained


async def _sleep_jump_watcher(
    *,
    check_interval: float = _WAKE_CHECK_INTERVAL_SECONDS,
    jump_threshold: float = _WAKE_JUMP_THRESHOLD_SECONDS,
) -> None:
    """Detect OS suspend/resume via local wall-clock jump (zero network traffic)."""
    last_wall = time.time()
    while True:
        await asyncio.sleep(check_interval)
        now_wall = time.time()
        elapsed = now_wall - last_wall
        last_wall = now_wall
        if elapsed >= check_interval + jump_threshold:
            logger.info(
                "System wake detected (wall clock jumped %.0fs); triggering PR catch-up",
                elapsed,
            )
            notify_pending_work("wake")


async def run_catchup_coordinator(
    app_auth: Any,
    *,
    bot_name: str = "miracodeai",
    startup_delay: float = _STARTUP_SETTLE_SECONDS,
) -> None:
    """Event-driven catch-up coordinator: runs on startup, OS wake, and deferred work."""
    global _coordinator_active, _wakeup_event, _wakeup_loop, _pending_reason

    loop = asyncio.get_running_loop()
    event = asyncio.Event()
    _wakeup_loop = loop
    _wakeup_event = event
    _coordinator_active = True

    wake_task = asyncio.create_task(_sleep_jump_watcher(), name="System wake watcher")
    try:
        if startup_delay > 0:
            await asyncio.sleep(startup_delay)
        _pending_reason = "startup"
        event.set()
        while True:
            await event.wait()
            await _wait_for_backend_ready()
            event.clear()
            reason = _pending_reason or "wakeup"
            _pending_reason = ""
            try:
                await run_catchup_once(app_auth, bot_name=bot_name, reason=reason)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("PR catch-up (%s) failed: %s", reason, exc)
    finally:
        _coordinator_active = False
        if _wakeup_event is event:
            _wakeup_event = None
            _wakeup_loop = None
        wake_task.cancel()
        with suppress(asyncio.CancelledError):
            await wake_task
