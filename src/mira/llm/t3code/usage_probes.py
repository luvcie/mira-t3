"""Built-in Linux usage probes for Codex, Claude, Antigravity, and Grok.

Queries live 5h/weekly quota usage directly on any Linux machine without
requiring a desktop widget or external daemon. Probes only run for buckets
referenced by configured cross-model candidates, scrub Mira secrets from
subprocess environments, run concurrently with strict timeouts, and cache
results in memory.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import shutil
import signal
import tempfile
import time
import weakref
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_CODEX_WHAM_URL = "https://chatgpt.com/backend-api/wham/usage"
_CLAUDE_USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
_CLAUDE_BETA_HEADER = "oauth-2025-04-20"
_MAX_SUBPROCESS_OUTPUT = 1024 * 1024
_MAX_ROLLOUT_FILES = 5
_MAX_ROLLOUT_TAIL_BYTES = 512 * 1024
_MAX_ROLLOUT_AGE_SECONDS = 7 * 86400
_NEGATIVE_CACHE_TTL_SECONDS = 30.0

_AGY_PERIODS = frozenset({"5h", "weekly"})
_AGY_FAMILIES = {
    "gemini": "agy.gemini",
    "gemini models": "agy.gemini",
    "claude and gpt models": "agy.claude",
    "claude/gpt": "agy.claude",
}

# Minimal allowlist of inherited env vars for external CLI subprocesses so
# Mira's GitHub App key, webhook secret, DB URL, and API keys are never exposed.
_SAFE_SUBPROCESS_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TERM",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)


@dataclass(frozen=True)
class BucketUsage:
    """Usage percentages (0..100) for a quota bucket."""

    weekly_percent: float | None = None
    five_hour_percent: float | None = None
    unavailable: bool = False

    @property
    def max_percent(self) -> float | None:
        if self.unavailable:
            return 100.0
        vals = [v for v in (self.weekly_percent, self.five_hour_percent) if v is not None]
        return max(vals) if vals else None

    @property
    def sort_percent(self) -> float:
        """Primary sort key: higher of 5h and weekly usage so neither window burns out."""
        if self.unavailable:
            return 100.0
        pct = self.max_percent
        return pct if pct is not None else 0.0

    @property
    def is_exhausted(self) -> bool:
        """True when the bucket is unavailable or at 100% usage in any window."""
        return self.unavailable or (self.max_percent is not None and self.max_percent >= 100.0)


# In-memory cache: bucket_group -> (fetched_monotonic, ttl, {bucket_key: BucketUsage})
_probe_cache: dict[str, tuple[float, float, dict[str, BucketUsage]]] = {}
_probe_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


def clear_usage_probe_cache() -> None:
    """Clear cached probe results (used by tests and manual refreshes)."""
    _probe_cache.clear()
    _probe_locks.clear()


def _get_group_lock(group: str) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    per_loop = _probe_locks.setdefault(loop, {})
    lock = per_loop.get(group)
    if lock is None:
        lock = asyncio.Lock()
        per_loop[group] = lock
    return lock


def _scrubbed_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _SAFE_SUBPROCESS_ENV_KEYS}
    if extra:
        env.update(extra)
    return env


def _valid_percent(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f) or not (0.0 <= f <= 100.0):
        return None
    return f


def _codex_home(home: Path | None) -> Path:
    if home is not None:
        return home / ".codex"
    env_home = os.environ.get("CODEX_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".codex"


def _parse_codex_wham(payload: Any) -> BucketUsage | None:
    if not isinstance(payload, dict):
        return None
    rl = payload.get("rate_limit")
    if not isinstance(rl, dict):
        return None
    primary = rl.get("primary_window")
    secondary = rl.get("secondary_window")
    five_h = _valid_percent(primary.get("used_percent")) if isinstance(primary, dict) else None
    weekly = _valid_percent(secondary.get("used_percent")) if isinstance(secondary, dict) else None
    if five_h is None and weekly is None:
        return None
    return BucketUsage(weekly_percent=weekly, five_hour_percent=five_h)


def _read_codex_auth(codex_dir: Path) -> tuple[str | None, str | None]:
    auth_path = codex_dir / "auth.json"
    if not auth_path.is_file():
        return None, None
    try:
        creds = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    tokens = creds.get("tokens") if isinstance(creds, dict) else None
    if not isinstance(tokens, dict):
        return None, None
    token = tokens.get("access_token")
    account = tokens.get("account_id")
    if isinstance(token, str) and token and isinstance(account, str) and account:
        return token, account
    return None, None


def _read_codex_rollout_fallback(codex_dir: Path) -> BucketUsage | None:
    sessions_dir = codex_dir / "sessions"
    if not sessions_dir.is_dir():
        return None
    cutoff = time.time() - _MAX_ROLLOUT_AGE_SECONDS
    recent: list[tuple[float, Path]] = []
    try:
        for path in sessions_dir.rglob("*.jsonl"):
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if mtime >= cutoff:
                recent.append((mtime, path))
    except OSError:
        return None
    # Latest sample per window across the newest few files (oldest first, so newer
    # samples win): a primary-only event must not drop a still-valid weekly one.
    latest: dict[str, tuple[Any, float]] = {}
    for mtime, path in sorted(recent)[-_MAX_ROLLOUT_FILES:]:
        try:
            with path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - _MAX_ROLLOUT_TAIL_BYTES))
                raw = fh.read().decode("utf-8", errors="ignore")
        except OSError:
            continue
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            rl = event.get("rate_limits")
            if rl is None and isinstance(event.get("payload"), dict):
                rl = event["payload"].get("rate_limits")
            if not isinstance(rl, dict):
                continue
            ts = _iso_to_epoch(event.get("timestamp")) or mtime
            for key in ("primary", "secondary"):
                if _rollout_window_percent(rl.get(key)) is not None:
                    latest[key] = (rl[key], ts)
    now = time.time()

    def _window(key: str, default_minutes: int) -> float | None:
        if key not in latest:
            return None
        window, ts = latest[key]
        return _rollout_window_percent(
            window, sample_ts=ts, now=now, default_minutes=default_minutes
        )

    five_h = _window("primary", 300)
    weekly = _window("secondary", 10080)
    if five_h is None and weekly is None:
        return None
    return BucketUsage(weekly_percent=weekly, five_hour_percent=five_h)


def _iso_to_epoch(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp()


def _rollout_window_percent(
    window: Any, *, sample_ts: float | None = None, now: float = 0.0, default_minutes: int = 0
) -> float | None:
    """Return a rollout window's used_percent, or None if invalid or (given sample_ts) expired."""
    if not isinstance(window, dict):
        return None
    pct = _valid_percent(window.get("used_percent"))
    if pct is None or sample_ts is None:
        return pct
    resets_at = window.get("resets_at")
    resets_in = window.get("resets_in_seconds")
    minutes = window.get("window_minutes") or default_minutes
    if isinstance(resets_at, (int, float)) and not isinstance(resets_at, bool):
        reset = float(resets_at)
    elif isinstance(resets_in, (int, float)) and not isinstance(resets_in, bool):
        reset = sample_ts + float(resets_in)
    elif isinstance(minutes, (int, float)) and not isinstance(minutes, bool) and minutes > 0:
        reset = sample_ts + float(minutes) * 60
    else:
        return pct
    return pct if reset > now else None


async def probe_codex_usage(
    *,
    home: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 10.0,
) -> dict[str, BucketUsage]:
    """Query Codex 5h/weekly usage via WHAM API, falling back to recent rollout JSONL."""
    codex_dir = _codex_home(home)
    token, account_id = await asyncio.to_thread(_read_codex_auth, codex_dir)

    if token and account_id:
        try:
            async with httpx.AsyncClient(
                timeout=timeout, follow_redirects=True, transport=transport
            ) as client:
                resp = await client.get(
                    _CODEX_WHAM_URL,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "ChatGPT-Account-Id": account_id,
                    },
                )
            if 200 <= resp.status_code < 300:
                parsed = _parse_codex_wham(resp.json())
                if parsed is not None:
                    return {"codex": parsed}
            if resp.status_code in (401, 403):
                return {"codex": BucketUsage(unavailable=True)}
        except Exception as exc:
            logger.debug("Codex WHAM usage probe failed: %s", exc)

    fallback = await asyncio.to_thread(_read_codex_rollout_fallback, codex_dir)
    if fallback is not None:
        return {"codex": fallback}
    return {}


def _parse_claude_usage(payload: Any) -> BucketUsage | None:
    if not isinstance(payload, dict):
        return None
    five_h = None
    weekly = None
    fh = payload.get("five_hour")
    if isinstance(fh, dict):
        five_h = _valid_percent(fh.get("utilization"))
    sd = payload.get("seven_day")
    if isinstance(sd, dict):
        weekly = _valid_percent(sd.get("utilization"))
    if five_h is None and weekly is None:
        return None
    return BucketUsage(weekly_percent=weekly, five_hour_percent=five_h)


def _read_claude_creds(creds_path: Path) -> tuple[str | None, bool]:
    """Return `(token, expired_or_unauthed)` from Claude credentials JSON."""
    if not creds_path.is_file():
        return None, False
    try:
        creds = json.loads(creds_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, False
    if not isinstance(creds, dict):
        return None, False

    oauth = creds.get("claudeAiOauth")
    raw_token = oauth.get("accessToken") if isinstance(oauth, dict) else None
    if not raw_token:
        raw_token = creds.get("access_token")
    if not isinstance(raw_token, str) or not raw_token:
        return None, True

    expires_at = oauth.get("expiresAt") if isinstance(oauth, dict) else None
    if (
        not isinstance(expires_at, bool)
        and isinstance(expires_at, (int, float))
        and expires_at < time.time() * 1000
    ):
        return None, True
    return raw_token, False


async def probe_claude_usage(
    *,
    home: Path | None = None,
    config_dir: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 10.0,
) -> dict[str, BucketUsage]:
    """Query Claude Code OAuth 5h/weekly usage."""
    if config_dir is not None:
        creds_path = config_dir / ".credentials.json"
    else:
        env_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
        if env_dir:
            creds_path = Path(env_dir).expanduser() / ".credentials.json"
        else:
            creds_path = (home or Path.home()) / ".claude" / ".credentials.json"

    raw_token, expired = await asyncio.to_thread(_read_claude_creds, creds_path)
    if expired:
        return {"claude": BucketUsage(unavailable=True)}
    if not raw_token:
        return {}

    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            resp = await client.get(
                _CLAUDE_USAGE_URL,
                headers={
                    "Authorization": f"Bearer {raw_token}",
                    "anthropic-beta": _CLAUDE_BETA_HEADER,
                },
            )
        if resp.status_code == 401:
            return {"claude": BucketUsage(unavailable=True)}
        if 200 <= resp.status_code < 300:
            parsed = _parse_claude_usage(resp.json())
            if parsed is not None:
                return {"claude": parsed}
    except Exception as exc:
        logger.debug("Claude OAuth usage probe failed: %s", exc)
    return {}


def parse_agy_usage_report(report: Any) -> dict[str, BucketUsage]:
    """Parse ``agy -p /usage --output-format json`` output into ``agy.gemini`` / ``agy.claude``."""
    command = report.get("command") if isinstance(report, dict) else None
    if (
        not isinstance(command, dict)
        or report.get("status") != "SUCCESS"
        or command.get("name") != "usage"
    ):
        return {}
    data = command.get("data")
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list):
        return {}

    raw_vals: dict[str, dict[str, float]] = {}
    for group in groups:
        if not isinstance(group, dict):
            continue
        gname = group.get("name")
        buckets = group.get("buckets")
        if not isinstance(buckets, list):
            continue
        for bucket in buckets:
            if not isinstance(bucket, dict) or bucket.get("disabled") is True:
                continue
            period = bucket.get("window")
            if not isinstance(period, str) or period not in _AGY_PERIODS:
                continue
            bucket_key = (
                _AGY_FAMILIES.get(gname.strip().lower()) if isinstance(gname, str) else None
            )
            if bucket_key is None:
                bucket_key = {
                    f"gemini-{period}": "agy.gemini",
                    f"3p-{period}": "agy.claude",
                }.get(str(bucket.get("id")))
            remaining = bucket.get("remaining_fraction")
            if (
                bucket_key is None
                or isinstance(remaining, bool)
                or not isinstance(remaining, (int, float))
                or not (0.0 <= float(remaining) <= 1.0)
            ):
                continue
            used = round((1.0 - float(remaining)) * 100.0, 2)
            prev = raw_vals.setdefault(bucket_key, {}).get(period)
            raw_vals[bucket_key][period] = used if prev is None else max(prev, used)

    return {
        key: BucketUsage(
            weekly_percent=periods.get("weekly"),
            five_hour_percent=periods.get("5h"),
        )
        for key, periods in raw_vals.items()
    }


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, AttributeError, OSError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()


async def _cleanup_process(proc: asyncio.subprocess.Process, *, timeout: float = 5.0) -> None:
    """Kill the probe's process group and reap it without hanging on held/unread pipes."""
    # Group kill even if the leader exited: a descendant may still hold stdout open.
    _kill_process_group(proc)
    if proc.stdin is not None:
        proc.stdin.close()

    async def _drain_and_wait() -> None:
        # asyncio's wait() only resolves after stdout hits EOF, so discard leftover output.
        if proc.stdout is not None:
            while await proc.stdout.read(65536):
                pass
        await proc.wait()

    try:
        await asyncio.wait_for(_drain_and_wait(), timeout=timeout)
    except (TimeoutError, OSError):
        logger.debug("Usage probe subprocess %s did not exit after kill", proc.pid)


async def _run_capped_subprocess(
    argv: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout: float,
) -> bytes | None:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=True,
    )
    assert proc.stdout is not None
    chunks: list[bytes] = []
    total = 0
    finished = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            chunk = await asyncio.wait_for(proc.stdout.read(65536), timeout=remaining)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_SUBPROCESS_OUTPUT:
                return None
            chunks.append(chunk)
        remaining = max(0.1, deadline - time.monotonic())
        rc = await asyncio.wait_for(proc.wait(), timeout=remaining)
        finished = True
        return b"".join(chunks) if rc == 0 else None
    except (TimeoutError, OSError):
        return None
    finally:
        if not finished:
            await _cleanup_process(proc)


async def probe_agy_usage(*, timeout: float = 20.0) -> dict[str, BucketUsage]:
    """Query Antigravity CLI ``/usage`` for ``agy.gemini`` and ``agy.claude`` buckets."""
    agy = await asyncio.to_thread(shutil.which, "agy")
    if not agy:
        return {}
    agy_abs = os.path.abspath(agy)
    try:
        with tempfile.TemporaryDirectory(prefix="mira-agy-usage-") as tmpdir:
            for name in ("open", "xdg-open"):
                launcher = Path(tmpdir) / name
                launcher.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
                launcher.chmod(0o700)
            env = _scrubbed_env(
                {
                    "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
                    "BROWSER": str(Path(tmpdir) / "open"),
                    "PATH": tmpdir + os.pathsep + os.environ.get("PATH", os.defpath),
                }
            )
            ver_out = await _run_capped_subprocess(
                [agy_abs, "--version"], cwd=tmpdir, env=env, timeout=5.0
            )
            m = re.fullmatch(
                rb"(?:agy |Antigravity CLI )?(\d{1,4})\.(\d{1,4})\.(\d{1,4})",
                (ver_out or b"").strip(),
                re.I,
            )
            if not m or tuple(map(int, m.groups())) < (1, 1, 11):
                return {}
            out = await _run_capped_subprocess(
                [
                    agy_abs,
                    "-p",
                    "/usage",
                    "--output-format",
                    "json",
                    "--print-timeout",
                    "90s",
                    "--disable-slash-commands=false",
                ],
                cwd=tmpdir,
                env=env,
                timeout=timeout,
            )
            if not out:
                return {}
            return parse_agy_usage_report(json.loads(out))
    except Exception as exc:
        logger.debug("Antigravity usage probe failed: %s", exc)
        return {}


def parse_grok_billing_result(result: Any) -> BucketUsage | None:
    """Parse ``_x.ai/billing`` JSON-RPC result into a weekly ``BucketUsage``."""
    if not isinstance(result, dict):
        return None
    config = result.get("config")
    if not isinstance(config, dict) or config.get("isUnifiedBillingUser") is not True:
        return None
    period = config.get("currentPeriod")
    if not isinstance(period, dict) or period.get("type") != "USAGE_PERIOD_TYPE_WEEKLY":
        return None
    used = _valid_percent(config.get("creditUsagePercent"))
    if used is None:
        return None
    return BucketUsage(weekly_percent=used)


async def probe_grok_usage(*, timeout: float = 15.0) -> dict[str, BucketUsage]:
    """Query Grok CLI ``_x.ai/billing`` JSON-RPC for weekly usage percentage."""
    grok = await asyncio.to_thread(shutil.which, "grok")
    if not grok:
        return {}
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            grok,
            "agent",
            "--no-leader",
            "stdio",
            cwd="/",
            env=_scrubbed_env(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=_MAX_SUBPROCESS_OUTPUT,
            start_new_session=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        requests = (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": 1,
                    "clientCapabilities": {
                        "fs": {"readTextFile": False, "writeTextFile": False},
                        "terminal": False,
                    },
                },
            },
            {"jsonrpc": "2.0", "id": 2, "method": "_x.ai/billing", "params": {}},
        )
        deadline = time.monotonic() + timeout
        for req in requests:
            proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            await proc.stdin.drain()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {}
                raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
                if not raw_line or len(raw_line) > _MAX_SUBPROCESS_OUTPUT:
                    return {}
                try:
                    msg = json.loads(raw_line)
                except (ValueError, UnicodeDecodeError):
                    return {}
                if (
                    not isinstance(msg, dict)
                    or type(msg.get("id")) is not int
                    or msg["id"] != req["id"]
                    or "method" in msg
                ):
                    continue
                if msg.get("jsonrpc") != "2.0":
                    return {}
                if "error" in msg:
                    err = msg["error"]
                    data = err.get("data") if isinstance(err, dict) else None
                    if data in (
                        "Authentication required to fetch billing data",
                        "Billing data requires auth with grok.com. Run `grok login` to authenticate.",
                        "Billing service error: HTTP 401",
                    ):
                        return {"grok": BucketUsage(unavailable=True)}
                    return {}
                if req["id"] == 2:
                    parsed = parse_grok_billing_result(msg.get("result"))
                    return {"grok": parsed} if parsed is not None else {}
                break
    except Exception as exc:
        logger.debug("Grok billing usage probe failed: %s", exc)
        return {}
    finally:
        if proc is not None:
            await _cleanup_process(proc)
    return {}


def infer_usage_bucket_for_spec(spec_str: str | None) -> str | None:
    """Map a ``<provider>::<model>`` spec to its quota probe bucket, or None if unprobed."""
    if not spec_str or not spec_str.strip():
        return None
    from mira.llm.t3code.models import parse_t3code_model_spec

    parsed = parse_t3code_model_spec(spec_str)
    prov = (parsed.provider_instance_id or "").strip().lower()
    model = (parsed.model or spec_str).strip().lower()
    if "/" in model:
        model = model.rsplit("/", 1)[-1]
    if prov in {"antigravity", "agy"}:
        return "agy.gemini" if "gemini" in model else "agy.claude"
    if prov in {"claudeagent", "claude"}:
        return "claude"
    if prov == "codex":
        return "codex"
    if prov == "grok" or "grok" in model:
        return "grok"
    return prov or None


def _bucket_to_probe_group(bucket: str) -> str | None:
    low = bucket.strip().lower()
    if low in {"agy", "agy.gemini", "agy.claude"}:
        return "agy"
    if low in {"codex", "claude", "grok"}:
        return low
    return None


async def probe_buckets(
    buckets: set[str],
    *,
    cache_ttl_seconds: int = 300,
) -> dict[str, BucketUsage]:
    """Query live usage for the requested quota buckets concurrently with TTL caching."""
    groups = sorted({g for b in buckets if (g := _bucket_to_probe_group(b)) is not None})
    if not groups:
        return {}

    async def _run_group(group: str) -> dict[str, BucketUsage]:
        now = time.monotonic()
        cached = _probe_cache.get(group)
        if cached is not None and (now - cached[0]) < cached[1]:
            return dict(cached[2])

        lock = _get_group_lock(group)
        async with lock:
            now = time.monotonic()
            cached = _probe_cache.get(group)
            if cached is not None and (now - cached[0]) < cached[1]:
                return dict(cached[2])

            if group == "codex":
                res = await probe_codex_usage()
            elif group == "claude":
                res = await probe_claude_usage()
            elif group == "agy":
                res = await probe_agy_usage()
            elif group == "grok":
                res = await probe_grok_usage()
            else:
                res = {}
            ttl = (
                float(cache_ttl_seconds)
                if res
                else min(float(cache_ttl_seconds), _NEGATIVE_CACHE_TTL_SECONDS)
            )
            _probe_cache[group] = (time.monotonic(), ttl, dict(res))
            return res

    results = await asyncio.gather(*(_run_group(g) for g in groups), return_exceptions=True)
    merged: dict[str, BucketUsage] = {}
    for item in results:
        if isinstance(item, dict):
            merged.update(item)
    return merged
