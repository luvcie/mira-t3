"""Cross-model and usage-aware reviewer selection backed by local T3 Code threads.

When enabled, Mira privately inspects local T3 Code threads (never reading or
writing authoring model hints on GitHub) to identify which model family built a
PR, queries live 5h/weekly quota usage via built-in Linux CLI/OAuth probes, and
picks a different-family reviewer model with the lowest weekly usage.

PRs without a matching local T3 thread (such as teammates' PRs) use the
configured ``default_target`` while under the usage cap, spilling over cleanly
only if that default bucket is over cap or in cooldown.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from mira.llm.t3code.client import T3CodeMcpClient
from mira.llm.t3code.models import (
    T3_MODEL_SPEC_DELIMITER,
    T3CodeConfig,
    T3CodeCrossModelCandidate,
    T3CodeCrossModelConfig,
    parse_t3code_model_spec,
)
from mira.llm.t3code.provider import is_provider_in_cooldown, resolve_t3code_token
from mira.llm.t3code.usage_probes import BucketUsage, probe_buckets

logger = logging.getLogger(__name__)

# Title prefixes that identify review-only subagents rather than implementers.
_REVIEW_SUBAGENT_PREFIXES = (
    "review ",
    "code review ",
    "re-review ",
    "recheck ",
    "audit ",
    "verify ",
)

# Default/shared branch names that must not be used for Pass-2 branch attribution
# because fork PRs or unrelated threads commonly share them.
_GENERIC_BRANCH_NAMES = frozenset({"main", "master", "develop", "dev", "trunk"})

# Pause between looks for a PR's authoring thread while author_wait_seconds lasts.
_AUTHOR_POLL_SECONDS = 5.0


@dataclass(frozen=True)
class AuthoringContext:
    """Model families detected locally from T3 Code for a PR (never posted externally)."""

    primary_families: frozenset[str] = field(default_factory=frozenset)
    all_families: frozenset[str] = field(default_factory=frozenset)
    matched_thread_ids: tuple[str, ...] = ()


def model_family(model_or_spec: str | None) -> str | None:
    """Map a T3 model ID or `<provider>::<model>` spec to its model family."""
    if not model_or_spec:
        return None
    spec = parse_t3code_model_spec(model_or_spec)
    raw = (spec.model or spec.provider_instance_id or model_or_spec).strip().lower()
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    if "gemini" in raw:
        return "gemini"
    if "claude" in raw or any(k in raw for k in ("opus", "sonnet", "haiku", "fable")):
        return "claude"
    if "grok" in raw:
        return "grok"
    if raw.startswith(("gpt-", "gpt_", "o1", "o3", "o4")) or any(
        k in raw for k in ("-sol", "-terra", "-astra", "-luna")
    ):
        return "openai"
    if "deepseek" in raw:
        return "deepseek"
    return raw or None


def format_short_model_label(
    model_or_spec: str | None,
    effort: str | None = None,
) -> str:
    """Format a compact, provider-free reviewer label like ``6.2 Sol (high)``."""
    if not model_or_spec:
        return ""
    raw = model_or_spec.strip()
    if T3_MODEL_SPEC_DELIMITER in raw:
        raw = raw.split(T3_MODEL_SPEC_DELIMITER, 1)[1].strip()
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1].strip()
    if not raw:
        return ""

    low = raw.lower()
    label = ""

    # gpt-6.2-sol -> "6.2 Sol"
    m = re.fullmatch(r"gpt-(\d+(?:\.\d+)*)-([a-z0-9-]+)", low)
    if m:
        ver, name = m.group(1), m.group(2).replace("-", " ").title()
        label = f"{ver} {name}"

    # claude-opus-5-5 -> "Opus 5.5", claude-sonnet-5 -> "Sonnet 5"
    if not label:
        m = re.fullmatch(r"claude-([a-z]+)-(\d+)(?:-(\d+))?", low)
        if m:
            tier = m.group(1).title()
            ver = f"{m.group(2)}.{m.group(3)}" if m.group(3) else m.group(2)
            label = f"{tier} {ver}"

    # gemini-4-neon -> "4 Neon", gemini-4.5-pro -> "4.5 Pro"
    if not label:
        m = re.fullmatch(r"gemini-(\d+(?:\.\d+)*)-([a-z0-9-]+)", low)
        if m:
            ver, name = m.group(1), m.group(2).replace("-", " ").title()
            label = f"{ver} {name}"

    # grok-4.7 -> "Grok 4.7"
    if not label:
        m = re.fullmatch(r"grok-([a-z0-9.-]+)", low)
        if m:
            label = f"Grok {m.group(1).replace('-', ' ')}"

    if not label:
        label = re.sub(r"[-_]+", " ", raw).strip()

    clean_effort = (effort or "").strip().lower()
    if clean_effort and clean_effort not in {"default", "none", "auto", "off"}:
        return f"{label} ({clean_effort})"
    return label


def infer_usage_bucket(candidate: T3CodeCrossModelCandidate) -> str:
    """Return explicit usage_bucket or infer one from provider + model family."""
    if candidate.usage_bucket:
        return candidate.usage_bucket.strip().lower()
    target = parse_t3code_model_spec(candidate.to_model_spec())
    prov = (target.provider_instance_id or candidate.provider).strip().lower()
    fam = model_family(candidate.model) or ""
    if prov in {"antigravity", "agy"}:
        return "agy.gemini" if fam == "gemini" else "agy.claude"
    if prov in {"claudeagent", "claude"}:
        return "claude"
    if prov == "codex":
        return "codex"
    if prov == "grok" or fam == "grok":
        return "grok"
    return prov


def _parse_iso_timestamp(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return None


def _thread_matches_pr(
    thread: dict[str, Any],
    *,
    pr_url: str,
    owner: str,
    repo: str,
    number: int,
    scoped_to_project: bool = True,
) -> bool:
    """Return True if a T3 thread's linked pull request metadata matches this PR."""
    norm_url = pr_url.rstrip("/").lower()
    slug_suffix = f"/{owner}/{repo}/pull/{number}".lower()

    candidates: list[Any] = []
    linked = thread.get("linkedPullRequest")
    if linked is not None:
        candidates.append(linked)
    prs = thread.get("pullRequests")
    if isinstance(prs, list):
        candidates.extend(prs)

    for item in candidates:
        if isinstance(item, str):
            low = item.rstrip("/").lower()
            if low == norm_url or low.endswith(slug_suffix):
                return True
        elif isinstance(item, dict):
            url = (
                str(item.get("url") or item.get("htmlUrl") or item.get("prUrl") or "")
                .rstrip("/")
                .lower()
            )
            if url and (url == norm_url or url.endswith(slug_suffix)):
                return True
            item_num = item.get("number")
            item_repo = str(item.get("repository") or item.get("repo") or "").lower()
            if item_num == number:
                if item_repo == f"{owner}/{repo}".lower():
                    return True
                if scoped_to_project and item_repo in {"", repo.lower()}:
                    return True
    return False


def _match_project_id(
    projects: list[dict[str, Any]] | dict[str, Any],
    repo: str,
    *,
    owner: str = "",
    pr_url: str = "",
) -> str | None:
    items = projects.get("projects") if isinstance(projects, dict) else projects
    if not isinstance(items, list):
        return None
    needle = repo.strip().lower()
    full_slug = f"{owner}/{repo}".strip("/").lower() if owner else ""
    if not needle:
        return None

    # The PR's own host/owner/repo wins, whatever the project or its folder is called.
    if pr_url:
        for proj in items:
            pid = (proj.get("projectId") or proj.get("id")) if isinstance(proj, dict) else None
            if isinstance(pid, str) and pid and _project_identity_verified(items, pid, pr_url):
                return pid

    # Pass 1: exact owner/repo repository identity match.
    if full_slug:
        for proj in items:
            if not isinstance(proj, dict):
                continue
            pid = proj.get("projectId") or proj.get("id")
            if not isinstance(pid, str) or not pid:
                continue
            ident = proj.get("repositoryIdentity")
            if isinstance(ident, dict):
                disp = str(ident.get("displayName") or "").strip().lower()
                if disp == full_slug:
                    return pid

    # Pass 2: project name or workspaceRoot folder suffix match.
    for proj in items:
        if not isinstance(proj, dict):
            continue
        pid = proj.get("projectId") or proj.get("id")
        if not isinstance(pid, str) or not pid:
            continue
        ident = proj.get("repositoryIdentity")
        disp = (
            str(ident.get("displayName") or "").strip().lower() if isinstance(ident, dict) else ""
        )
        if full_slug and "/" in disp and disp != full_slug:
            continue
        name = str(proj.get("name") or proj.get("title") or "").strip().lower()
        cwd = (
            str(proj.get("cwd") or proj.get("workspaceRoot") or proj.get("path") or "")
            .rstrip("/")
            .lower()
        )
        if name == needle or cwd.endswith(f"/{needle}"):
            return pid
    return None


def _project_identity_verified(
    projects: list[dict[str, Any]] | dict[str, Any], project_id: str, pr_url: str
) -> bool:
    """True when the project's T3 canonicalKey (``host/owner/repo``) names the PR's repo.

    The host is part of the match: the same owner/repo/number can exist on two forges.
    """
    parts = urlparse(pr_url)
    path = [seg for seg in parts.path.split("/") if seg]
    if not parts.hostname or len(path) < 2:
        return False
    # GitLab nests groups: everything before the PR marker is the repo path.
    for marker in ("pull", "pulls", "-", "merge_requests", "pull-requests"):
        if marker in path:
            path = path[: path.index(marker)]
            break
    expected = "/".join([parts.hostname, *path]).lower()
    items = projects.get("projects") if isinstance(projects, dict) else projects
    for proj in items if isinstance(items, list) else []:
        if isinstance(proj, dict) and (proj.get("projectId") or proj.get("id")) == project_id:
            ident = proj.get("repositoryIdentity")
            key = str(ident.get("canonicalKey") or "") if isinstance(ident, dict) else ""
            return key.strip().strip("/").lower() == expected
    return False


def _is_mira_thread(thread: dict[str, Any], title_prefix: str) -> bool:
    title = str(thread.get("title") or "")
    return bool(title_prefix) and title.startswith(title_prefix)


def _is_review_only_subagent(thread: dict[str, Any]) -> bool:
    title = str(thread.get("title") or "").strip().lower()
    return title.startswith(_REVIEW_SUBAGENT_PREFIXES)


async def detect_authoring_model_families(
    t3_cfg: T3CodeConfig,
    *,
    owner: str,
    repo: str,
    pr_url: str,
    pr_number: int,
    head_branch: str = "",
) -> AuthoringContext:
    """Find the model families that authored this PR, waiting up to ``author_wait_seconds``."""
    deadline = time.monotonic() + t3_cfg.cross_model.author_wait_seconds
    while True:
        authoring = await _look_up_authoring_families(
            t3_cfg,
            owner=owner,
            repo=repo,
            pr_url=pr_url,
            pr_number=pr_number,
            head_branch=head_branch,
        )
        remaining = deadline - time.monotonic()
        if authoring.matched_thread_ids or remaining <= 0:
            return authoring
        await asyncio.sleep(min(_AUTHOR_POLL_SECONDS, remaining))


async def _look_up_authoring_families(
    t3_cfg: T3CodeConfig,
    *,
    owner: str,
    repo: str,
    pr_url: str,
    pr_number: int,
    head_branch: str = "",
) -> AuthoringContext:
    """Inspect local T3 Code threads to find model families that authored this PR."""
    try:
        token = resolve_t3code_token(t3_cfg)
    except Exception:
        return AuthoringContext()

    client = T3CodeMcpClient(
        t3_cfg.endpoint,
        token,
        http_timeout=min(float(t3_cfg.timeout_seconds), 10.0),
    )

    async def _lookup() -> AuthoringContext:
        await client.initialize()
        project_id: str | None = None
        verified = False
        try:
            proj_payload = await client.list_projects(environment_id=t3_cfg.environment_id)
            project_id = _match_project_id(proj_payload, repo, owner=owner, pr_url=pr_url)
            if project_id:
                verified = _project_identity_verified(proj_payload, project_id, pr_url)
        except Exception as exc:
            logger.debug("t3_project_list failed during cross-model lookup: %s", exc)

        threads_payload = await client.list_threads(
            project_id=project_id,
            all_projects=project_id is None,
            include_subagents=True,
            limit=40,
            environment_id=t3_cfg.environment_id,
        )
        raw_threads = threads_payload.get("threads")
        if not isinstance(raw_threads, list):
            return AuthoringContext()

        threads = [
            t
            for t in raw_threads
            if isinstance(t, dict) and not _is_mira_thread(t, t3_cfg.title_prefix)
        ]
        by_id = {str(t["threadId"]): t for t in threads if isinstance(t.get("threadId"), str)}
        # Bare PR numbers only count inside a project whose identity is owner/repo;
        # a basename-only match could be another owner's same-named repo.
        scoped = verified

        # Pass 1: exact PR URL/number match on thread metadata.
        matched: list[dict[str, Any]] = [
            t
            for t in threads
            if _thread_matches_pr(
                t,
                pr_url=pr_url,
                owner=owner,
                repo=repo,
                number=pr_number,
                scoped_to_project=scoped,
            )
        ]

        # Pass 2: if no open PR matched in list view, read up to 6 recent threads
        # (skipping review-only subagents and generic branch names like main/master).
        branch_matchable = (
            bool(head_branch) and head_branch.strip().lower() not in _GENERIC_BRANCH_NAMES
        )
        if not matched and project_id:
            now_ts = time.time()
            recent = [
                t
                for t in threads
                if not _is_review_only_subagent(t)
                and (ts := _parse_iso_timestamp(t.get("updatedAt"))) is not None
                and (now_ts - ts) <= 7 * 86400
            ][:6]
            for cand in recent:
                tid = cand.get("threadId")
                if not isinstance(tid, str):
                    continue
                try:
                    detail = await client.read_thread(
                        thread_id=tid,
                        limit=1,
                        environment_id=t3_cfg.environment_id,
                    )
                except Exception:
                    continue
                thread_obj = (
                    detail.get("thread") if isinstance(detail.get("thread"), dict) else detail
                )
                if (
                    branch_matchable and thread_obj.get("branch") == head_branch
                ) or _thread_matches_pr(
                    thread_obj,
                    pr_url=pr_url,
                    owner=owner,
                    repo=repo,
                    number=pr_number,
                    scoped_to_project=verified,
                ):
                    matched.append(cand)
                    break

        if not matched:
            return AuthoringContext()

        return _extract_families_from_matches(
            matched,
            all_threads=threads,
            by_id=by_id,
            subagent_window_seconds=t3_cfg.cross_model.subagent_window_seconds,
        )

    try:
        return await asyncio.wait_for(_lookup(), timeout=15.0)
    except Exception as exc:
        logger.debug("Cross-model T3 thread lookup skipped: %s", exc)
        return AuthoringContext()
    finally:
        await client.close()


def _extract_families_from_matches(
    matched: list[dict[str, Any]],
    *,
    all_threads: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    subagent_window_seconds: int,
) -> AuthoringContext:
    """Resolve primary (implementer) and full (implementer + orchestrator) model families."""
    primary: set[str] = set()
    all_fams: set[str] = set()
    matched_ids: list[str] = []

    for thread in matched:
        tid = str(thread.get("threadId") or "")
        if tid:
            matched_ids.append(tid)
        fam = model_family(thread.get("model"))
        parent_id = thread.get("parentThreadId")

        if isinstance(parent_id, str) and parent_id:
            if fam and not _is_review_only_subagent(thread):
                primary.add(fam)
                all_fams.add(fam)
            parent = by_id.get(parent_id)
            if parent:
                pfam = model_family(parent.get("model"))
                if pfam:
                    all_fams.add(pfam)
            continue

        parent_ts = _parse_iso_timestamp(thread.get("updatedAt"))
        child_subagents: list[dict[str, Any]] = []
        for other in all_threads:
            if other.get("parentThreadId") != tid:
                continue
            other_ts = _parse_iso_timestamp(other.get("updatedAt"))
            if (
                parent_ts is not None
                and other_ts is not None
                and abs(parent_ts - other_ts) > subagent_window_seconds
            ):
                continue
            child_subagents.append(other)

        coding_subagents = [c for c in child_subagents if not _is_review_only_subagent(c)]
        if coding_subagents:
            for sub in coding_subagents:
                sfam = model_family(sub.get("model"))
                if sfam:
                    primary.add(sfam)
                    all_fams.add(sfam)
            if fam:
                all_fams.add(fam)
        else:
            if fam:
                primary.add(fam)
                all_fams.add(fam)

    return AuthoringContext(
        primary_families=frozenset(primary),
        all_families=frozenset(all_fams),
        matched_thread_ids=tuple(matched_ids),
    )


# Stages that prefer `light_candidates` when configured (falling back to `candidates`).
_LIGHT_STAGES = frozenset({"indexing", "summary", "dependency"})
# Adversarial review stages that consider PR authoring model families.
_ADVERSARIAL_STAGES = frozenset({"review", "security", "simplicity", "verification"})


def select_cross_model_targets(
    cm_cfg: T3CodeCrossModelConfig,
    *,
    authoring: AuthoringContext,
    usage: dict[str, BucketUsage] | None = None,
    cooldown_checker: Callable[[str], bool] | None = None,
) -> dict[str, T3CodeCrossModelCandidate]:
    """Choose per-stage targets respecting usage headroom and cross-model families."""
    if not cm_cfg.enabled:
        return {}
    candidates = list(cm_cfg.candidates)
    light_candidates = list(cm_cfg.light_candidates) or candidates
    if not candidates and not light_candidates and cm_cfg.default_target is None:
        return {}

    usage_map = usage or {}
    in_cooldown = cooldown_checker or (lambda _provider: False)
    cap = cm_cfg.max_usage_percent
    usage_gap = cm_cfg.max_usage_gap

    def _is_under_cap(cand: T3CodeCrossModelCandidate) -> bool:
        bucket = usage_map.get(infer_usage_bucket(cand))
        if bucket is None:
            return True
        if bucket.unavailable:
            return False
        if bucket.max_percent is None:
            return True
        return bucket.max_percent < cap

    def _is_in_band(cand: T3CodeCrossModelCandidate, ceiling: float) -> bool:
        bucket = usage_map.get(infer_usage_bucket(cand))
        if bucket is None or bucket.unavailable or bucket.max_percent is None:
            return False
        return bucket.sort_percent <= ceiling

    def _min_healthy_usage(
        pool_candidates: list[T3CodeCrossModelCandidate],
        excluded_specs: set[str],
    ) -> float | None:
        if not usage_map:
            return None
        measured: list[float] = []
        for cand in pool_candidates:
            if cand.to_model_spec() in excluded_specs:
                continue
            if in_cooldown(cand.provider) or not _is_under_cap(cand):
                continue
            bucket = usage_map.get(infer_usage_bucket(cand))
            if bucket is not None and not bucket.unavailable and bucket.max_percent is not None:
                measured.append(bucket.sort_percent)
        return min(measured) if measured else None

    def _is_exhausted(cand: T3CodeCrossModelCandidate) -> bool:
        bucket = usage_map.get(infer_usage_bucket(cand))
        return bucket is not None and bucket.is_exhausted

    def _usage_rank(idx_cand: tuple[int, T3CodeCrossModelCandidate]) -> tuple[int, float, int]:
        idx, cand = idx_cand
        bucket = usage_map.get(infer_usage_bucket(cand))
        if not usage_map:
            return (0, 0.0, idx)
        if bucket is None:
            # Unmeasured healthy buckets rank behind measured healthy buckets,
            # but ahead of explicitly unavailable/exhausted buckets.
            return (1, 0.0, idx)
        if bucket.is_exhausted:
            return (2, 100.0, idx)
        return (0, bucket.sort_percent, idx)

    def _pick_ranked(
        *,
        pool_candidates: list[T3CodeCrossModelCandidate] | None = None,
        exclude_families: frozenset[str] = frozenset(),
        exclude_specs: set[str] | None = None,
        prefer_distinct_family_from: str | None = None,
    ) -> T3CodeCrossModelCandidate | None:
        active_pool = candidates if pool_candidates is None else pool_candidates
        if not active_pool:
            return None
        excluded_specs = exclude_specs or set()
        primary_exclude = authoring.primary_families if exclude_families else frozenset()

        band_ceiling: float | None = None
        if usage_gap is not None:
            min_usage = _min_healthy_usage(active_pool, excluded_specs)
            if min_usage is not None:
                band_ceiling = min_usage + usage_gap

        def _filter(
            *,
            fams: frozenset[str],
            enforce_band: bool,
            enforce_cap: bool,
            enforce_cooldown: bool,
            allow_exhausted: bool,
            extra_family: str | None,
        ) -> list[tuple[int, T3CodeCrossModelCandidate]]:
            out: list[tuple[int, T3CodeCrossModelCandidate]] = []
            for idx, cand in enumerate(active_pool):
                if cand.to_model_spec() in excluded_specs:
                    continue
                fam = model_family(cand.model)
                if fam and fam in fams:
                    continue
                if extra_family and fam == extra_family:
                    continue
                if enforce_cooldown and in_cooldown(cand.provider):
                    continue
                if not allow_exhausted and _is_exhausted(cand):
                    continue
                if enforce_cap and not _is_under_cap(cand):
                    continue
                if (
                    enforce_band
                    and band_ceiling is not None
                    and not _is_in_band(cand, band_ceiling)
                ):
                    continue
                out.append((idx, cand))
            return out

        seen_tiers: set[tuple[frozenset[str], bool, bool, bool, bool, str | None]] = set()
        tiers: list[tuple[frozenset[str], bool, bool, bool, bool, str | None]] = []
        if band_ceiling is not None:
            # Usage goes first: pick inside the low-usage band, preferring
            # non-authoring (and distinct-from-review) families inside that band.
            tiers.extend(
                [
                    (exclude_families, True, True, True, False, prefer_distinct_family_from),
                    (exclude_families, True, True, True, False, None),
                    (primary_exclude, True, True, True, False, prefer_distinct_family_from),
                    (primary_exclude, True, True, True, False, None),
                    (frozenset(), True, True, True, False, prefer_distinct_family_from),
                    (frozenset(), True, True, True, False, None),
                ]
            )
        tiers.extend(
            [
                (exclude_families, False, True, True, False, prefer_distinct_family_from),
                (exclude_families, False, True, True, False, None),
                (primary_exclude, False, True, True, False, prefer_distinct_family_from),
                (primary_exclude, False, True, True, False, None),
                (exclude_families, False, False, True, False, None),
                (primary_exclude, False, False, True, False, None),
                (frozenset(), False, True, True, False, None),
                (frozenset(), False, False, True, False, None),
                (exclude_families, False, False, True, True, None),
                (primary_exclude, False, False, True, True, None),
                (frozenset(), False, False, True, True, None),
                (frozenset(), False, False, False, True, None),
            ]
        )
        for tier in tiers:
            if tier in seen_tiers:
                continue
            seen_tiers.add(tier)
            fams, enforce_band, enforce_cap, enforce_cd, allow_exhausted, extra_fam = tier
            pool = _filter(
                fams=fams,
                enforce_band=enforce_band,
                enforce_cap=enforce_cap,
                enforce_cooldown=enforce_cd,
                allow_exhausted=allow_exhausted,
                extra_family=extra_fam,
            )
            if pool:
                pool.sort(key=_usage_rank)
                return pool[0][1]
        return None

    selected: dict[str, T3CodeCrossModelCandidate] = {}

    if "review" in cm_cfg.stages:
        if not authoring.all_families and cm_cfg.default_target is not None:
            default = cm_cfg.default_target
            if not in_cooldown(default.provider) and _is_under_cap(default):
                selected["review"] = default
            else:
                picked = _pick_ranked(exclude_families=frozenset())
                if picked is not None:
                    selected["review"] = picked
        else:
            picked = _pick_ranked(exclude_families=authoring.all_families)
            if picked is not None:
                selected["review"] = picked

    review_cand = selected.get("review")
    review_family = model_family(review_cand.model) if review_cand else None
    # When max_usage_gap is unset (strict cross-model mode), keep excluding the exact
    # review spec for security so security picks a second model; in usage-first mode
    # prefer a distinct family inside the band without jumping to a high-usage bucket.
    review_specs = {review_cand.to_model_spec()} if (review_cand and usage_gap is None) else set()

    if "security" in cm_cfg.stages:
        sec = _pick_ranked(
            exclude_families=authoring.all_families,
            exclude_specs=review_specs,
            prefer_distinct_family_from=review_family,
        )
        if sec is None and review_cand is not None:
            sec = review_cand
        if sec is not None:
            selected["security"] = sec

    if "simplicity" in cm_cfg.stages:
        simp = _pick_ranked(
            exclude_families=authoring.all_families,
            prefer_distinct_family_from=review_family,
        )
        if simp is None and review_cand is not None:
            simp = review_cand
        if simp is not None:
            selected["simplicity"] = simp

    if "verification" in cm_cfg.stages:
        ver = _pick_ranked(
            exclude_families=authoring.all_families,
            prefer_distinct_family_from=review_family,
        )
        if ver is None and review_cand is not None:
            ver = review_cand
        if ver is not None:
            selected["verification"] = ver

    for stage in ("indexing", "summary", "dependency", "chat"):
        if stage not in cm_cfg.stages:
            continue
        stage_pool = light_candidates if stage in _LIGHT_STAGES else candidates
        picked = _pick_ranked(pool_candidates=stage_pool)
        if picked is None and cm_cfg.default_target is not None:
            picked = cm_cfg.default_target
        if picked is not None:
            selected[stage] = picked

    return selected


def _collect_needed_buckets(cm_cfg: T3CodeCrossModelConfig) -> set[str]:
    needed = {infer_usage_bucket(c) for c in cm_cfg.candidates}
    needed.update(infer_usage_bucket(c) for c in cm_cfg.light_candidates)
    if cm_cfg.default_target is not None:
        needed.add(infer_usage_bucket(cm_cfg.default_target))
    return needed


async def resolve_usage_stage_override(
    t3_cfg: T3CodeConfig,
    stage: str,
) -> T3CodeCrossModelCandidate | None:
    """Resolve a single usage-aware stage override without PR thread lookup."""
    cm_cfg = t3_cfg.cross_model
    if not cm_cfg.enabled or stage not in cm_cfg.stages:
        return None
    pool = (
        list(cm_cfg.light_candidates) or list(cm_cfg.candidates)
        if stage in _LIGHT_STAGES
        else list(cm_cfg.candidates)
    )
    if not pool and cm_cfg.default_target is None:
        return None

    needed_buckets = {infer_usage_bucket(c) for c in pool}
    if stage == "review" and cm_cfg.default_target is not None:
        needed_buckets.add(infer_usage_bucket(cm_cfg.default_target))

    usage = (
        await probe_buckets(needed_buckets, cache_ttl_seconds=cm_cfg.usage_cache_ttl_seconds)
        if cm_cfg.usage_probes and needed_buckets
        else {}
    )
    selected = select_cross_model_targets(
        cm_cfg.model_copy(update={"stages": [stage]}),
        authoring=AuthoringContext(),
        usage=usage,
        cooldown_checker=lambda prov: is_provider_in_cooldown(t3_cfg.endpoint, prov),
    )
    picked = selected.get(stage)
    if picked is not None:
        logger.info(
            "Usage-aware selection for stage=%s: %s(%s)",
            stage,
            picked.to_model_spec(),
            picked.reasoning_effort or "default",
        )
    return picked


async def resolve_cross_model_overrides(
    t3_cfg: T3CodeConfig,
    *,
    owner: str,
    repo: str,
    pr_url: str,
    pr_number: int,
    head_branch: str = "",
) -> dict[str, T3CodeCrossModelCandidate]:
    """Resolve per-stage cross-model overrides for a PR review (never raises)."""
    cm_cfg = t3_cfg.cross_model
    if not cm_cfg.enabled or not (
        cm_cfg.candidates or cm_cfg.light_candidates or cm_cfg.default_target
    ):
        return {}

    needed_buckets = _collect_needed_buckets(cm_cfg)

    async def _fetch_usage() -> dict[str, BucketUsage]:
        if not cm_cfg.usage_probes or not needed_buckets:
            return {}
        return await probe_buckets(
            needed_buckets,
            cache_ttl_seconds=cm_cfg.usage_cache_ttl_seconds,
        )

    async def _fetch_authoring() -> AuthoringContext:
        if not any(s in _ADVERSARIAL_STAGES for s in cm_cfg.stages):
            return AuthoringContext()
        return await detect_authoring_model_families(
            t3_cfg,
            owner=owner,
            repo=repo,
            pr_url=pr_url,
            pr_number=pr_number,
            head_branch=head_branch,
        )

    authoring, usage = await asyncio.gather(_fetch_authoring(), _fetch_usage())
    selected = select_cross_model_targets(
        cm_cfg,
        authoring=authoring,
        usage=usage,
        cooldown_checker=lambda prov: is_provider_in_cooldown(t3_cfg.endpoint, prov),
    )
    if selected:
        summary = ", ".join(
            f"{stage}={cand.to_model_spec()}({cand.reasoning_effort or 'default'})"
            for stage, cand in selected.items()
        )
        logger.info(
            "Cross-model selection for %s (author_families=%s): %s",
            pr_url,
            sorted(authoring.all_families) or "unknown",
            summary,
        )
    return selected
