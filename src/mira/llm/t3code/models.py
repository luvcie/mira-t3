"""Data models and configuration schemas for the T3 Code provider integration."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator, model_validator

# Canonical delimiter separating T3 providerInstanceId and model slug.
# We use `::` rather than `/` because providers such as OpenCode and Cline
# expose model slugs that contain slashes (e.g. `opencode/big-pickle`,
# `google/gemini-4-neon`).
T3_MODEL_SPEC_DELIMITER = "::"

# T3 Code's `t3_thread_launch.message` schema caps prompts at 120,000 chars.
T3_MAX_MESSAGE_CHARS = 120_000

# Supported routing stages aligned with Mira's real review pipeline.
T3_ROUTING_STAGES: tuple[str, ...] = (
    "indexing",
    "review",
    "security",
    "verification",
    "summary",
    "dependency",
    "chat",
)

# Runtime modes ranked from narrowest to broadest (matches T3 contracts).
T3_RUNTIME_MODE_ORDER: tuple[str, ...] = (
    "approval-required",
    "auto-accept-edits",
    "auto",
    "full-access",
)

# Reasoning option IDs observed across T3 providers (Codex, Claude, Grok,
# Antigravity, OpenCode). Discovery also checks role=="reasoning" when present.
KNOWN_REASONING_OPTION_IDS: tuple[str, ...] = (
    "reasoningEffort",
    "effort",
    "thought_level",
    "variant",
)


def _is_local_host(host: str) -> bool:
    """Allow plain HTTP only for loopback, private/link-local IPs, or dotless docker hosts."""
    clean = host.strip().lower().strip("[]")
    if not clean:
        return False
    if clean in {"localhost", "host.docker.internal"}:
        return True
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        pass
    else:
        return ip.is_loopback or ip.is_private or ip.is_link_local
    # Reject IPv6 colons and pure decimal/hex integer IPs (e.g. http://134744072).
    if ":" in clean or clean.isdigit() or clean.startswith("0x"):
        return False
    return "." not in clean


def normalize_t3_endpoint(url: str) -> str:
    """Normalize a T3 Code origin or MCP URL to its `/mcp` endpoint."""
    raw = url.strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"t3code.endpoint must be an http(s) URL, got {url!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"t3code.endpoint must not include query or fragment, got {url!r}")
    if parsed.scheme == "http" and not _is_local_host(parsed.hostname):
        raise ValueError(
            f"t3code.endpoint {url!r} uses plain http to a public host — use https "
            "(http is allowed only for localhost, private IPs, and container hostnames)"
        )
    path = parsed.path.rstrip("/")
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if not path:
        return f"{origin}/mcp"
    return f"{origin}{path}"


class T3CodeTargetRoute(BaseModel):
    """Per-stage routing override targeting a specific T3 provider/model/options."""

    provider: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    options: dict[str, str | bool] = Field(default_factory=dict)

    def to_model_spec(self) -> str | None:
        """Format this route as a canonical `<provider>::<model>` spec if configured."""
        if self.provider and self.model:
            if T3_MODEL_SPEC_DELIMITER in self.model:
                return self.model
            return format_t3code_model_spec(self.provider, self.model)
        if self.model:
            return self.model
        if self.provider:
            return self.provider
        return None


class T3CodeFallbackConfig(BaseModel):
    """Fallback policy when a T3 provider fails or hits a usage limit.

    Enabled by default so a review finishes instead of stalling on one exhausted
    provider. It only spends what the deployment lists in ``targets``, which is
    empty by default, so nothing is used until targets are configured.
    """

    enabled: bool = True
    # Ordered fallback targets: either `<providerInstanceId>` or
    # `<providerInstanceId>::<model>`.
    targets: list[str] = Field(default_factory=list)
    on_usage_limit: bool = True
    on_error: bool = True

    @model_validator(mode="before")
    @classmethod
    def _accept_providers_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "providers" in data and "targets" not in data:
            copied = dict(data)
            copied["targets"] = copied.pop("providers")
            return copied
        return data


class T3CodeCrossModelCandidate(BaseModel):
    """A candidate reviewer target for cross-model and usage-aware selection."""

    provider: str
    model: str
    reasoning_effort: str | None = None
    usage_bucket: str | None = None
    options: dict[str, str | bool] = Field(default_factory=dict)

    def to_model_spec(self) -> str:
        if T3_MODEL_SPEC_DELIMITER in self.model:
            return self.model
        return format_t3code_model_spec(self.provider, self.model)


CrossModelStage = Literal[
    "review",
    "security",
    "simplicity",
    "verification",
    "summary",
    "dependency",
    "indexing",
    "chat",
]


class T3CodeCrossModelConfig(BaseModel):
    """Deployment-only cross-model and usage-aware reviewer routing."""

    enabled: bool = False
    stages: list[CrossModelStage] = Field(default_factory=lambda: ["review", "security"])
    usage_probes: bool = True
    usage_cache_ttl_seconds: int = Field(default=300, ge=30)
    max_usage_percent: float = Field(default=85.0, ge=0.0, le=100.0)
    # When set, usage goes first: cross-model family avoidance only chooses
    # among healthy candidates within `min_usage + max_usage_gap` percentage points.
    max_usage_gap: float | None = Field(default=None, ge=0.0, le=100.0)
    default_target: T3CodeCrossModelCandidate | None = None
    candidates: list[T3CodeCrossModelCandidate] = Field(default_factory=list)
    # Optional fast/light candidate pool for indexing, summary, and dependency stages.
    # Falls back to `candidates` when empty.
    light_candidates: list[T3CodeCrossModelCandidate] = Field(default_factory=list)
    subagent_window_seconds: int = Field(default=7200, ge=60)
    # Keep looking this long for the thread that wrote a PR. A PR's webhook usually arrives
    # before T3 Code links the PR to its thread. PRs without a thread wait the full time.
    author_wait_seconds: int = Field(default=0, ge=0, le=300)


class T3CodeConfig(BaseModel):
    """Deployment-only T3 Code backend settings (never overridable from repo `.mira.yaml`)."""

    endpoint: str = "http://127.0.0.1:3773/mcp"
    token_env: str = "MIRA_T3CODE_TOKEN"
    token_file: str | None = None
    # Optional minimal-scope session token (orchestration:read + orchestration:operate)
    # used solely for official WS `thread.delete` cleanup so Mira threads never clutter
    # T3 Code's Done/Archived views. Inference always stays on `token_file`/`token_env`.
    cleanup_token_env: str = "MIRA_T3CODE_CLEANUP_TOKEN"
    cleanup_token_file: str | None = None
    discover_models: bool = True
    discovery_ttl_seconds: int = Field(default=60, ge=0)
    timeout_seconds: int = Field(default=900, gt=0)
    wait_slice_seconds: int = Field(default=15, ge=1, le=60)
    max_concurrent_threads: int = Field(default=3, ge=1, le=20)
    # Default to read-only planning mode in an isolated Scratch workspace.
    runtime_mode: Literal["approval-required", "auto-accept-edits", "auto", "full-access"] = "auto"
    interaction_mode: Literal["plan", "default"] = "plan"
    workspace_mode: Literal["auto", "scratch", "project"] = "auto"
    project_id: str | None = None
    environment_id: str | None = None
    settle_threads: bool = True
    thread_cleanup: Literal["settle", "archive", "delete_cruft", "delete_all"] = "delete_all"
    title_prefix: str = "Mira Review"
    # Optional tag set on every Mira thread over WS `thread.tag.set` (needs the cleanup
    # token), so T3 Code clients can hide them and their notifications by tag.
    thread_tag: str | None = Field(default=None, max_length=64)
    max_prompt_chars: int = Field(default=115_000, ge=2_000, le=T3_MAX_MESSAGE_CHARS)
    routing: dict[str, T3CodeTargetRoute] = Field(default_factory=dict)
    fallback: T3CodeFallbackConfig = Field(default_factory=T3CodeFallbackConfig)
    cross_model: T3CodeCrossModelConfig = Field(default_factory=T3CodeCrossModelConfig)

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str) -> str:
        return normalize_t3_endpoint(value)

    @field_validator("thread_tag")
    @classmethod
    def _validate_thread_tag(cls, value: str | None) -> str | None:
        if value is None:
            return None
        tag = value.strip()
        if not tag:
            return None
        if any(ord(ch) < 32 or ord(ch) == 127 or ch in "\x85\u2028\u2029" for ch in tag):
            raise ValueError("t3code.thread_tag must be a single line of text")
        return tag

    @field_validator("routing")
    @classmethod
    def _validate_routing_keys(
        cls, value: dict[str, T3CodeTargetRoute]
    ) -> dict[str, T3CodeTargetRoute]:
        unknown = [k for k in value if k not in T3_ROUTING_STAGES]
        if unknown:
            raise ValueError(
                f"Unknown t3code.routing stage(s): {', '.join(sorted(unknown))}. "
                f"Valid stages: {', '.join(T3_ROUTING_STAGES)}"
            )
        return value


@dataclass(frozen=True)
class T3CodeModelSpec:
    """Parsed T3 Code model target."""

    provider_instance_id: str | None
    model: str | None


def format_t3code_model_spec(provider_instance_id: str | None, model: str | None) -> str:
    """Format a T3 provider instance ID and model slug into Mira's canonical string."""
    prov = (provider_instance_id or "").strip()
    mod = (model or "").strip()
    if prov and mod:
        return f"{prov}{T3_MODEL_SPEC_DELIMITER}{mod}"
    if prov:
        return prov
    return mod


def parse_t3code_model_spec(
    spec: str | None,
    *,
    default_provider: str | None = None,
    known_provider_ids: set[str] | None = None,
) -> T3CodeModelSpec:
    """Parse `<providerInstanceId>::<model>`, bare `<providerInstanceId>`, or bare `<model>`.

    Preserves slashes inside model slugs (e.g. `opencode::opencode/big-pickle`).
    """
    raw = (spec or "").strip()
    if not raw or raw in {"default", "t3code-default", "auto"}:
        return T3CodeModelSpec(provider_instance_id=default_provider, model=None)

    if T3_MODEL_SPEC_DELIMITER in raw:
        prov, mod = raw.split(T3_MODEL_SPEC_DELIMITER, 1)
        return T3CodeModelSpec(
            provider_instance_id=prov.strip() or default_provider,
            model=mod.strip() or None,
        )

    # Support friendly aliases for common provider IDs when a bare provider name is given.
    if known_provider_ids and raw in known_provider_ids:
        return T3CodeModelSpec(provider_instance_id=raw, model=None)

    if default_provider:
        return T3CodeModelSpec(provider_instance_id=default_provider, model=raw)

    # Bare identifier without a known provider list: if it looks like a provider
    # alias (no slash, no version-number pattern like gpt-6/claude-sonnet), treat
    # as provider hint unless matched against discovered models later.
    if "/" not in raw and not re.search(r"\d", raw):
        return T3CodeModelSpec(provider_instance_id=raw, model=None)

    return T3CodeModelSpec(provider_instance_id=None, model=raw)


@dataclass(frozen=True)
class T3OptionCapability:
    """A configurable model option advertised by T3 Code."""

    id: str
    values: tuple[str | bool, ...] = ()
    default: str | bool | None = None


@dataclass(frozen=True)
class T3ModelCapability:
    """A model advertised by a T3 Code provider instance."""

    id: str
    label: str | None = None
    options: tuple[T3OptionCapability, ...] = ()

    @property
    def display_label(self) -> str:
        return self.label or self.id

    def reasoning_option(self) -> T3OptionCapability | None:
        for known_id in KNOWN_REASONING_OPTION_IDS:
            for opt in self.options:
                if opt.id == known_id:
                    return opt
        return None


@dataclass(frozen=True)
class T3ProviderCapability:
    """A provider instance discovered from T3 Code's `orchestrator_capabilities`."""

    provider_instance_id: str
    driver_kind: str
    display_name: str
    models: tuple[T3ModelCapability, ...] = ()
    omitted_models: int = 0
    runtime_modes: tuple[str, ...] = ()
    can_run_child_task: bool = True
    constraints: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        disabled = any("disabled" in c.lower() for c in self.constraints)
        return not disabled and (self.can_run_child_task or bool(self.models))

    def supported_runtime_modes(self) -> tuple[str, ...]:
        return self.runtime_modes or T3_RUNTIME_MODE_ORDER

    def find_model(self, model_id: str) -> T3ModelCapability | None:
        for model in self.models:
            if model.id == model_id:
                return model
        return None


@dataclass(frozen=True)
class T3CapabilitiesSnapshot:
    """Parsed result of T3 Code's `orchestrator_capabilities` tool."""

    providers: tuple[T3ProviderCapability, ...] = ()
    runtime_mode: str = "approval-required"
    interaction_mode: str = "plan"
    features: dict[str, Any] = field(default_factory=dict)

    def available_providers(self) -> list[T3ProviderCapability]:
        return [p for p in self.providers if p.available]

    def find_provider(self, identifier: str) -> T3ProviderCapability | None:
        needle = identifier.strip().lower()
        if not needle:
            return None
        # Prefer available providers over disabled ones on every match pass.
        ordered = [p for p in self.providers if p.available] + [
            p for p in self.providers if not p.available
        ]
        # Exact instance ID first
        for p in ordered:
            if p.provider_instance_id.lower() == needle:
                return p
        # Exact driver kind or display name next
        for p in ordered:
            if p.driver_kind.lower() == needle or p.display_name.lower() == needle:
                return p
        # Friendly aliases (e.g. "claude" -> "claudeAgent", "gemini" -> "antigravity")
        alias_map = {
            "claude": ("claudeagent", "claude"),
            "claude-code": ("claudeagent", "claude"),
            "claude_code": ("claudeagent", "claude"),
            "gemini": ("antigravity", "gemini"),
            "google": ("antigravity", "gemini"),
            "openai": ("codex",),
            "opencode": ("opencode",),
        }
        for target_alias in alias_map.get(needle, ()):
            for p in ordered:
                if (
                    p.provider_instance_id.lower() == target_alias
                    or p.driver_kind.lower() == target_alias
                    or p.display_name.lower() == target_alias
                ):
                    return p
        return None

    def find_provider_for_model(
        self, model_id: str
    ) -> tuple[T3ProviderCapability, T3ModelCapability] | None:
        for p in self.available_providers():
            found = p.find_model(model_id)
            if found is not None:
                return p, found
        return None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> T3CapabilitiesSnapshot:
        providers: list[T3ProviderCapability] = []
        for raw_p in payload.get("providers") or []:
            if not isinstance(raw_p, dict):
                continue
            models: list[T3ModelCapability] = []
            for raw_m in raw_p.get("models") or []:
                if not isinstance(raw_m, dict) or not raw_m.get("id"):
                    continue
                opts: list[T3OptionCapability] = []
                for raw_o in raw_m.get("options") or []:
                    if not isinstance(raw_o, dict) or not raw_o.get("id"):
                        continue
                    opts.append(
                        T3OptionCapability(
                            id=str(raw_o["id"]),
                            values=tuple(raw_o.get("values") or ()),
                            default=raw_o.get("default"),
                        )
                    )
                models.append(
                    T3ModelCapability(
                        id=str(raw_m["id"]),
                        label=str(raw_m["label"]) if raw_m.get("label") else None,
                        options=tuple(opts),
                    )
                )
            providers.append(
                T3ProviderCapability(
                    provider_instance_id=str(raw_p.get("providerInstanceId") or ""),
                    driver_kind=str(raw_p.get("driverKind") or ""),
                    display_name=str(
                        raw_p.get("displayName") or raw_p.get("providerInstanceId") or ""
                    ),
                    models=tuple(models),
                    omitted_models=int(raw_p.get("omittedModels") or 0),
                    runtime_modes=tuple(str(m) for m in (raw_p.get("runtimeModes") or ())),
                    can_run_child_task=bool(raw_p.get("canRunChildTask", True)),
                    constraints=tuple(str(c) for c in (raw_p.get("constraints") or ())),
                )
            )
        return cls(
            providers=tuple(providers),
            runtime_mode=str(payload.get("runtimeMode") or "approval-required"),
            interaction_mode=str(payload.get("interactionMode") or "plan"),
            features=dict(payload.get("features") or {}),
        )


@dataclass
class T3ThreadExecutionRecord:
    """Diagnostic record for a single T3 Code thread execution."""

    thread_id: str
    run_id: str | None
    link: str | None
    provider_instance_id: str
    model: str
    executed_model: str | None
    purpose: str
    status: str
    duration_ms: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "link": self.link,
            "provider_instance_id": self.provider_instance_id,
            "model": self.model,
            "executed_model": self.executed_model,
            "purpose": self.purpose,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


def fold_t3code_aliases(cfg: Any) -> Any:
    """Fold `llm.routing` / `llm.fallback` aliases into `llm.t3code` (LLMConfig validator body)."""
    # Capture before the routing rebuild below marks every field as set.
    nested_fallback_set = "fallback" in cfg.t3code.model_fields_set
    if cfg.routing:
        merged_routing = dict(cfg.t3code.routing)
        for stage, route in cfg.routing.items():
            merged_routing.setdefault(stage, route)
        cfg.t3code = T3CodeConfig.model_validate(
            {**cfg.t3code.model_dump(), "routing": merged_routing}
        )
    if cfg.fallback is not None and not nested_fallback_set:
        cfg.t3code = cfg.t3code.model_copy(update={"fallback": cfg.fallback})
    return cfg
