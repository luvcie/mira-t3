# Mira × T3 Code Integration — Architecture Decision Record & Project Guide

> Persistent project document for the Mira × T3 Code self-hosted AI code review integration.
> Updated continuously as implementation, testing, and verification progress.

## 1. Status & Compatibility Matrix

| Component | Tested Version / Commit | License | Status |
|---|---|---|---|
| **Mira** (`miracodeai/mira`) | `v0.11.1` (`3070ce1`) | Apache-2.0 | Base upstream |
| **T3 Code** (`pingdotgg/t3code`) | `v0.1.14` (`numtide/llm-agents.nix`), MCP `2025-06-18` | MIT | Verified live on `127.0.0.1:3773` (`scratch: true` + `mcp-client` OAuth 2.1) |
| **Python / uv** | Python 3.13 / 3.14, `uv 0.13.0` | — | Verified |
| **Node / UI** | Node 24, React 19, Vite 8 | — | Verified |

### Secondary Reference Licenses (Verified)
- `alibaba/open-code-review`: Apache-2.0 (compatible)
- `openqodex/openqodex`: Apache-2.0 (compatible)
- `BridgLabs/opencodereview`: Source-available custom license (**do not copy code**)

---

## 2. Verified Interfaces

### 2.1 Mira Provider Contract (Verified in Source)
- **Protocol**: `LLMProviderProtocol` in `src/mira/llm/base.py`:
  - Attributes: `supports_json_mode`, `supports_tool_calling`, `total_prompt_tokens`, `total_completion_tokens`, plus optional duck-typed `supports_temperature`, `supports_max_tokens`, `config`.
  - Methods: `complete(...)`, `complete_with_tools(...)`, `complete_agentic(...)`, `review(...)`, `walkthrough(...)`, `count_tokens(...)`, `usage`.
- **Factory**: `create_llm(config: LLMConfig)` in `src/mira/llm/__init__.py` (hardcoded `if`-chain; no Python entry-point plugin mechanism exists in Mira v0.11.1).
- **Upstream Reference Pattern**: `CodexCLIProvider` in `src/mira/llm/codex_cli.py` demonstrates Mira's exact upstream convention for subscription-backed coding-agent providers (`supports_tool_calling = False`, `supports_temperature = False`, `supports_max_tokens = False`, schema-prompted JSON extraction, `complete_agentic` short-circuit to forced review, and `_DEPLOYMENT_ONLY_LLM_KEYS` isolation).
- **Embeddings & Streaming**: Verified **not used anywhere** in Mira (`0` embedding calls, `0` vector columns, `0` LLM SSE streams). All 16 LLM call sites use text completion, JSON mode, or tool-schema JSON.
- **Per-Stage Resolution**: `llm_config_for(purpose, base)` in `src/mira/dashboard/models_config.py` resolves `indexing`, `review`, and `security` tiers (extended cleanly by this integration to also support `verification`, `summary`, `dependency`, and `chat`).

### 2.2 T3 Code External Interfaces (Verified in Source)
- **Primary Transport — Streamable HTTP MCP (`/mcp`)**:
  - Protocol: JSON-RPC 2.0 over HTTP (`POST /mcp`, `DELETE /mcp` on close), MCP `2025-06-18` / `2026-07-28`, supporting both `application/json` and `text/event-stream` responses.
  - Strict Origin rejection: `McpHttpServer.ts` returns HTTP `403` if any `Origin` header is sent.
  - Auth: Dedicated MCP OAuth 2.1 (`POST /oauth/mcp/register` → `GET /oauth/mcp/authorize` [PKCE `S256`] → user approval or one-time approval code → `POST /oauth/mcp/token`), producing a 30-day `subject: "mcp-client"` Bearer token.
  - **Audience Isolation**: `mcp-client` tokens are rejected on `/ws` and all `/api/*` endpoints (`rejectMcpClientAudience`), have no `preview`/`device`/`issues` capabilities, and cannot call `terminal.*`, `filesystem.*`, `providers:manage`, `access:*`, or `relay:*`.
  - **Mode Ceiling & Narrowing**: Hard-capped by approved `AuthMcpClientAccess` (`read-only`, `approval-required`, `auto-accept-edits`, `auto`, `full-access`), and further narrowable per request via `T3-Mode-Limit: <runtimeMode>/<interactionMode>` (e.g., `auto/plan`).
  - **External Client Tools Verified**:
    - `orchestrator_capabilities` (lists all providers, models, per-model options, `runtimeModes`, constraints; default cap 8 models/provider, `search` queries the rest of large catalogs such as OpenCode/Cline)
    - `t3_environment_read` (health + `environmentId`)
    - `t3_project_list`
    - `t3_thread_launch` (`scratch: true` or `projectId` + `workspaceStrategy`, `modelSelection: {instanceId, model, options}`, `runtimeMode`, `interactionMode`, `title`, `message` [max `120_000` chars], `clientRequestId`) → returns `{threadId, projectId, runId, link}`
    - `t3_thread_wait` (`threadId`, `runId`, `timeoutMs`) → returns `{threadId, runId, status, timedOut}`
    - `t3_thread_read` (`threadId`, `view: "messages" | "activity"`, `limit`, `maxCharsPerItem: 20000`, `itemId`, `textOffset`) → returns `{thread, recentRuns, items, nextPosition, hasMore}`
    - `t3_thread_interrupt` (`threadId`, `runId`, `stop: true`, `reason`)
    - `t3_thread_organize` (`threadId`, `action: "settle" | "unsettle" | "archive" | ...`)
  - **External Client Non-Available Tools**: `delegate_task`, `task_status`, `task_cancel`, `create_threads`, `request_secret`, `preview_*`, `device_*`, `issues_*` are restricted to internal thread sessions (`thread_credential_required`). External clients use `t3_thread_launch` + `t3_thread_wait` + `t3_thread_read` + `t3_thread_interrupt` (the same pattern T3's own `t3 thread` CLI uses).
  - **Observed Live Providers on Host**: `codex`, `claudeAgent`, `grok`, `opencode`, `antigravity`, `acpRegistry_cline`, `freebuff` (plus disabled `cursor`, `fx`, `kiro`, `muse`, `pi`).
  - **Observed Provider Differences**:
    - Reasoning option IDs vary per provider/model: `reasoningEffort` (Codex, Grok), `effort` (Claude), `thought_level` (Antigravity), `variant` (OpenCode).
    - Supported `runtimeModes` vary per provider (e.g., Antigravity advertises `["approval-required", "auto-accept-edits", "full-access"]`, omitting `"auto"`).
    - OpenCode models use `provider/model` slugs (e.g., `opencode/big-pickle`, `opencode/deepseek-v4.1-flash-free`).
    - To preserve slashes unambiguously in Mira's single-string model fields, T3 Code targets use canonical syntax **`<providerInstanceId>::<model>`** (e.g., `claudeAgent::claude-sonnet-5-5`, `codex::gpt-6.2-sol`, `opencode::opencode/deepseek-v4.1-flash-free`, `antigravity::gemini-4-neon`).

---

## 3. Architectural Decision Record (ADR)

### Decision
Implement a **native, upstream-compatible `T3CodeProvider`** inside Mira (`src/mira/llm/t3code/`) talking directly to T3 Code's **Streamable HTTP MCP endpoint (`/mcp`)** over `httpx`, using zero new Python runtime dependencies.

### Alternatives Considered
1. **Official Mira external provider plugin mechanism**: Does not exist in Mira `v0.11.1` (`create_llm` is a hardcoded `if`-chain).
2. **Standalone OpenAI-compatible HTTP bridge**: Rejected as primary approach because OpenAI Chat Completions cannot cleanly express T3's dynamic provider/model/option discovery, multi-provider per-stage routing, `T3-Mode-Limit` read-only negotiation, thread cancellation (`t3_thread_interrupt`), usage-limit handling, or inspectable T3 thread links in Mira's dashboard — and adds a fragile extra daemon to operate.
3. **`t3 thread` CLI subprocess transport**: Evaluated as a host-only fallback, rejected as primary because it requires Node + local T3 state DB access (breaks Docker container isolation), does not expose `orchestrator_capabilities` discovery, and cannot pass `interactionMode: "plan"` cleanly.
4. **Heavy Mira fork**: Rejected. All T3 logic is isolated under `src/mira/llm/t3code/` with minimal surgical hooks in upstream files, keeping rebases onto `upstream/main` trivial and preserving upstream PR suitability.

### Expected Upstream Maintenance Burden
- **New isolated modules**: `src/mira/llm/t3code/` (`__init__.py`, `models.py`, `client.py`, `oauth.py`, `provider.py`, `profiles.py`, `cross_model.py`, `usage_probes.py`), `src/mira/core/auto_merge.py`, `src/mira/mcp/server.py`, `ui/mira/src/components/dashboard/t3code-settings-card.tsx`, `tests/test_t3code_*.py`, `tests/test_auto_merge.py`, `tests/test_cross_model.py`, `tests/test_mira_mcp.py`, `docs/t3code-integration.md`, `docker-compose.t3code.yml`, `.github/workflows/upstream-mira-sync.yml`.
- **Small surgical touches in upstream files**:
  - `src/mira/llm/__init__.py` (+4 lines in `create_llm`)
  - `src/mira/config.py` (T3 config fields, `_DEPLOYMENT_ONLY_LLM_KEYS`, review profiles, `auto_merge`)
  - `src/mira/error_messages.py` (T3 error catalog entries)
  - `src/mira/dashboard/models_config.py` (per-stage routing + T3 target resolution)
  - `src/mira/dashboard/model_catalog.py` (live T3 discovered models catalog)
  - `src/mira/dashboard/routers/admin.py` (`/api/settings/t3code*` endpoints + `backend == "t3code"`)
  - `src/mira/core/review_status.py` (stale-SHA review cancellation)
  - `src/mira/core/engine.py` (stage-specific LLMs, review profile application, T3 session diagnostics, reviewer model footer)
  - `src/mira/platforms/mentions.py`, `handlers.py`, `server.py`, `{github,gitlab,forgejo,bitbucket}/webhook.py` (profile review commands, `@mira explain`, draft-PR skip + ready-for-review triggers, auto-merge hook, shutdown thread cleanup)
  - `src/mira/cli.py` (`mira t3-auth`, `mira t3-status`, `mira mcp`, and `timeout_graceful_shutdown=3` for `mira serve`)
  - `ui/mira/src/pages/settings.tsx` (mount `T3CodeSettingsCard`)

---

## 4. Security Boundaries

1. **Least-privilege OAuth token**: Mira authenticates via an `mcp-client` OAuth token (`MIRA_T3CODE_TOKEN` or `t3code.token_file` with `0600` perms). T3 Code rejects this token on `/ws` and all `/api/*` endpoints.
2. **Read-only planning mode by default**: Mira launches review threads with `interactionMode: "plan"`, `scratch: true` (fresh empty workspace, zero access to personal repos), and sends `T3-Mode-Limit: <runtimeMode>/plan` on every MCP call.
3. **Untrusted `.mira.yaml` isolation**: All T3 execution, endpoint, auth, mode, concurrency, routing, and fallback fields are in `_DEPLOYMENT_ONLY_LLM_KEYS` and stripped from repository `.mira.yaml` overlays.
4. **Prompt injection framing**: Untrusted PR diffs, code, titles, and comments are explicitly framed as data-only content; instructions inside PRs are ignored, and reviewing agents never post GitHub comments, approve PRs, or edit code directly — Mira's trusted application layer validates every finding and line anchor before posting.
5. **Credential separation**: Mira never shares `GITHUB_TOKEN`, `DATABASE_URL`, or webhook secrets with T3 agents, and never silently inherits `T3_ACP_MCP_AUTHORIZATION` from a parent T3 agent session unless explicitly configured.
6. **Usage-limit & stale-run protection**: On timeout, cancellation, failure, or usage-limit detection, Mira calls `t3_thread_interrupt(threadId, stop=True)` so stale runs and T3's usage-limit auto-recovery timers cannot execute unexpectedly later.
7. **Fallback on by default, explicit targets**: `fallback.enabled` defaults to `true` so a review finishes instead of stalling on an exhausted provider. Only the targets listed in `fallback.targets` are used (empty by default), in order, so end the list with free models as a last resort.
8. **Safe logging**: Bearer tokens and `Authorization` headers are never logged or included in `safe_message` strings.

---

## 5. Known Limitations

1. **Prompt size cap (`120,000` chars)**: T3 Code's `t3_thread_launch.message` schema enforces `maxLength: 120_000`. Mira defaults `max_context_tokens` conservatively for T3 Code and validates prompt length before dispatch.
2. **Agentic tool loop**: Like `CodexCLIProvider`, `T3CodeProvider.complete_agentic` short-circuits cleanly to forced submission so each diff chunk completes in a single isolated T3 thread turn rather than burning N agent turns simulating OpenAI function calls.
3. **Catalog truncation on large providers**: `orchestrator_capabilities` returns up to 8 models per provider unless `search` is passed; Mira uses targeted `search` queries on demand when validating or browsing additional models (such as OpenCode or Cline).
4. **Exact token usage**: T3 Code MCP `t3_thread_read` does not currently expose per-turn prompt/completion token counts; Mira uses its deterministic token estimator (`count_tokens`) for budget/analytics accounting, matching `CodexCLIProvider`.
5. **Subscription terms**: Users remain responsible for ensuring automated reviews respect each provider's subscription terms and rate limits.

---

## 6. Capabilities Overview

- **Native T3 Code MCP Provider**: Dynamic provider/model/option discovery (`orchestrator_capabilities`), read-only `plan`-mode isolation, stale-SHA cancellation, graceful shutdown cleanup of in-flight threads, usage-limit circuit breaker, optional WS thread deletion (`thread_cleanup`), optional WS thread tagging so T3 Code can hide Mira's threads and their notifications (`thread_tag`), and fallback through an explicit, ordered target list.
- **Per-Stage & Cross-Model Routing**: Route `indexing`, `review`, `security`, `verification`, `summary`, `dependency`, and `chat` independently across T3 providers, with optional private cross-model + usage-aware selection (`cross_model.py` + `usage_probes.py`). A PR's webhook usually arrives before T3 Code links the PR to the thread that wrote it, so set `cross_model.author_wait_seconds` (0 by default, 300 at most) to keep looking for that long before reviewing. A PR no thread wrote waits the full time.
- **Review Profiles & Commands**: Built-in `fast`, `balanced`, `deep`, `security`, and custom profiles, plus `@mira deep-review`, `security-review`, `fast-review`, and `explain`.
- **Safe Auto-Approve & Auto-Merge**: Strictly opt-in deployment-only policy (`auto_merge`) requiring a complete 5/5 clean review, passing checks, zero unresolved bot threads, and SHA-locked merge. Works on GitHub and Forgejo (incl. Codeberg); other platforms are skipped. Forgejo is opt-in: add it to `auto_merge.platforms`, and write its `repos` and `allowed_authors` entries as `forgejo:owner/repo` and `forgejo:login` (unprefixed entries are GitHub-only, so a GitHub allowlist never covers a same-named Forgejo repo). On Forgejo, CI means the commit statuses on the head commit (Mira's own `Mira` status is ignored); Mira waits until CI reports at least one, so a repo without CI needs `require_ci_success: false` (set it for that repository under `overrides`, since at the top level it turns off CI enforcement for every enabled repository on both GitHub and Forgejo), the merge is pinned with `head_commit_id`, and Mira's token account needs write access and permission to merge into the base branch. Forgejo refuses approvals from a PR's author, so a PR opened by that account fails at the approve step and is not merged. Forgejo's API cannot resolve a review conversation, so an unresolved bot thread clears there in one of two ways: someone resolves it in Forgejo's web UI, or Mira's own fix verification on a later push confirms it fixed (with `review.auto_resolve_conversations`, on by default). Mira records the threads it confirmed in its app database (the `settings` table), so they stay resolved after a restart; the conversation itself stays open in Forgejo's UI. A thread nobody resolved and Mira has not confirmed fixed still blocks. CI waits on Forgejo are not resumed after a restart; the next review re-checks. `auto_merge.method` defaults to `repo`, which merges the way the repository is set to: Forgejo's `default_merge_style` (`merge`, `rebase`, `rebase-merge`, `squash` or `fast-forward-only`), or on GitHub merge commit, squash or rebase, the first the repository allows. Mira reads these from the repository with its own token, and falls back to a merge commit when it cannot read them or the default is "manually merged". With `fast-forward-only`, a merge is refused whenever the base branch has moved since the PR was pushed. Set `merge`, `squash`, `rebase` or `auto` to override the repository. `auto_merge.overrides` replaces settings for one repository, keyed `owner/repo` or `forgejo:owner/repo`; anything an override leaves out is inherited, a list replaces the shared list, and `platforms` and `repos` can't be overridden, so an override never adds a repository to `repos`. `request_changes` (off by default, GitHub and Forgejo) submits a "changes requested" review when a review finds a blocker, warning or key issue; suggestions and nitpicks don't count. Mira's next approval is what clears it, so it needs `approve: true` and is only used on PRs Mira could approve: never on drafts, or PRs ruled out by `allowed_authors`, `allow_forks`, `block_labels` or `exclude_paths`. Whether a request blocks merging is the forge's branch protection setting. `merge_authors` limits merging to those authors' PRs while every eligible PR is still approved; `allowed_authors` still decides who is eligible.
- **Dashboard & MCP Control**: Live T3 Code settings card (`T3CodeSettingsCard`), session links in activity, and `mira mcp` stdio JSON-RPC server (13 tools).

---

## 7. Live Verification & Multi-Provider Benchmark

Controlled dry-run benchmark executed live against T3 Code (`http://127.0.0.1:13773/mcp`) on a Python diff with **3 ground-truth defects** (SQL injection via f-string, fail-open auth bypass when `user is None`, unchecked `None` dereference in `apply_coupon`), `interactionMode: "plan"`, isolated non-repository sandbox workspace, zero LLM API keys:

| Provider | Model Spec | Latency | Recall (Ground Truth) | Inline Comments | False Positives | T3 Sessions |
|---|---|---|---|---|---|---|
| **Gemini (Antigravity)** | `antigravity::gemini-4-hydrogen` | `68.6 s` | **3 / 3 (100%)** | 4 (3 bugs + test coverage) | 0 | 2 (settled) |
| **Claude Code** | `claudeAgent::claude-haiku-5-5` | `102.8 s` | **3 / 3 (100%)** | 4 (3 bugs + test coverage) | 0 | 2 (settled) |
| **OpenCode** | `opencode::opencode/deepseek-v4.1-flash-free` | `103.4 s` | **3 / 3 (100%)** | 5 (3 bugs + missing `conn.commit()` + tests) | 0 | 2 (settled) |
| **Codex** | `codex::gpt-6.2-sol` | `184.1 s` | **3 / 3 (100%)** | 4 (3 bugs + test coverage) | 0 | 2 (settled) |

Verified behaviors:
- Dedicated least-privilege `mcp-client` OAuth 2.1 token (`scopes: orchestration:read orchestration:operate`, `0600` token file) verified live on T3 Code `v0.1.14` (`http://127.0.0.1:3773/mcp`).
- Dynamic provider/model/option discovery (`mira t3-status` and `GET /api/settings/t3code/status`) across Codex, Claude, OpenCode, Antigravity (Gemini), Cline, and Freebuff.
- Isolated `scratch: true` workspace execution verified live (`12s` round-trip, zero access to personal repositories).
- Automatic `runtimeMode` negotiation (Antigravity negotiated to `auto-accept-edits` since it omits `auto`; reasoning effort mapped to `thought_level` / `effort` / `reasoningEffort` / `variant`).
- Automatic `workspace_mode: auto` fallback to an isolated non-repository sandbox project if `T3CODE_HOME` sits inside a Git repository and Scratch is disabled.
- All automated tests pass: `tests/test_t3code_provider.py`, `tests/test_t3code_contract.py`, full upstream Mira pytest suite, `ruff check`, and `ui/mira` `npm run typecheck && npm run build`.

---

## 8. Self-Hosted Deployment & Operations Runbook

### 8.1 Quick Start (Host-local or Docker Compose)
1. **Authorize Mira with T3 Code (once, least-privilege MCP OAuth 2.1)**:
   ```bash
   # Interactive browser approval:
   uv run mira t3-auth --endpoint http://127.0.0.1:3773/mcp --token-file ./secrets/t3code.token

   # Or headless with a one-time pairing / approval code from T3 Code:
   code="$(t3 auth pairing create --ttl 2m --label 'Mira OAuth' --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["credential"])')"
   uv run mira t3-auth --endpoint http://127.0.0.1:3773/mcp \
     --approval-code "$code" --access auto --token-file ./secrets/t3code.token
   unset code
   ```
   *(If running T3 Code dev desktop on port `13773`, use `http://127.0.0.1:13773/mcp`.)*

2. **Verify discovery**:
   ```bash
   MIRA_T3CODE_TOKEN="$(cat ./secrets/t3code.token)" \
   MIRA_T3CODE_ENDPOINT="http://127.0.0.1:3773/mcp" \
   uv run mira t3-status
   ```

3. **Configure Mira**:
   - Copy `.env.t3code.example` → `.env` and fill in your GitHub App ID, private key, webhook secret, and `MIRA_T3CODE_TOKEN` (no LLM API keys needed).
   - Copy `mira.t3code.yaml.example` → `mira.t3code.yaml` and configure default model, per-stage `llm.routing`, and `review.profile`.

4. **Start / Stop**:
   - **Host-local**:
     ```bash
     MIRA_CONFIG=./mira.t3code.yaml uv run --extra serve mira serve --host 127.0.0.1 --port 8000
     ```
   - **Docker Compose**:
     ```bash
     docker compose -f docker-compose.t3code.yml up -d --build
     # Healthcheck:
     curl -sf http://127.0.0.1:8000/health
     # Stop:
     docker compose -f docker-compose.t3code.yml down
     ```
   - **Container → Host T3 Code networking**: Ensure T3 Code listens on a host-bridge reachable address or use a localhost reverse proxy / container host networking (`network_mode: host` on Linux) rather than exposing T3 Code publicly.

5. **GitHub App / Webhook setup**:
   - Point your GitHub App webhook URL (e.g. via Tailscale Funnel / Cloudflare Tunnel / reverse proxy to Mira port `8000` only — **never** expose T3 Code!) at `https://<your-mira-host>/github/webhook` (alias `/webhook`).
   - Grant permissions: `Pull requests: Read & write`, `Contents: Read`, `Checks: Read & write`, `Issues: Read & write` (for `@mira` comment triggers).
   - Subscribe to events: `Pull request`, `Pull request review comment`, `Issue comment`, `Push`.

6. **Optional Mira MCP server (control Mira from T3 Code or any MCP client)**:
   ```bash
   mira mcp --url http://127.0.0.1:8000 --password-file "$MIRA_INDEX_DIR/initial_admin_password"
   ```
   Exposes 13 stdio JSON-RPC 2.0 tools (`mira_status`, `mira_models_get`, `mira_models_set`, `mira_repos_list`, `mira_repo_detail`, `mira_repos_sync`, `mira_index_start`, `mira_index_cancel`, `mira_index_status`, `mira_reviews_activity`, `mira_rules_list`, `mira_rules_manage`, `mira_blast_radius`) talking directly to Mira's authenticated dashboard API.

### 8.2 Troubleshooting
- **`t3code_auth_failed` (HTTP 401/403)**: Re-run `mira t3-auth` (OAuth tokens expire after 30 days) and verify no reverse proxy injects an `Origin` header toward `/mcp`.
- **`Threads without a project are off`**: Your `T3CODE_HOME` is inside a Git checkout. Either leave `workspace_mode: auto` with an empty non-repo `"No project"` / `"mira-sandbox"` project in T3 Code, or set `llm.t3code.project_id` to a dedicated empty directory project.
- **`t3code_needs_input`**: The agent requested interactive approval. Ensure your OAuth approval level is at least `auto` (or `auto-accept-edits` for Antigravity) while keeping `interaction_mode: plan`.
- **`t3code_usage_limit`**: The selected provider reached its subscription quota. Either wait for reset or explicitly opt in to `llm.fallback.enabled: true` with your chosen fallback targets.

### 8.3 Upstream Maintenance, Backup & Rollback
- **Upstream sync**: `.github/workflows/upstream-mira-sync.yml` checks `miracodeai/mira` weekly, tests merging upstream, runs `test_t3code_contract.py` + `test_t3code_provider.py` + full pytest + UI build, and opens an update PR only when green.
- **Sync PRs skip review**: set `review.skip_branches: ["chore/upstream-sync-*"]` so Mira does not spend a full review on already-reviewed upstream code. `@bot review` still works on them.
- **Fork layout**: fork-only code lives in its own modules so upstream merges only touch short hook lines:
  - `src/mira/llm/t3code/`: T3 Code provider, OAuth, cross-model selection, profiles, usage probes.
  - `src/mira/fork/`: stage routing, PR reactions and the auto-merge hook, reviewer attribution, resolved-thread prompt block, Forgejo threads Mira verified fixed, profile commands, T3 Code CLI commands, dashboard routes, model catalog, error texts, config models.
  - `src/mira/core/auto_merge.py`, `src/mira/mcp/`, `ui/mira/src/lib/api/t3code.ts` and `ui/mira/src/components/dashboard/t3code-settings-card.tsx`.
  - Upstream files keep only imports and calls into these. New fork features should follow the same pattern; the exceptions are changes to core behaviour, such as `core/review_status.py` stale-SHA cancellation, config fields on upstream models, and provider reaction methods.
- **Backup**: Back up the persistent `mira_data` Docker volume (`/data/index`, containing `_app.db` and per-repo SQLite index DBs) before upgrades.
- **Rollback**: Stop container, restore the `mira_data` snapshot, check out the previous pinned commit/tag, and run `docker compose -f docker-compose.t3code.yml up -d --build`.

---

## 9. Secondary Project Evaluation (Phase 12)

### Alibaba Open Code Review (`alibaba/open-code-review`, Apache-2.0)
- **What it provides**: Go CLI (`ocr`) combining deterministic file selection/bundling, language-specific rules, external comment positioning/reflection, and agent skills.
- **Overlap with Mira**: Mira already natively implements deterministic priority ranking & file filtering (`priority.py`, `file_filter.py`), diff chunking (`chunker.py`), hunk line-anchoring + `existing_code` citation verification (`response_parser.py`), self-critique reflection (`self_critique`), deterministic OSV + secrets scanning, and per-language/global custom rules (`file_types.py`, `footguns.py`, `/rules`).
- **Decision**: **Do not integrate the `ocr` Go binary.** Adding a second review runtime inside agent workspaces would weaken Mira's isolated `scratch`/`plan`-mode boundary and duplicate pipelines for high maintenance cost. Teams wanting specific Apache-2.0 language rules from Alibaba OCR can paste them directly into Mira's existing Global Rules (`/rules`) with zero code changes.

### OpenQodex (`openqodex/openqodex`, Apache-2.0) & BridgLabs (`BridgLabs/opencodereview`, source-available)
- **OpenQodex**: Useful pattern of keeping PR review strictly read-only and separate from code edits — reinforced in our `interaction_mode: plan` + Mira-trusted publication architecture.
- **BridgLabs**: Custom source-available license; **no code copied**.
