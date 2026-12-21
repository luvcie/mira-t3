"""Streamable HTTP MCP client for T3 Code (`/mcp`).

Implements the exact MCP 2025-06-18 JSON-RPC 2.0 Streamable HTTP handshake used
by T3 Code's ``McpHttpServer.ts`` and ``AcpMcpStdioBridge.ts`` using Mira's
existing ``httpx`` dependency (zero additional runtime packages).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import suppress
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from mira import __version__ as _mira_version
from mira.llm.t3code.models import T3CapabilitiesSnapshot, normalize_t3_endpoint

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-06-18"
READ_ITEM_MAX_CHARS = 20_000
_MAX_PAGINATION_PAGES = 50
_MAX_ITEM_CHARS = 500_000


class T3CodeMcpError(Exception):
    """Structured error raised by ``T3CodeMcpClient``."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        retriable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.retriable = retriable


def _parse_sse_json_payloads(body: str) -> list[dict[str, Any]]:
    """Extract JSON-RPC objects from a `text/event-stream` HTTP response body."""
    payloads: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        joined = "\n".join(data_lines).strip()
        data_lines.clear()
        if not joined or joined == "[DONE]":
            return
        try:
            parsed = json.loads(joined)
        except json.JSONDecodeError:
            return
        if isinstance(parsed, list):
            payloads.extend(item for item in parsed if isinstance(item, dict))
        elif isinstance(parsed, dict):
            payloads.append(parsed)

    for line in body.splitlines():
        if not line.strip():
            _flush()
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    _flush()
    return payloads


def _decode_response_payloads(response: httpx.Response) -> list[dict[str, Any]]:
    """Decode either JSON or SSE MCP response bodies into JSON-RPC envelopes."""
    text = response.text.strip()
    if not text:
        return []
    content_type = (response.headers.get("content-type") or "").lower()
    if "text/event-stream" in content_type or text.startswith(("event:", "data:")):
        return _parse_sse_json_payloads(text)
    try:
        parsed = response.json()
    except Exception as exc:
        raise T3CodeMcpError(
            f"T3 Code MCP returned non-JSON response (HTTP {response.status_code}): {text[:200]}",
            status_code=response.status_code,
            error_code="invalid_json",
            retriable=False,
        ) from exc
    if isinstance(parsed, list):
        return [entry for entry in parsed if isinstance(entry, dict)]
    if isinstance(parsed, dict):
        return [parsed]
    return []


def _extract_tool_failure(result: dict[str, Any]) -> tuple[str | None, str]:
    """Extract `(code, message)` from a `CallToolResult` with `isError=True`."""
    content = result.get("content") or []
    text = ""
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text = part["text"]
                break
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("message"):
                return (
                    str(parsed.get("code")) if parsed.get("code") else None,
                    str(parsed["message"]),
                )
        except json.JSONDecodeError:
            pass
        return None, text
    return None, "T3 Code MCP tool call failed."


def _extract_tool_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Extract structured JSON content from a successful MCP `CallToolResult`."""
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    content = result.get("content") or []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                try:
                    parsed = json.loads(part["text"])
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    return {"text": part["text"]}
    return {}


class T3CodeMcpClient:
    """Async MCP Streamable HTTP session client for T3 Code.

    Security invariants:
    - Never sends an ``Origin`` header (T3 Code rejects browser origins with 403).
    - Never logs bearer tokens or raw ``Authorization`` headers.
    - Optionally sends ``T3-Mode-Limit: <runtimeMode>/<interactionMode>`` so T3
      Code enforces the narrowed ceiling server-side on every request.
    """

    def __init__(
        self,
        endpoint: str,
        bearer_token: str,
        *,
        mode_limit: str | None = None,
        client_name: str = "mira-reviewer",
        client_version: str = _mira_version,
        http_timeout: float = 90.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.endpoint = endpoint
        self._bearer_token = bearer_token.strip()
        if self._bearer_token.lower().startswith("bearer "):
            self._bearer_token = self._bearer_token[7:].strip()
        self.mode_limit = mode_limit
        self.client_name = client_name
        self.client_version = client_version
        self._http_timeout = http_timeout
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._session_id: str | None = None
        self._protocol_version: str | None = None
        self._next_id = 0
        self._initialized = False

    def _headers(self, *, include_content_type: bool = True) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self._bearer_token}",
        }
        if include_content_type:
            headers["Content-Type"] = "application/json"
        if self._session_id:
            headers["MCP-Session-Id"] = self._session_id
        if self._protocol_version:
            headers["MCP-Protocol-Version"] = self._protocol_version
        if self.mode_limit:
            headers["T3-Mode-Limit"] = self.mode_limit
        return headers

    async def __aenter__(self) -> T3CodeMcpClient:
        await self.initialize()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _ensure_http_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._http_timeout, connect=10.0),
                transport=self._transport,
                follow_redirects=False,
            )
        return self._client

    async def _send(
        self,
        message: dict[str, Any],
        *,
        timeout: float | None = None,
        _ping_depth: int = 0,
    ) -> list[dict[str, Any]]:
        client = self._ensure_http_client()
        post_kwargs: dict[str, Any] = {
            "headers": self._headers(include_content_type=True),
            "json": message,
        }
        if timeout is not None:
            post_kwargs["timeout"] = httpx.Timeout(timeout, connect=10.0)
        try:
            response = await client.post(self.endpoint, **post_kwargs)
        except httpx.TimeoutException as exc:
            raise T3CodeMcpError(
                f"Timed out talking to T3 Code MCP endpoint {self.endpoint}",
                error_code="timeout",
                retriable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise T3CodeMcpError(
                f"Cannot reach T3 Code MCP endpoint {self.endpoint}: {exc.__class__.__name__}",
                error_code="unreachable",
                retriable=True,
            ) from exc

        session_header = response.headers.get("mcp-session-id")
        if session_header:
            self._session_id = session_header

        if response.status_code in (401, 403):
            raise T3CodeMcpError(
                f"T3 Code MCP authentication rejected (HTTP {response.status_code}). "
                "Verify MIRA_T3CODE_TOKEN / t3code.token_file and client approval level.",
                status_code=response.status_code,
                error_code="unauthorized",
                retriable=False,
            )
        if response.status_code >= 500 or response.status_code == 429:
            raise T3CodeMcpError(
                f"T3 Code MCP endpoint returned HTTP {response.status_code}",
                status_code=response.status_code,
                error_code="server_error",
                retriable=True,
            )
        if not response.is_success:
            raise T3CodeMcpError(
                f"T3 Code MCP endpoint returned HTTP {response.status_code}: "
                f"{response.text[:300].strip()}",
                status_code=response.status_code,
                error_code="http_error",
                retriable=False,
            )

        envelopes = _decode_response_payloads(response)
        results: list[dict[str, Any]] = []
        for envelope in envelopes:
            res = envelope.get("result")
            if isinstance(res, dict) and isinstance(res.get("protocolVersion"), str):
                self._protocol_version = res["protocolVersion"]
            # Respond to server-initiated ping requests cleanly (bounded depth).
            if "id" in envelope and isinstance(envelope.get("method"), str):
                if _ping_depth < 3:
                    reply = (
                        {"jsonrpc": "2.0", "id": envelope["id"], "result": {}}
                        if envelope["method"] == "ping"
                        else {
                            "jsonrpc": "2.0",
                            "id": envelope["id"],
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    )
                    await self._send(reply, timeout=15.0, _ping_depth=_ping_depth + 1)
                continue
            results.append(envelope)
        return results

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self._next_id += 1
        req_id = f"mira-{self._next_id}"
        envelopes = await self._send(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
            timeout=timeout,
        )
        matched = next((env for env in envelopes if env.get("id") == req_id), None)
        if matched is None:
            raise T3CodeMcpError(
                f"T3 Code MCP {method} returned no matching JSON-RPC reply.",
                error_code="missing_reply",
                retriable=True,
            )
        if "error" in matched and matched["error"] is not None:
            err = matched["error"]
            detail = err.get("message") if isinstance(err, dict) else str(err)
            raise T3CodeMcpError(
                f"T3 Code MCP {method} failed: {detail}",
                error_code="jsonrpc_error",
                retriable=False,
            )
        result = matched.get("result")
        return result if isinstance(result, dict) else {}

    async def initialize(self) -> None:
        """Perform MCP `initialize` + `notifications/initialized` handshake."""
        if self._initialized:
            return
        await self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": self.client_name,
                    "version": self.client_version,
                },
            },
        )
        await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True

    async def close(self) -> None:
        """Terminate the MCP session (`DELETE /mcp`) and close HTTP sockets."""
        if self._client is None:
            return
        try:
            if self._session_id:
                with suppress(Exception):
                    await self._client.delete(
                        self.endpoint,
                        headers=self._headers(include_content_type=False),
                        timeout=5.0,
                    )
        finally:
            await self._client.aclose()
            self._client = None
            self._session_id = None
            self._initialized = False

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Call an MCP tool and decode its structured result."""
        if not self._initialized:
            await self.initialize()
        raw = await self._request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            timeout=timeout,
        )
        if raw.get("isError") is True:
            code, detail = _extract_tool_failure(raw)
            retriable = code in {"internal_error", "temporarily_unavailable", "timeout"}
            raise T3CodeMcpError(
                f"T3 Code tool `{tool_name}` failed: {detail}",
                error_code=code or "tool_error",
                retriable=retriable,
            )
        return _extract_tool_payload(raw)

    # ── High-level typed T3 Code MCP operations ──────────────────────

    async def get_environment(self, *, environment_id: str | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if environment_id:
            args["environmentId"] = environment_id
        return await self.call_tool("t3_environment_read", args)

    async def discover_capabilities(
        self,
        *,
        search: str | None = None,
        environment_id: str | None = None,
    ) -> T3CapabilitiesSnapshot:
        args: dict[str, Any] = {}
        if search:
            args["search"] = search
        if environment_id:
            args["environmentId"] = environment_id
        payload = await self.call_tool("orchestrator_capabilities", args)
        return T3CapabilitiesSnapshot.from_payload(payload)

    async def list_projects(
        self,
        *,
        environment_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        projects: list[dict[str, Any]] = []
        cursor: int | None = 0
        for _ in range(_MAX_PAGINATION_PAGES):
            if cursor is None:
                break
            args: dict[str, Any] = {"cursor": cursor, "limit": limit}
            if environment_id:
                args["environmentId"] = environment_id
            page = await self.call_tool("t3_project_list", args)
            batch = page.get("projects") or []
            if isinstance(batch, list):
                projects.extend(item for item in batch if isinstance(item, dict))
            next_cursor = page.get("nextCursor")
            if (
                isinstance(next_cursor, int)
                and not isinstance(next_cursor, bool)
                and next_cursor > cursor
            ):
                cursor = next_cursor
            else:
                break
        return projects

    async def list_threads(
        self,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
        include_subagents: bool = False,
        limit: int = 40,
        environment_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "limit": limit,
            "includeSubagents": include_subagents,
        }
        if project_id:
            args["projectId"] = project_id
        elif all_projects:
            args["allProjects"] = True
        if environment_id:
            args["environmentId"] = environment_id
        return await self.call_tool("t3_thread_list", args)

    async def launch_thread(
        self,
        *,
        title: str,
        message: str,
        model_selection: dict[str, Any],
        runtime_mode: str,
        interaction_mode: str,
        scratch: bool = True,
        project_id: str | None = None,
        workspace_strategy: dict[str, Any] | None = None,
        environment_id: str | None = None,
        client_request_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "title": title[:512],
            "message": message,
            "modelSelection": model_selection,
            "runtimeMode": runtime_mode,
            "interactionMode": interaction_mode,
        }
        if scratch and not project_id:
            args["scratch"] = True
        elif project_id:
            args["projectId"] = project_id
            if workspace_strategy:
                args["workspaceStrategy"] = workspace_strategy
        if environment_id:
            args["environmentId"] = environment_id
        if client_request_id:
            args["clientRequestId"] = client_request_id
        return await self.call_tool("t3_thread_launch", args)

    async def wait_thread(
        self,
        *,
        thread_id: str,
        run_id: str | None = None,
        timeout_ms: int = 15_000,
        environment_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "threadId": thread_id,
            "timeoutMs": timeout_ms,
        }
        if run_id:
            args["runId"] = run_id
        if environment_id:
            args["environmentId"] = environment_id
        http_timeout = max(self._http_timeout, (timeout_ms / 1000.0) + 30.0)
        return await self.call_tool("t3_thread_wait", args, timeout=http_timeout)

    async def read_thread(
        self,
        *,
        thread_id: str,
        view: str = "messages",
        limit: int = 100,
        run_limit: int = 5,
        max_chars_per_item: int = READ_ITEM_MAX_CHARS,
        after_position: int | None = None,
        item_id: str | None = None,
        text_offset: int | None = None,
        environment_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "threadId": thread_id,
            "view": view,
            "limit": limit,
            "runLimit": run_limit,
            "maxCharsPerItem": max_chars_per_item,
        }
        if after_position is not None:
            args["afterPosition"] = after_position
        if item_id is not None:
            args["itemId"] = item_id
        if text_offset is not None:
            args["textOffset"] = text_offset
        if environment_id:
            args["environmentId"] = environment_id
        return await self.call_tool("t3_thread_read", args)

    async def read_full_item_text(
        self,
        *,
        thread_id: str,
        item: dict[str, Any],
        environment_id: str | None = None,
    ) -> str:
        """Reassemble truncated assistant or error text across `textOffset` pages."""
        text = str(item.get("text") or "")
        item_id = item.get("itemId")
        truncated = bool(item.get("textTruncated"))
        next_offset = item.get("nextTextOffset")
        prev_offset = 0
        for _ in range(_MAX_PAGINATION_PAGES):
            if not (
                truncated
                and isinstance(next_offset, int)
                and not isinstance(next_offset, bool)
                and next_offset > prev_offset
                and isinstance(item_id, str)
                and len(text) < _MAX_ITEM_CHARS
            ):
                break
            prev_offset = next_offset
            page = await self.read_thread(
                thread_id=thread_id,
                item_id=item_id,
                text_offset=next_offset,
                run_limit=1,
                max_chars_per_item=READ_ITEM_MAX_CHARS,
                environment_id=environment_id,
            )
            items = page.get("items") or []
            chunk = next(
                (c for c in items if isinstance(c, dict) and c.get("itemId") == item_id), None
            )
            if chunk is None:
                break
            text += str(chunk.get("text") or "")
            truncated = bool(chunk.get("textTruncated"))
            next_offset = chunk.get("nextTextOffset")
        return text

    async def interrupt_thread(
        self,
        *,
        thread_id: str,
        run_id: str | None = None,
        stop: bool = True,
        reason: str | None = None,
        environment_id: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "threadId": thread_id,
            "stop": stop,
        }
        if run_id and not stop:
            args["runId"] = run_id
        if reason:
            args["reason"] = reason[:2000]
        if environment_id:
            args["environmentId"] = environment_id
        return await self.call_tool("t3_thread_interrupt", args, timeout=15.0)

    async def organize_thread(
        self,
        *,
        thread_id: str,
        action: str | None = None,
        settled: bool = True,
        environment_id: str | None = None,
    ) -> dict[str, Any]:
        resolved_action = action or ("settle" if settled else "unsettle")
        args: dict[str, Any] = {
            "threadId": thread_id,
            "action": resolved_action,
        }
        if environment_id:
            args["environmentId"] = environment_id
        return await self.call_tool("t3_thread_organize", args, timeout=15.0)


async def delete_thread_via_ws(
    endpoint: str,
    *,
    thread_id: str,
    token: str,
    timeout: float = 15.0,
) -> bool:
    """Delete a Mira-created T3 Code thread via T3 Code's official WS `thread.delete` RPC.

    Requires a bearer session token with `orchestration:operate` scope (distinct from
    the `mcp-client` OAuth token, which T3 Code intentionally isolates from `/ws`).
    Returns True when T3 Code confirms `Exit/Success`, False otherwise.
    """
    return await _dispatch_thread_command_via_ws(
        endpoint,
        {
            "type": "thread.delete",
            "commandId": f"mira-del-{uuid.uuid4().hex}",
            "threadId": thread_id,
        },
        token=token,
        timeout=timeout,
    )


async def tag_thread_via_ws(
    endpoint: str,
    *,
    thread_id: str,
    tag: str,
    token: str,
    timeout: float = 15.0,
) -> bool:
    """Tag a Mira-created T3 Code thread via T3 Code's WS `thread.tag.set` command.

    T3 Code clients can hide tagged threads (`hideTaggedThreads` with `hiddenThreadTags`),
    which also keeps their notifications quiet. Uses the same session token as deletion.
    Returns True when T3 Code confirms `Exit/Success`, False otherwise.
    """
    return await _dispatch_thread_command_via_ws(
        endpoint,
        {
            "type": "thread.tag.set",
            "commandId": f"mira-tag-{uuid.uuid4().hex}",
            "threadId": thread_id,
            "tag": tag,
            "tagged": True,
        },
        token=token,
        timeout=timeout,
    )


async def _dispatch_thread_command_via_ws(
    endpoint: str,
    command: dict[str, Any],
    *,
    token: str,
    timeout: float,
) -> bool:
    """Send one orchestration command over T3 Code's `/ws` and report whether it succeeded."""
    try:
        import websockets
    except ImportError:
        return False

    parsed = urlparse(normalize_t3_endpoint(endpoint))
    http_origin = f"{parsed.scheme}://{parsed.netloc}"
    ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    clean_token = token.strip()
    if clean_token.lower().startswith("bearer "):
        clean_token = clean_token[7:].strip()

    async with httpx.AsyncClient(
        base_url=http_origin, timeout=httpx.Timeout(timeout, connect=10.0)
    ) as http_client:
        ticket_resp = await http_client.post(
            "/api/auth/websocket-ticket/rpc",
            headers={"Authorization": f"Bearer {clean_token}"},
        )
        if ticket_resp.status_code >= 400:
            return False
        ticket = str(ticket_resp.json().get("ticket") or "")
        if not ticket:
            return False

    ws_url = (
        f"{ws_scheme}://{parsed.netloc}/ws"
        f"?orchestrationProtocol=2&wsTicket={quote(ticket, safe='')}"
    )
    req_id = "1"
    payload = {
        "_tag": "Request",
        "id": req_id,
        "tag": "orchestration.dispatchCommand",
        "payload": command,
        "headers": [],
    }
    deadline = time.monotonic() + timeout
    async with websockets.connect(ws_url, origin="t3code://app", open_timeout=timeout) as ws:
        await ws.send(json.dumps(payload))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except TimeoutError:
                return False
            try:
                msg = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("requestId") == req_id and msg.get("_tag") == "Exit":
                exit_obj = msg.get("exit")
                return isinstance(exit_obj, dict) and exit_obj.get("_tag") == "Success"
