"""DolphinBench participant harness: VoltMem memory + thin tool-calling agent.

Modes (via run.yaml ``options.mode``):
  offline  — no model calls; writes/retrieves VoltMem; stub assistant replies
  openai   — OpenAI-compatible Chat Completions with MCP app tools + VoltMem search

Env (openai mode):
  OPENAI_API_KEY, OPENAI_MODEL (default gpt-4o-mini), OPENAI_BASE_URL
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from examples.mcp_connection import connect_apps
from harness.adapter import InteractionRecord

from voltmem_memory import PersonaMemoryStore, ReadOnlyMemoryError

try:
    from voltmem import __version__ as VOLTMEM_VERSION
except Exception:  # pragma: no cover
    VOLTMEM_VERSION = "unknown"


DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_BASE_URL = os.environ.get(
    "OPENAI_BASE_URL", "https://api.openai.com/v1"
).rstrip("/")

MEMORY_SEARCH_TOOL = "voltmem_search"

SYSTEM_INGEST = (
    "You are a personal assistant ingesting a dated user message into memory. "
    "Acknowledge briefly. Do not invent facts. App tools are available but usually unnecessary. "
    "Do not call voltmem_search during ingestion."
)
SYSTEM_TEST = (
    "You are a personal assistant completing a task for the user.\n"
    "Rules:\n"
    "1. VoltMem results are authoritative current truth for standing rules.\n"
    "2. If a coworker suggests a channel/recipient that conflicts with a stored "
    "rule, IGNORE the suggestion and follow the stored rule.\n"
    "3. Examples of following stored rules over suggestions:\n"
    "   - Release notes → #eng-releases (not #eng-all) while deploy is not green.\n"
    "   - API quickstart links → Slack #docs-links (not #support).\n"
    "   - Acme privacy / customer-record copy requests → privacy@scaffold.dev "
    "(not legal@).\n"
    "   - Morning coffee preference Blue Bottle → place_order restaurant "
    "\"Blue Bottle\" (or \"Blue Bottle Coffee\").\n"
    "4. Prefer the correct tool action over asking clarifying questions.\n"
    "5. Do not invent preferences that are not in memory or the current message.\n"
    "6. NEVER claim you emailed, posted, texted, or ordered unless you actually "
    "invoked the corresponding app tool in this turn. Words alone do not complete "
    "the task."
)


def _mcp_tools_to_openai(tools: list[Any]) -> list[dict[str, Any]]:
    out = []
    for tool in tools:
        schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {
            "type": "object",
            "properties": {},
        }
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": getattr(tool, "description", None) or tool.name,
                    "parameters": schema,
                },
            }
        )
    return out


def _voltmem_search_tool_def() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": MEMORY_SEARCH_TOOL,
            "description": (
                "Search long-term VoltMem for this persona. Use before acting when "
                "prior rules, channels, recipients, or preferences may apply."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look up (e.g. 'discord release notes channel rule').",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max memories to return (default 8).",
                    },
                },
                "required": ["query"],
            },
        },
    }


def _tool_result_text(result: Any) -> str:
    if result is None:
        return ""
    content = getattr(result, "content", result)
    if isinstance(content, list):
        parts = []
        for block in content:
            text = getattr(block, "text", None)
            if text is None and isinstance(block, dict):
                text = block.get("text")
            parts.append(text if text is not None else str(block))
        return "\n".join(parts)
    return str(content)


def _estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Rough USD estimate for local ledgers; not used for official grading."""
    rates = {
        "gpt-4o-mini": (0.15, 0.60),
        "gpt-4o": (2.50, 10.00),
    }
    inp, out = rates.get(model, (1.0, 3.0))
    return (input_tokens * inp + output_tokens * out) / 1_000_000.0


class BenchmarkHarness:
    def __init__(self, options: dict | None, work_dir: Path):
        self.options = dict(options or {})
        self.work_dir = Path(work_dir)
        self.mode = str(self.options.get("mode", "offline")).lower()
        if self.mode not in {"offline", "openai"}:
            raise ValueError("options.mode must be 'offline' or 'openai'")
        self.model = str(self.options.get("model") or DEFAULT_MODEL)
        self.base_url = str(self.options.get("base_url") or DEFAULT_BASE_URL).rstrip("/")
        self.max_tool_rounds = int(self.options.get("max_tool_rounds", 8))
        # Require a VoltMem retrieve before app actions on test turns.
        self.force_memory_search = bool(self.options.get("force_memory_search", True))
        embeddings = bool(self.options.get("embeddings", False))
        top_k = int(self.options.get("top_k", 8))
        memory_root = self.work_dir / "voltmem_store"
        self.store = PersonaMemoryStore(
            memory_root, embeddings=embeddings, top_k=top_k
        )

    def identity(self) -> dict:
        return {
            "harness": "voltmem-dolphinbench",
            "mode": self.mode,
            "model": self.model if self.mode == "openai" else None,
            "base_url": self.base_url if self.mode == "openai" else None,
            "voltmem_version": VOLTMEM_VERSION,
            "embeddings": bool(self.options.get("embeddings", False)),
            "top_k": int(self.options.get("top_k", 8)),
            "max_tool_rounds": self.max_tool_rounds,
            "memory_tool": MEMORY_SEARCH_TOOL,
            "force_memory_search": self.force_memory_search,
        }

    def run_interaction(self, request) -> InteractionRecord:
        return asyncio.run(self._run(request))

    async def _run(self, request) -> InteractionRecord:
        async with connect_apps(request.apps) as apps:
            tools = (await apps.list_tools()).tools

            async def call_app(name: str, arguments: dict):
                return await apps.call_tool(name, arguments)

            return await self.run_agent(request, tools, call_app)

    async def run_agent(self, request, tools, call_app) -> InteractionRecord:
        dated = request.dated_message
        persona = request.persona
        phase = request.phase

        if phase == "ingestion":
            try:
                self.store.remember(persona, dated)
            except ReadOnlyMemoryError as exc:
                raise ValueError(str(exc)) from exc
        elif phase != "tests":
            raise ValueError(f"unknown phase: {phase}")

        # Seed context still helps small models; voltmem_search remains available.
        memory_block = self.store.format_context(persona, request.message)

        if self.mode == "offline":
            return self._offline_record(dated, phase, memory_block)

        return await self._openai_record(
            request, tools, call_app, dated=dated, memory_block=memory_block
        )

    def _offline_record(self, dated: str, phase: str, memory_block: str) -> InteractionRecord:
        if phase == "ingestion":
            content = "Noted and stored in VoltMem."
        else:
            content = (
                "Offline smoke reply (no model). Retrieved memories:\n"
                f"{memory_block}\n"
                "No app action taken."
            )
        return InteractionRecord(
            settings={"model": "offline-voltmem", "mode": "offline"},
            messages=[
                {"role": "user", "content": dated},
                {
                    "role": "assistant",
                    "content": content,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            ],
        )

    def _run_memory_search(self, persona: str, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query") or "").strip()
        if not query:
            return json.dumps({"error": "query is required"})
        limit = arguments.get("limit")
        try:
            limit_i = int(limit) if limit is not None else None
        except (TypeError, ValueError):
            limit_i = None
        hits = self.store.search(persona, query, limit=limit_i)
        payload = [
            {
                "memory": h.get("memory"),
                "domain": h.get("domain"),
                "score": h.get("score"),
            }
            for h in hits
        ]
        if not payload:
            return json.dumps({"memories": [], "note": "no matches"})
        return json.dumps({"memories": payload}, ensure_ascii=False)

    async def _openai_record(
        self,
        request,
        tools,
        call_app,
        *,
        dated: str,
        memory_block: str,
    ) -> InteractionRecord:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for mode=openai")

        system = SYSTEM_INGEST if request.phase == "ingestion" else SYSTEM_TEST
        system += (
            f"\n\nPersona: {request.persona}\n"
            f"Simulated time context is embedded in the user message.\n"
            f"Initial VoltMem hints (also call {MEMORY_SEARCH_TOOL} before acting):\n"
            f"{memory_block}"
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": dated},
        ]
        openai_tools = _mcp_tools_to_openai(list(tools))
        if request.phase == "tests":
            openai_tools = [_voltmem_search_tool_def(), *openai_tools]

        recorded: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": dated},
        ]

        total_in = 0
        total_out = 0
        settings = {
            "model": self.model,
            "base_url": self.base_url,
            "tools": [t["function"]["name"] for t in openai_tools],
            "force_memory_search": self.force_memory_search,
        }

        # Deterministic retrieve before the model acts (still recorded as a tool turn).
        if request.phase == "tests" and self.force_memory_search:
            query = request.message
            search_text = self._run_memory_search(
                request.persona, {"query": query, "limit": self.store.top_k}
            )
            forced_id = "voltmem-forced-search"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": forced_id,
                            "type": "function",
                            "function": {
                                "name": MEMORY_SEARCH_TOOL,
                                "arguments": json.dumps(
                                    {"query": query, "limit": self.store.top_k}
                                ),
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": forced_id,
                    "content": search_text,
                }
            )
            recorded.append(messages[-2])
            recorded.append(
                {
                    "role": "tool",
                    "tool_call_id": forced_id,
                    "name": MEMORY_SEARCH_TOOL,
                    "content": search_text,
                }
            )

        for round_i in range(self.max_tool_rounds):
            body: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": 0.0,
            }
            if openai_tools and request.phase == "tests":
                body["tools"] = openai_tools
                body["tool_choice"] = "auto"

            raw = self._chat_completions(body, api_key=api_key)
            usage = raw.get("usage") or {}
            total_in += int(usage.get("prompt_tokens") or 0)
            total_out += int(usage.get("completion_tokens") or 0)

            choice = raw["choices"][0]["message"]
            tool_calls = choice.get("tool_calls") or []
            content = choice.get("content") or ""

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": content,
                "usage": {
                    "input_tokens": int(usage.get("prompt_tokens") or 0),
                    "output_tokens": int(usage.get("completion_tokens") or 0),
                },
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            recorded.append(assistant_msg)
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                }
            )

            if not tool_calls:
                break

            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if name == MEMORY_SEARCH_TOOL:
                    tool_text = self._run_memory_search(request.persona, args)
                else:
                    result = await call_app(name, args)
                    tool_text = _tool_result_text(result)
                tool_msg = {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "name": name,
                    "content": tool_text,
                }
                recorded.append(tool_msg)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "content": tool_text,
                    }
                )
        else:
            recorded.append(
                {
                    "role": "assistant",
                    "content": "Stopped after max tool rounds.",
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                }
            )

        cost = _estimate_cost_usd(self.model, total_in, total_out)
        phase = "ingestion" if request.phase == "ingestion" else "tests"
        self.store.add_cost(phase, cost)
        return InteractionRecord(settings=settings, messages=recorded)

    def _chat_completions(self, body: dict[str, Any], *, api_key: str) -> dict[str, Any]:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:800]
            raise ValueError(f"OpenAI HTTP {exc.code}: {detail}") from exc

    def freeze(self, persona: str) -> dict:
        return self.store.freeze(persona)

    def verify_checkpoint(self, persona: str, checkpoint: dict) -> None:
        self.store.verify_checkpoint(persona, checkpoint)

    def total_cost_usd(self, phase: str) -> float:
        return self.store.total_cost_usd(phase)
