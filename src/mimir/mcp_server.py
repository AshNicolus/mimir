"""An MCP server that gives any MCP client a shared experience memory.

Claude Code, Codex, Cursor, and other MCP clients can record what they tried and
consult that track record later. Several clients can point at one database: the
store runs in SQLite WAL mode, whose locking is per-process, so concurrent
readers and serialized writers work across separate processes too.

Run it with the ``mimir-mcp`` console script, which needs the ``mcp`` extra.

The tool logic lives in :class:`MimirTools`, which never imports the MCP SDK, so
it can be tested and reused on its own. :func:`build_server` is the thin layer
that exposes those methods as MCP tools and answers in short text.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

from .core import Mimir
from .models import Experience, Outcome, OutcomeScoreWarning, Recommendation

DEFAULT_DB_PATH = Path.home() / ".mimir" / "memory.db"
MAX_RECALL = 10  # keep a runaway k from flooding the client's context
TASK_CHARS = 80  # enough to tell whether a past task is the same one
TEXT_CHARS = 200
OUTCOMES = tuple(o.value for o in Outcome)
# Context keys mimir-ingest adds to its rows; an agent reading a result can't use them.
INGEST_KEYS = frozenset({"agent", "session_id", "category", "source", "distiller", "kind"})


def default_db_path() -> str:
    """Where the shared memory lives: ``MIMIR_DB_PATH`` or ~/.mimir/memory.db.

    One path per machine by default, so every client shares what the others learn.
    """
    return os.environ.get("MIMIR_DB_PATH") or str(DEFAULT_DB_PATH)


def parse_outcome(value: str) -> Outcome:
    # Clients are language models, so name the valid options in the error.
    try:
        return Outcome(value)
    except ValueError:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}, got {value!r}") from None


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def require_text(field: str, value: str) -> str:
    """Validate a required text field in the caller's terms.

    Pydantic would also catch this, but its message names internal models and
    links to its own docs, which is noise to the language model that has to
    correct the call.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty description, got {value!r}")
    return value


def check_score(score: float | None) -> float | None:
    if score is None:
        return None
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        raise ValueError(f"score must be a number between 0 and 1, got {score!r}")
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score must be between 0 and 1, got {score}")
    return float(score)


def check_context(context: dict | None) -> dict | None:
    if context is None:
        return None
    if not isinstance(context, dict):
        raise ValueError(f"context must be an object of tags, got {type(context).__name__}")
    return context


def experience_to_dict(exp: Experience, warnings_caught: list | None = None) -> dict[str, Any]:
    # The embedding is deliberately left out: hundreds of floats no client can use.
    payload = {
        "id": exp.id,
        "task": exp.task,
        "action": exp.action,
        "outcome": exp.outcome.value,
        "score": exp.score,
        "context": exp.context,
        "created_at": exp.created_at.isoformat(),
        "superseded": exp.superseded_by is not None,
    }
    if warnings_caught:
        payload["warnings"] = [str(w.message) for w in warnings_caught]
    return payload


def recommendation_to_dict(rec: Recommendation) -> dict[str, Any]:
    return {
        "recommended_action": rec.recommended_action,
        "confidence": round(rec.confidence, 4),
        "success_count": rec.success_count,
        "failure_count": rec.failure_count,
        "partial_count": rec.partial_count,
        "based_on": rec.based_on,
        "supporting_ids": rec.supporting_ids,
    }


def shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def attempts_to_text(attempts: list[dict[str, Any]]) -> str:
    """One line per attempt, because the agent pays for every character it reads.

    Long text is cut when there are several. A single attempt comes back whole,
    with its line breaks shown as \\n so it is still one line.
    """
    fit = shorten if len(attempts) > 1 else lambda text, limit: text.replace("\n", "\\n")
    lines = []
    for a in attempts:
        tags = dict(a["context"])
        reason = tags.pop("failure_reason", None)
        fix = tags.pop("fixed_by", None)
        if "session_id" in tags:  # mimir-ingest wrote this row, so these are not the caller's
            tags = {k: v for k, v in tags.items() if k not in INGEST_KEYS}
        parts = [f"{a['outcome']} {a['created_at'][:10]}: {fit(a['action'], TEXT_CHARS)}"]
        if reason:
            parts.append(f"reason: {fit(str(reason), TEXT_CHARS)}")
        if fix:
            parts.append(f"fixed by: {fit(str(fix), TEXT_CHARS)}")
        parts.append(f"task: {fit(a['task'], TASK_CHARS)}")
        if tags:
            parts.append(fit(", ".join(f"{k}={v}" for k, v in tags.items()), TASK_CHARS))
        lines.append(" | ".join(parts))
    return "\n".join(lines) or "No matching past attempts."


class MimirTools:
    """The MCP tool bodies, as plain Python over a Mimir store."""

    def __init__(self, memory: Mimir) -> None:
        self.memory = memory

    def record_experience(
        self,
        task: str,
        action: str,
        outcome: str = "success",
        score: float | None = None,
        context: dict | None = None,
    ) -> dict[str, Any]:
        parsed = parse_outcome(outcome)
        # Warnings go to the server's stderr, which no client ever sees, so
        # catch them and hand them back where the caller can act on them.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", OutcomeScoreWarning)
            exp = self.memory.record(
                task=require_text("task", task),
                action=require_text("action", action),
                outcome=parsed,
                score=check_score(score),
                context=check_context(context),
            )
        return experience_to_dict(exp, warnings_caught=caught)

    def record_failure(
        self,
        task: str,
        action: str,
        reason: str | None = None,
        context: dict | None = None,
    ) -> dict[str, Any]:
        exp = self.memory.record_failure(
            task=require_text("task", task),
            action=require_text("action", action),
            reason=reason,
            context=check_context(context),
        )
        return experience_to_dict(exp)

    def recall_experiences(
        self,
        query: str,
        k: int = 3,
        outcome: str | None = None,
    ) -> dict[str, Any]:
        hits = self.memory.recall(
            query,
            k=clamp(k, 1, MAX_RECALL),
            outcome=parse_outcome(outcome) if outcome else None,
        )
        found = [experience_to_dict(e) for e in hits]
        return {"query": query, "count": len(found), "experiences": found}

    def recommend_action(self, task: str, explore: bool = False) -> dict[str, Any]:
        rec = self.memory.recommend(task, explore=explore)
        if rec is None:
            return {
                "task": task,
                "found": False,
                "detail": "no relevant experience yet; decide freely and record the outcome",
            }
        return {"task": task, "found": True, **recommendation_to_dict(rec)}


def build_server(tools: MimirTools, name: str = "mimir"):
    """Register the tools on an MCP server and return it.

    The instructions and docstrings below sit in the client's context all session,
    so they are kept short and written for the model that reads them. Results are
    text, not structured output, which would send every result a second time.
    """
    try:
        from mcp.server import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "the MCP server needs the mcp extra: pip install 'mimir-learn[mcp]'"
        ) from None

    def call(fn, *args):
        # mcp hides the text of any other exception from the client; a rejected
        # argument should tell the model what to send instead.
        try:
            return fn(*args)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

    class Server(MCPServer):
        async def list_tools(self):
            # The SDK titles every field ("title": "Task" on task): 100 tokens a session.
            listed = await super().list_tools()
            for tool in listed:
                for schema in (tool.input_schema, *tool.input_schema["properties"].values()):
                    schema.pop("title", None)
            return listed

    server = Server(
        name=name,
        instructions=(
            "Memory of past attempts, shared across sessions and tools. When a command fails, "
            "call recall_experiences with it in the same step as your next command: a step of "
            "its own costs far more than the call. When a fix took several tries to find, "
            "record it once it works. Don't record routine work."
        ),
    )
    read_only = ToolAnnotations(read_only_hint=True)
    writes = ToolAnnotations(read_only_hint=False, destructive_hint=False)

    @server.tool(annotations=writes, structured_output=False)
    def record_experience(
        task: str,
        action: str,
        outcome: str = "success",
        score: float | None = None,
        context: dict | None = None,
    ) -> str:
        """Save what was tried on a task and how it went, in a sentence each.

        outcome: success, failure or partial. score: 0 to 1, optional.
        context: tags such as repo or service.
        """
        stored = call(tools.record_experience, task, action, outcome, score, context)
        return "\n".join([f"Recorded as {stored['outcome']}.", *stored.get("warnings", [])])

    @server.tool(annotations=writes, structured_output=False)
    def record_failure(
        task: str,
        action: str,
        reason: str | None = None,
        context: dict | None = None,
    ) -> str:
        """Save an approach that did not work and why, so it is not repeated."""
        call(tools.record_failure, task, action, reason, context)
        return "Recorded as failure."

    # Claude Code hides MCP tools until the agent searches for them, which costs a step.
    # This one is needed right after a failure, so ask for it to be loaded from the start.
    always_load = {"anthropic/alwaysLoad": True}

    @server.tool(annotations=read_only, structured_output=False, meta=always_load)
    def recall_experiences(query: str, k: int = 3, outcome: str | None = None) -> str:
        """Find past attempts by task or command, best match first.

        outcome: only success, failure or partial. Long text is cut when several
        match; k=1 gives the best match whole.
        """
        return attempts_to_text(call(tools.recall_experiences, query, k, outcome)["experiences"])

    @server.tool(annotations=read_only, structured_output=False)
    def recommend_action(task: str, explore: bool = False) -> str:
        """The action with the best record for a task, never one that has only failed.

        confidence: a cautious lower bound on its success rate.
        explore: may pick a less proven action.
        """
        rec = call(tools.recommend_action, task, explore)
        if not rec["found"]:
            return "No relevant experience yet."
        return (
            f"confidence {rec['confidence']:.2f} ({rec['success_count']} succeeded, "
            f"{rec['failure_count']} failed, {rec['partial_count']} partial): "
            f"{rec['recommended_action']}"
        )

    return server


def main() -> None:
    """Console-script entry point: serve Mimir over stdio."""
    memory = Mimir(db_path=default_db_path())
    try:
        build_server(MimirTools(memory)).run(transport="stdio")
    finally:
        memory.close()


if __name__ == "__main__":
    main()
