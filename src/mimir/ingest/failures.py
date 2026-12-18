"""Failed tool calls, stored as failure experiences.

An episode's summary says what the agent ended up doing, never which command
broke on the way. Each failed call is stored as its own failure row, tagged
with the project, so the next session can be warned before it repeats it.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from ..models import Experience, Outcome
from .models import Episode

if TYPE_CHECKING:  # the readers import error_line; keep them off the storage stack
    from ..core import Mimir

# File tools fail on in-session state ("file has not been read yet", "string to
# replace not found"): a rule of the harness, not a lesson about the project.
SKIP_TOOLS = frozenset({"Edit", "MultiEdit", "Write", "Read", "NotebookEdit"})

EXIT_LINE = re.compile(r"\s*Exit code \d+\s*$")
ERROR_WORDS = re.compile(
    r"error|fail|denied|not found|no such|refused|permission|traceback|invalid|cannot|"
    r"can't|unable|fatal|timed out|timeout|unknown|missing|exception|not recognized|"
    r"verification|forbidden|unauthori|conflict|rejected|doesn't want|not allowed|blocked"
)
# Shaped like an error report, so file contents that merely mention "error" don't count.
ERROR_SHAPE = re.compile(
    r"<tool_use_error>|denied|doesn't want to proceed|^traceback|^(e\s+)?\w*(error|exception)\b"
    r"|^[\w.()/-]+(:\w+)*(:<?\d*>?)?: |^fatal|failed\.?$|failed because|\"message\":"
    r"|^found \d+ error|command not found"
)
ERROR_CHARS = 200

# Commands are stored and, on a shared store, seen by teammates: mask the
# common shapes of a credential before writing. Best effort, not a guarantee.
SECRETS = [
    (re.compile(r"(?i)\b(bearer|basic|token)\s+[\w.~+/=-]{8,}"), r"\1 ***"),
    (
        re.compile(
            r"(?i)([\w-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key)[\w-]*"
            r"\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)"
        ),
        r"\1***",
    ),
    (re.compile(r"(://[^/\s:@]+:)[^/\s@]+@"), r"\1***@"),
    (
        re.compile(
            r"\b(sk-[\w-]{16,}|gh[pousr]_\w{20,}|github_pat_\w{20,}|xox[abpr]-[\w-]{10,}"
            r"|AKIA[0-9A-Z]{16}|AIza[\w-]{35})"
        ),
        "***",
    ),
]


def scrub(text: str) -> str:
    for pattern, mask in SECRETS:
        text = pattern.sub(mask, text)
    return text


def error_line(output: str) -> str | None:
    """The line of a failed call's output that says what went wrong.

    None when nothing in the output reads as an error: a grep that matched
    nothing also exits non-zero, and that is not a failure worth remembering.
    """
    lines = [
        line.strip()
        for line in output.strip().splitlines()
        if line.strip() and not EXIT_LINE.match(line)
    ]
    hits = [line for line in lines if ERROR_WORDS.search(line.lower())]
    hits = [line for line in hits if ERROR_SHAPE.search(line.lower())]
    if not hits:
        return None
    line = hits[0]
    if line.lower().startswith("traceback"):
        line = lines[-1]  # the exception itself
    return line[:ERROR_CHARS]


@dataclass
class Failure:
    tool: str
    command: str  # preview of what was run
    error: str
    project: str | None
    call_id: str
    timestamp: datetime

    @property
    def action(self) -> str:
        return f"{self.tool}: {self.command}"


def failed_calls(episode: Episode) -> list[Failure]:
    """Every tool call in the episode whose result reported a real failure."""
    calls = {
        c.id: c for t in episode.turns for c in t.tool_calls if c.id and c.name != "tool_result"
    }
    failures = []
    for turn in episode.turns:
        for result in turn.tool_calls:
            call = calls.get(result.id) if result.name == "tool_result" else None
            if call is None or not result.error or call.name in SKIP_TOOLS:
                continue
            failures.append(
                Failure(
                    call.name,
                    scrub(call.preview),
                    scrub(result.error),
                    turn.cwd,
                    result.id,
                    turn.timestamp,
                )
            )
    return failures


def failure_id(session_id: str, call_id: str) -> str:
    """Stable per call, so re-ingesting a session replaces its failure rows."""
    return hashlib.sha256(f"{session_id}:{call_id}".encode()).hexdigest()[:32]


def store_failures(memory: Mimir, episode: Episode, task: str) -> int:
    """Store each distinct failed call of the episode; returns how many."""
    seen: set[tuple[str, str]] = set()
    for f in failed_calls(episode):
        if (f.action, f.error) in seen:
            continue  # the same call failing the same way twice in one episode is one lesson
        seen.add((f.action, f.error))
        context = {"agent": episode.source, "session_id": episode.session_id}
        context.update(failure_reason=f.error, kind="tool_failure")
        if f.project:
            context["project"] = f.project
        memory.write(
            Experience(
                id=failure_id(episode.session_id, f.call_id),
                task=task,
                action=f.action,
                outcome=Outcome.FAILURE,
                score=0.0,
                context=context,
                created_at=f.timestamp,
            )
        )
    return len(seen)
