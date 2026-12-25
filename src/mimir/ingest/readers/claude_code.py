"""Reads Claude Code's session JSONL files into normalized turns.

Each project gets a directory under ~/.claude/projects/<sanitized-path>/, and
each session is one <uuid>.jsonl file, appended to as the session runs. Entries
form a tree via parentUuid/isSidechain (sub-agent branches fork off); this
reader keeps only the main line, in file order, since a session is appended
chronologically and that already reconstructs the primary conversation.

Tool payloads are previewed, never captured in full: a Bash command's full
stdout or a Read's full file contents would otherwise dominate an episode's
size long before the compressor ever runs.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from ..failures import clip, error_line
from ..fallback import HEREDOC, QUOTED
from ..models import Episode, ToolCall, Turn
from ..segment import segment

DEFAULT_ROOT = Path.home() / ".claude" / "projects"
PREVIEW_CHARS = 200
# shortcut: reads "N passed / N failed" summaries (pytest, jest, cargo), add a
# pattern when a runner that prints neither, like go test, matters.
TEST_COUNT = re.compile(r"\b\d+ (?:passed|failed)\b")
TEST_FAILED = re.compile(r"\b[1-9]\d* (?:failed|errors?)\b")
GIT_ERROR = re.compile(r"^(?:error|fatal): |\[(?:remote )?rejected\]", re.MULTILINE)
# The arguments of one shell command: up to ; & | or a line end that isn't escaped.
ARGS = r"(?![\w.-])((?:\\\n|[^\n;&|])*)"
# The first line of a flag's quoted value: "$(cat <<'EOF', "...", or '...'. A "..." stops
# at a $VAR, which the log can't resolve. An unquoted value gives "", so that a second -m,
# where trailers like Co-Authored-By go, is never read in its place.
VALUE = (
    r"""[\s=]*(?:"\$\(cat\s*<<.*\n\s*(.*)|"((?:\\[^n]|[^"\\\n$`])*)"""
    r"""|\$?'((?:\\[^n]|[^'\\\n])*)|())"""
)
WRITES = {
    "pr": (re.compile(r"\bgh pr create" + ARGS), re.compile(r"\s(?:-t|--title)" + VALUE)),
    "commit": (
        re.compile(r"\bgit (?:-[cC] \S+ )*commit" + ARGS),
        re.compile(r"\s(?:-\w*m|--message)" + VALUE + r"|(?<!<)<<(?!<).*\n\s*(.*)"),
    ),
}


def find_sessions(root: Path = DEFAULT_ROOT) -> list[Path]:
    if not root.exists():
        return []
    return sorted(root.glob("*/*.jsonl"))


def read_session(path: Path) -> list[Turn]:
    turns: list[Turn] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            turn = parse_entry(entry)
            if turn is not None:
                turns.append(turn)
    return turns


def parse_entry(entry: dict) -> Turn | None:
    if entry.get("isSidechain"):
        return None  # a sub-agent branch, not the main conversation
    message = entry.get("message")
    if not isinstance(message, dict):
        return None
    role = message.get("role")
    if role not in ("user", "assistant"):
        return None
    timestamp = parse_timestamp(entry.get("timestamp"))
    if timestamp is None:
        return None

    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    content = message.get("content")
    if isinstance(content, str):
        text_parts.append(content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text_parts.append(text_of([block]))
            elif block_type == "tool_use":
                name = block.get("name", "unknown")
                tool_input = block.get("input")
                subjects = []
                if name == "Bash" and isinstance(tool_input, dict) and "command" in tool_input:
                    tool_input = tool_input["command"]  # the command itself, not its JSON wrapper
                    subjects = subjects_of(str(tool_input))
                call = ToolCall(
                    name=name,
                    preview=preview_of(tool_input),
                    id=block.get("id"),
                    subjects=subjects,
                )
                tool_calls.append(call)
            elif block_type == "tool_result":
                content = block.get("content")
                # Read from the full output, before the preview cuts a traceback's last line.
                output = text_of(content)
                is_error = bool(block.get("is_error"))
                error = error_line(output) if is_error else None
                tool_calls.append(
                    ToolCall(
                        name="tool_result",
                        preview=preview_of(content),
                        id=block.get("tool_use_id"),
                        error=error,
                        signal=signal_of(output, is_error),
                    )
                )

    text = "\n".join(p for p in text_parts if p)
    if not text and not tool_calls:
        return None
    return Turn(
        role=role,
        text=text,
        timestamp=timestamp,
        tool_calls=tool_calls,
        cwd=entry.get("cwd"),
        human=is_human(entry),
        session_id=entry.get("sessionId"),
    )


def is_human(entry: dict) -> bool:
    if entry.get("isMeta") or entry.get("isCompactSummary"):
        return False
    origin = entry.get("origin")  # older logs have none
    return not isinstance(origin, dict) or origin.get("kind") in (None, "human")


def signal_of(output: str, is_error: bool) -> str | None:
    """How a command went, read from its full output before the preview cuts it."""
    summaries = [line for line in output.splitlines() if TEST_COUNT.search(line)]
    if summaries:
        if TEST_FAILED.search(summaries[-1]):
            return "failed"
        if not is_error:
            return "passed"
    return "error" if is_error or GIT_ERROR.search(output) else None


def subjects_of(command: str) -> list[tuple[str, str]]:
    """Titles of the pull requests and subjects of the commits a command writes, read
    from the full command before the preview cuts it.

    The commands are looked for with quoted text and heredocs blanked out, so a script
    or message that only mentions ``git commit`` doesn't count.
    """
    masked = HEREDOC.sub(lambda m: m[1] + "_" * (len(m[0]) - len(m[1])), command)
    masked = QUOTED.sub(lambda m: "_" * len(m[0]), masked)
    found = []
    for kind, (write, message) in WRITES.items():
        for args in write.finditer(masked):
            text = message.search(command, args.start(1))
            if text is None or text.start() >= args.end(1):
                continue  # --no-edit, or a message in a file the log doesn't show
            subject = re.sub(r"""\\([$`"'\\])""", r"\1", text[text.lastindex]).strip()
            if subject:
                found.append((kind, subject))
    return found


def text_of(content: object) -> str:
    if isinstance(content, list):
        texts = (b.get("text") for b in content if isinstance(b, dict))
        return "\n".join(t for t in texts if isinstance(t, str))
    return content if isinstance(content, str) else ""


def preview_of(value: object) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = text.strip()
    return clip(text, PREVIEW_CHARS) + ("..." if len(text) > PREVIEW_CHARS else "")


def parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def read_all_sessions(root: Path = DEFAULT_ROOT) -> dict[str, list[Turn]]:
    """session_id -> turns, for every session file found under root."""
    sessions = {}
    for path in find_sessions(root):
        turns = read_session(path)
        if turns:
            sessions[path.stem] = turns
    return sessions


def read_all_episodes(root: Path = DEFAULT_ROOT) -> list[Episode]:
    """Every session found under root, already split into episodes."""
    episodes = []
    for session_id, turns in read_all_sessions(root).items():
        episodes.extend(segment("claude-code", session_id, turns))
    return episodes
