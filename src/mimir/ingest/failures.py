"""Failed tool calls, stored as failure experiences.

An episode's summary says what the agent ended up doing, never which command
broke on the way. Each failed call is stored as its own failure row, tagged
with the project (the repo's git remote, so every clone agrees), so a later
session can find it before repeating it. When the session shows clearly which
command fixed it, that command is kept with it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..models import Experience, Outcome
from .models import Episode, ToolCall, Turn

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
        # Look for the word once, then take it whole: linear on a long line.
        re.compile(
            r"(?i)(?<![\w-])(?=[\w-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key))"
            r"([\w-]+\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)"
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

OCTET = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
HOME = os.path.expanduser("~").rstrip("/\\")  # empty when it is the root folder


def home_pattern(home: str) -> re.Pattern[str]:
    """The home folder, which holds the login name, however a log writes it."""
    paths = set()
    for written in (home, json.dumps(home)[1:-1]):  # in JSON, é is \u00e9
        drive, colon, folder = written.partition(":")
        path = re.escape(written)
        if colon:  # on Windows also with \\ (in JSON), as C:/Users/me or, in Git Bash, /c/Users/me
            folder = r"[\\/]+".join(re.escape(part) for part in re.split(r"[\\/]+", folder))
            path = rf"(?:{drive}:|/{drive}){folder}"
        paths.add(path)
    dashed = re.sub(r"[^a-zA-Z0-9]", "-", home)  # Claude Code's folder names: -Users-me-app
    return re.compile(rf"(?i)(?<!\w)(?:{'|'.join(paths)})(?![\w-])|(?<=[\\/]){dashed}(?!\w)")


# Personal and internal details, masked for the same reason. One marker per kind, so the
# text still reads and the same failure on two hosts looks the same.
PERSONAL = [
    (
        # Not git remotes, $VAR@host, a decorator after "+" or an escaped newline,
        # pkg@1.2.3-rc.x, icon@2x.png, vpn@a.service or q@k.mean().
        re.compile(
            r"(?<![\w.%+$-])(?<!//)(?!git@)[\w.%+-]*\w(?<!\\[nrt])(?<!\.git)@"
            r"(?!v?\d+(?:\.\d|x\.))(?:[\w-]+\.)+(?!service\b)[a-zA-Z]{2,}"
            r"(?!\.?[a-zA-Z]|[\d(]|:[\w./~-]+\.git\b)"
        ),
        "<email>",
    ),
    (
        # Not loopback, netmasks or versions: v1.2.3.4, pkg==1.2.3.4, pkg-1.2.3.4, 120.0.0.0.
        re.compile(
            r"(?i)(?<![\w.])(?<![a-z_]-)(?<![=<>~!^]=)(?<!ersion.)(?<!ersion: )"
            r"(?!(?:0|127|255)\.|\d+\.0\.0\.0(?!\d))"
            rf"(?:{OCTET}\.){{3}}{OCTET}(?!\d|\.\d|-?[a-z_])"
        ),
        "<ip>",
    ),
    (
        # IPv6 only in the blocks hosts are given, so xs[1::2], a::b and ::1 stay.
        re.compile(
            r"(?i)(?<![\w:])(?=[\da-f:]*::|(?:[\da-f]+:){7})"
            r"(?:[23][\da-f]{3}|f[cd][\da-f]{2}|fe80):[\da-f:]*[\da-f]"
        ),
        "<ip>",
    ),
    (
        # Suffixes kept for private networks. Not enums (Status.INTERNAL), attributes
        # (p.internal), files (/etc/rc.local), Django's settings.local, or
        # host.docker.internal, which is this machine.
        re.compile(
            r"(?:(?<=//)|(?<![\w./-]))"
            r"(?!(?:self|this)\.|[\w.-]*(?:settings\.local|docker\.internal))"
            r"(?:[a-zA-Z\d-]+\.)*[a-zA-Z\d-]{2,}"
            r"\.(?:internal|local|intranet|corp|lan|svc)(?![\w(-]|\.\w)"
        ),
        "<host>",
    ),
    (
        # A bare name is surely a machine only in a shell prompt or an scp target:
        # me@box:~$, me@box:/srv, me@box dir %, [me@box dir]$.
        re.compile(
            r"(?<=\w@)(?!localhost\b|file:)"
            r"(?:[\w-]+(?=:[~/])|[a-zA-Z][\w-]+(?= \S+(?: % |\][$#])))"
        ),
        "<host>",
    ),
]
if HOME:
    PERSONAL.append((home_pattern(HOME), "~"))


def scrub(text: str) -> str:
    for pattern, mask in SECRETS + PERSONAL:
        text = pattern.sub(mask, text)
    return text


def clip(text: str, limit: int) -> str:
    """Cut to ``limit`` characters, minus a short last word: it may be half an email address or
    home folder, which scrub() would not know. Half of a long URL still says something."""
    return text if len(text) <= limit else re.sub(r"\s+\S{,60}\Z", "", text[:limit])


def normalize_remote(url: str) -> str | None:
    """``host/path`` for a git remote, the same for every way of cloning it.

    ``git@github.com:Org/repo.git`` and ``https://user:token@github.com/Org/repo``
    both give ``github.com/Org/repo``; credentials never survive. A local path
    remote has no shared name and gives None.
    """
    url = url.strip()
    if "://" in url:
        m = re.match(r"^[\w.+-]+://(?:[^@/]*@)?([^/:@]+)(?::\d+)?/(.+)$", url)
    else:
        m = re.match(r"^(?:[^@/:]+@)?([^/:@]{2,}):(?!\\)(.+)$", url)  # scp-like; not C:\
    if not m:
        return None
    path = re.sub(r"\.git$", "", m[2].strip("/"))
    return f"{m[1].lower()}/{path}" if path else None


@lru_cache(maxsize=256)
def project_of(cwd: str | None) -> str | None:
    """The repo's git remote when cwd is inside a clone, else cwd itself.

    A folder path differs on every teammate's laptop; the remote is the same on
    all of them, and on every subfolder of the repo. Reads .git/config directly,
    so no git binary is needed and nothing in the repo is executed.
    """
    if not cwd:
        return None
    try:
        config = git_config(Path(cwd))
        text = config.read_text(encoding="utf-8", errors="replace") if config else ""
    except OSError:
        text = ""
    remotes = dict(
        re.findall(r'^\s*\[remote\s+"([^"]+)"\]\s*\n(?:[^\[]*?)^\s*url\s*=\s*(\S+)', text, re.M)
    )
    url = remotes.get("origin") or next(iter(remotes.values()), None)
    return (normalize_remote(url) if url else None) or cwd


def git_config(start: Path) -> Path | None:
    for folder in (start, *start.parents):
        dot_git = folder / ".git"
        if dot_git.is_dir():
            return dot_git / "config"
        if dot_git.is_file():  # a worktree or submodule names its real git dir
            m = re.match(r"gitdir:\s*(.+)", dot_git.read_text(encoding="utf-8").strip())
            if not m:
                return None
            gitdir = (folder / m[1]).resolve()
            common = gitdir / "commondir"
            if common.is_file():
                gitdir = (gitdir / common.read_text(encoding="utf-8").strip()).resolve()
            return gitdir / "config"
    return None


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
    return clip(line, ERROR_CHARS)


@dataclass
class Failure:
    tool: str
    command: str  # preview of what was run
    error: str
    project: str | None  # git remote (host/path), or the folder outside a clone
    call_id: str
    timestamp: datetime
    session_id: str  # the session it happened in, also when a resumed session copied it
    fixed_by: str | None = None  # preview of the next command, when it clearly corrects this one

    @property
    def action(self) -> str:
        return f"{self.tool}: {self.command}"


def last_part(word: str) -> str:
    """``app`` for ``~/app``, ``$DIR/app/`` and ``app;``: what an error message still has of a
    word once the shell has expanded it."""
    return word.strip("/;&|()").rsplit("/", 1)[-1]


def worked(result: ToolCall) -> bool:
    """Not just started in the background, nor failed behind a pipe that hid the exit code."""
    return (
        result.signal in (None, "passed")
        and not result.preview.startswith("Command running in background")
        and error_line(result.preview) is None
    )


def fix_after(call: ToolCall, error: str, later: list[Turn]) -> str | None:
    """The next command, if it worked and is clearly the failed one corrected.

    Agents run many look-alike commands in a row, so being similar is not enough: it must
    also have lost a word the error names, like the path that was not found. Commands after
    the next one are left alone, because other work starts to pass for a fix there.
    """
    calls = [c for turn in later for c in turn.tool_calls]
    retry = next((c for c in calls if c.name != "tool_result"), None)
    if retry is None or retry.name != call.name:
        return None
    result = next((r for r in calls if r.name == "tool_result" and r.id == retry.id), None)
    if result is None or not worked(result):
        return None
    old, new = (set(c.preview.removesuffix("...").split()) for c in (call, retry))
    named = {last_part(w) for w in re.split(r"[\s:'\"`]+", error)}
    # zsh reads =cmd as the path of cmd, so "echo =====" fails with "==== not found".
    lost = {last_part(w).removeprefix("=") for w in old - new} & named
    if not any(w and not w.isdigit() for w in lost):  # the next PR number is no correction
        return None
    # Over a third of all their words shared, which "cat a" and "cat b" do not reach.
    return scrub(retry.preview) if 3 * len(old & new) > len(old | new) else None


def failed_calls(episode: Episode) -> list[Failure]:
    """Every tool call in the episode whose result reported a real failure."""
    calls = {
        c.id: c for t in episode.turns for c in t.tool_calls if c.id and c.name != "tool_result"
    }
    failures = []
    for i, turn in enumerate(episode.turns):
        for result in turn.tool_calls:
            call = calls.get(result.id) if result.name == "tool_result" else None
            if call is None or not result.error or call.name in SKIP_TOOLS:
                continue
            del calls[result.id]  # a result the log repeats is still one failure
            failures.append(
                Failure(
                    call.name,
                    scrub(call.preview),
                    scrub(result.error),
                    project_of(turn.cwd),
                    result.id,
                    turn.timestamp,
                    turn.session_id or episode.session_id,
                    # Calls made before the error came back are no reaction to it.
                    fix_after(call, result.error, episode.turns[i + 1 :]),
                )
            )
    return failures


def failure_id(session_id: str, call_id: str) -> str:
    """Stable per call, so re-ingesting a session replaces its failure rows."""
    return hashlib.sha256(f"{session_id}:{call_id}".encode()).hexdigest()[:32]


def store_failures(memory: Mimir, episode: Episode, task: str) -> int:
    """Store each distinct failed call of the episode; returns how many."""
    kept: dict[tuple, Failure] = {}
    outdated = set()  # deleted last, so a write that fails loses nothing
    for f in failed_calls(episode):
        first = kept.setdefault((f.action, f.error, f.project), f)
        if first is not f:
            # The same call failing the same way twice in one episode is one lesson. An
            # import that masked less may have stored it as two, so drop the old row.
            first.fixed_by = first.fixed_by or f.fixed_by
            outdated |= {failure_id(s, f.call_id) for s in (f.session_id, episode.session_id)}
    for f in kept.values():
        context = {"agent": episode.source, "session_id": f.session_id}
        context.update(failure_reason=f.error, kind="tool_failure")
        if f.project:
            context["project"] = f.project
        if f.fixed_by:
            context["fixed_by"] = f.fixed_by
        memory.write(
            Experience(
                id=failure_id(f.session_id, f.call_id),
                task=scrub(task),
                action=f.action,
                outcome=Outcome.FAILURE,
                score=0.0,
                context=context,
                created_at=f.timestamp,
            )
        )
        if f.session_id != episode.session_id:  # 0.3.0 stored the copy as a second row
            outdated.add(failure_id(episode.session_id, f.call_id))
    for row in outdated:
        memory.delete(row)
    return len(kept)
