"""A deterministic bucketer and outcome guess: used when no model is
configured, or when the configured one abstains, times out, or fails to
parse. Always succeeds, so a run never stalls on one bad episode.
"""

from __future__ import annotations

import re

from ..models import Outcome

from .clean import NEGATIVE, POSITIVE, asks, clean
from .failures import clip
from .models import Bucketed, Episode

FIX_WORDS = ("fix", "bug", "error", "broken", "fail", "crash", "issue")
FEATURE_WORDS = ("add", "implement", "build", "create", "feature", "new")
REFACTOR_WORDS = ("refactor", "clean up", "cleanup", "rename", "reorganize", "restructure")
ACTION_CHARS = 200
TASK_CHARS = 200
REACTION_CHARS = 200  # longer messages describe work, so a stray "great" in one means nothing
# Quoted text and heredoc bodies are arguments, not commands. The preview may cut
# either one short, so an unclosed one runs to the end.
HEREDOC = re.compile(r"(<<-?\s*['\"]?(\w+)['\"]?[^\n]*)\n.*?(?:\n\s*\2\b|\Z)", re.DOTALL)
QUOTED = re.compile(r"'[^']*(?:'|\Z)|\"(?:\\.|[^\"\\])*(?:\"|\Z)", re.DOTALL)
# Where a command can start: a new line or after ; & | (, past any env vars and runner.
# "-m pytest" counts anywhere, since the interpreter before it takes many forms ($PY).
START = (
    r"(?:(?:^|[;&|(])\s*(?:\w+=\S*\s+)*(?:timeout \S+\s+|time\s+)?"
    r"(?:(?:uv|poetry|pipenv|hatch) run\s+|npx\s+)?(?:[^\s;&|(]*/)?|\s-m\s+)"
)
TEST_COMMAND = re.compile(
    START + r"(?:pytest|jest|vitest|(?:npm|yarn|pnpm)(?: run)? test|(?:cargo|make) test)(?![\w.-])",
    re.MULTILINE,
)
SHIP_COMMAND = re.compile(START + r"(?:git (?:-C \S+ )?push|gh pr merge)(?![\w.-])", re.MULTILINE)


def heuristic_bucket(episode: Episode, earlier_ask: str = "") -> Bucketed:
    """``earlier_ask`` names the work when this episode only carries it on, as
    when the person comes back after a break with "yeah go ahead"."""
    named = asks(episode)
    episode = clean(episode)
    text = " ".join(t.text.lower() for t in episode.turns if t.role == "user")
    category = "other"
    if any(w in text for w in FIX_WORDS):
        category = "fix"
    elif any(w in text for w in FEATURE_WORDS):
        category = "feature"
    elif any(w in text for w in REFACTOR_WORDS):
        category = "refactor"

    first_user = next((t.text for t in episode.turns if t.role == "user"), "")
    task = clip(named[0] if named else earlier_ask or first_user, TASK_CHARS).strip()
    task = task or "unlabeled session"
    action = summarize_action(episode, task)
    outcome = infer_outcome(episode)

    return Bucketed(category=category, task=task, action=action, outcome=outcome)


def summarize_action(episode: Episode, task: str) -> str:
    """What was done, so the action is specific to this episode: the pull requests
    and commits that went through, then what the agent said it did.

    Mimir's recommend() pools evidence by action text across all tasks, so any
    constant action ("used tools: Bash") collects every episode's wins and
    dominates. The reply stays behind the commits for the same reason: a bare
    "minor fixes" would pool, and a commit can be a side job. Prefers the
    assistant's last words before the user's final turn: what follows "thanks,
    works now" is usually a pleasantry.
    """
    turns = episode.turns
    said = [(i, t.text) for i, t in enumerate(turns) if t.role == "assistant" and t.text.strip()]
    last_user = max(
        (i for i, t in enumerate(turns) if t.role == "user" and t.text.strip()), default=-1
    )
    before = [text for i, text in said if i < last_user]
    chosen = (before or [text for _, text in said] or [""])[-1]
    done = "; ".join(committed(episode))
    if chosen:
        summary = f"{done}. {chosen}" if done else chosen
        return clip(" ".join(summary.split()), ACTION_CHARS)
    # No assistant text at all: scope what is left to the task so it can't pool.
    tools_used = sorted({c.name for t in turns for c in t.tool_calls} - {"tool_result"})
    done = done or (f"used tools: {', '.join(tools_used)}" if tools_used else "discussion only")
    return f"{clip(done, ACTION_CHARS)} (for: {clip(task, 80)})"


def committed(episode: Episode) -> list[str]:
    """The pull requests, then the commits, that went through, by title and subject.

    An amend adds its new subject instead of replacing one: the commit it rewrote
    may be a merge, or one from before this episode, that the log never named.
    """
    calls = [c for t in episode.turns for c in t.tool_calls]
    written = {c.id: c.subjects for c in calls if c.subjects}
    found = [
        pair
        for result in calls
        if result.name == "tool_result" and result.signal in (None, "passed")
        for pair in written.get(result.id, [])
    ]
    found.sort(key=lambda pair: pair[0] != "pr")  # a title sums up the commits under it
    return list(dict.fromkeys(subject for _, subject in found))


def infer_outcome(episode: Episode) -> Outcome:
    """The last real signal in the episode wins: the person's reaction to the
    work, a test run's result, or a push or merge that went through. PARTIAL
    when there is none, since finishing quietly proves nothing."""
    outcome = Outcome.PARTIAL
    commands: dict[str, str] = {}
    asked = False
    for turn in clean(episode).turns:
        for call in turn.tool_calls:
            if call.name != "tool_result":
                if call.id and call.name == "Bash":
                    commands[call.id] = QUOTED.sub("", HEREDOC.sub(r"\1", call.preview))
                continue
            command = commands.get(call.id or "", "")
            if TEST_COMMAND.search(command) and call.signal in ("passed", "failed"):
                outcome = Outcome.SUCCESS if call.signal == "passed" else Outcome.FAILURE
            elif SHIP_COMMAND.search(command) and call.signal is None:
                outcome = Outcome.SUCCESS
        if turn.role == "user" and turn.text:
            # The opening message is the ask ("login is not working"), not a reaction. When
            # it is one ("still broken"), it judges the episode before, not this one's work.
            if asked and len(turn.text) <= REACTION_CHARS:
                outcome = reaction(turn.text) or outcome
            asked = True
    return outcome


def reaction(text: str) -> Outcome | None:
    text = text.lower().replace("\u2019", "'")
    if NEGATIVE.search(text):
        return Outcome.FAILURE
    return Outcome.SUCCESS if POSITIVE.search(text) else None
