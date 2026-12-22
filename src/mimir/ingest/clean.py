"""Separates what the person typed from what the harness put in their turn.

Cleaning happens when an episode is classified, never in the readers: a row's
id hashes the raw transcript, so changing Turn.text would give every episode a
new id and duplicate the store on the next import.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .models import Episode, Turn

HARNESS_TAGS = (
    "system-reminder|task-notification|agent-message|command-name|command-message|"
    "local-command-[a-z]+|ide_[a-z_]+|pasted_content|user-prompt-submit-hook"
)
HARNESS = re.compile(rf"<({HARNESS_TAGS})(?:\s[^>]*)?>.*?</\1(?:\s[^>]*)?>", re.DOTALL)
MARKERS = re.compile(r"</?command-args>|\[(?:Request interrupted|Image)[^\]]*\]")
CONTINUATION = "This session is being continued from a previous conversation"
# A message made only of these words approves or thanks; it names no task.
ACK_WORDS = frozenset(
    "yes yeah yep yup ok okay sure please go ahead do it that this continue proceed done "
    "good great nice cool perfect fine thanks thank you hi hello hey now and then next "
    "works looks lets let's the for is all right alright so".split()
)


def human_text(turn: Turn) -> str:
    """What the person typed in this turn, or "" if the harness wrote it."""
    if not turn.human or turn.text.lstrip().startswith(CONTINUATION):
        return ""
    return MARKERS.sub("", HARNESS.sub("", turn.text)).strip()


def clean(episode: Episode) -> Episode:
    """The episode with only the person's own words left in the user turns."""
    turns = [replace(t, text=human_text(t)) if t.role == "user" else t for t in episode.turns]
    return replace(episode, turns=turns)


def is_ack(text: str) -> bool:
    return set(re.findall(r"[^\W\d_]+(?:'[a-z]+)?", text.lower())) <= ACK_WORDS


def asks(episode: Episode) -> list[str]:
    """The person's messages that name some work, oldest first."""
    texts = (human_text(t) for t in episode.turns if t.role == "user")
    return [t for t in texts if t and not is_ack(t)]
