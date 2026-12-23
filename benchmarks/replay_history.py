"""Replay your own Claude Code history: how often does the agent repeat a
failure, and would surfacing recorded failures at each prompt have caught it?

    python -m benchmarks.replay_history            # reads ~/.claude/projects
    python -m benchmarks.replay_history --root DIR

Without Mimir: a repeat is a failed call (same command head, same error) that
already failed in an earlier episode. Tokens come from the usage Claude Code
logs for each step.

With Mimir: a candidate design, measured here before anything ships. Failed
calls are recorded as ``mimir-ingest`` records them (``store_failures``), at
most every ``--record-every`` seconds while a session runs, and the whole
session again when it ends (``ingest_session``). On every prompt the top
``--k`` recorded failures for that project that match the prompt are shown,
each once per session. A repeat is caught when its failure was shown earlier
in the same session. Saved counts only the failing step; overhead counts the
shown lines on every later step until the session ends or is compacted. Both
assume the agent heeds what it is shown.

Events are replayed in timestamp order across all sessions, so nothing is
known before it happened, even when sessions overlap. When a session is resumed
or forked, Claude Code copies the old messages into the new file; each is counted
once. Prints aggregate numbers only, never session content, and never touches
your Mimir store.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
from collections import defaultdict
from pathlib import Path

from mimir import Mimir
from mimir.ingest.cli import ingest_session
from mimir.ingest.compress import CHARS_PER_TOKEN
from mimir.ingest.failures import failed_calls, project_of, store_failures
from mimir.ingest.fallback import heuristic_bucket
from mimir.ingest.models import Episode, Turn
from mimir.ingest.readers import claude_code
from mimir.ingest.readers.claude_code import parse_timestamp
from mimir.ingest.segment import segment

MASKS = [
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "<id>"),
    (re.compile(r"(/private)?/(tmp|var|Users|opt|home)/\S*"), "<path>"),
    (re.compile(r"\b[0-9a-f]{7,40}\b"), "<hex>"),
    (re.compile(r"\d+"), "<n>"),
    (re.compile(r"\s+"), " "),
]
SHOWN = 2  # failures shown per prompt
RECORD_EVERY = 300  # seconds between recording passes over a running session


def lookup(memory: Mimir, prompt: str, project: str | None, k: int, shown: set[str]) -> list:
    """Recorded failures in this project that match the prompt, minus those already shown."""
    context = {"project": project} if project else None
    found = memory.recall(prompt[:2000], k=k, outcome="failure", context=context)
    return [e for e in found if e.id not in shown]


def render(found: list) -> str:
    lines = ["These failed before in this project:"]
    for e in found:
        lines.append(f"- {e.action} -> {e.context.get('failure_reason', '')}")
    return "\n".join(lines)


def signature(tool: str, command: str, error: str) -> tuple[str, str]:
    """Same command head and same error, ids and paths masked: one failure, seen twice."""
    head = tool
    if tool == "Bash":
        rest = re.sub(r"^(cd \S+ (&&|;) ?)+", "", command.strip())
        words = [w for w in rest.split() if not w.startswith("-") and "=" not in w][:2]
        head = "Bash " + " ".join(words)
    err = error.lower()
    for pattern, mask in MASKS:
        err = pattern.sub(mask, err)
    return head, err.strip()[:120]


def warning_signature(exp) -> tuple[str, str]:
    tool, _, command = exp.action.partition(": ")
    return signature(tool, command, exp.context.get("failure_reason", ""))


def turn_key(turn: Turn) -> tuple:
    """Equal for a message and its copy in a resumed session's file."""
    return turn.timestamp, turn.role, turn.text, tuple(c.id for c in turn.tool_calls)


def read_usage(path: Path, seen: set[str]):
    """Per session: [(step time, tokens)], {tool call id: tokens}, [compaction times].

    Skips the steps in ``seen``, which an earlier session's file already had, and adds its own."""
    steps, per_call, compactions = {}, {}, []
    for line in open(path, encoding="utf-8"):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = parse_timestamp(entry.get("timestamp"))
        if entry.get("subtype") == "compact_boundary" and ts:
            compactions.append(ts)
        message = entry.get("message")
        if entry.get("isSidechain") or not isinstance(message, dict) or not ts:
            continue
        if message.get("role") != "assistant":
            continue
        usage = message.get("usage") or {}
        tokens = sum(
            usage.get(key) or 0
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        ) + (usage.get("output_tokens") or 0)
        key = message.get("id") or entry.get("uuid")
        if key in seen:
            continue
        steps.setdefault(key, (ts, tokens, []))
        content = message.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                steps[key][2].append(block.get("id"))
    seen.update(steps)
    for ts, tokens, ids in steps.values():
        for call_id in ids:
            per_call[call_id] = tokens // len(ids)  # a step that made several calls splits its cost
    return sorted((ts, tokens) for ts, tokens, _ in steps.values()), per_call, sorted(compactions)


def replay(root: Path, k: int = SHOWN, record_every: int = RECORD_EVERY) -> dict:
    files = [(path, claude_code.read_session(path)) for path in claude_code.find_sessions(root)]
    # Oldest ending first: the original of a copied message is in the session that stopped first.
    files = sorted((f for f in files if f[1]), key=lambda f: f[1][-1].timestamp)
    sessions, seen_turns, seen_steps = [], set(), set()
    for path, turns in files:
        new = [t for t in turns if turn_key(t) not in seen_turns]
        seen_turns.update(turn_key(t) for t in new)
        if new:
            sessions.append((path, new, *read_usage(path, seen_steps)))

    events = []  # (time, order, kind, payload); order puts session ends first on a tie
    episodes = []
    for n, (path, turns, steps, per_call, compactions) in enumerate(sessions):
        events.append((turns[-1].timestamp, 0, "end", n))
        episodes.append(segment("claude-code", path.stem, turns))
        for e, episode in enumerate(episodes[n]):
            for turn in episode.turns:
                if turn.role == "user" and turn.text.strip():
                    events.append((turn.timestamp, 1, "prompt", (n, turn)))
            for f in failed_calls(episode):
                events.append((f.timestamp, 2, "failure", (n, (n, e), f)))
    events.sort(key=lambda ev: (ev[0], ev[1]))

    memory = Mimir(":memory:")
    first_seen: dict = {}
    shown_ids, shown_sigs = defaultdict(set), defaultdict(set)
    recorded_at = {}
    failures = repeats = crossed = caught = lines = saved = overhead = 0
    saved_repeat_tokens = 0
    try:
        for ts, _, kind, payload in events:
            if kind == "end":
                path, turns = sessions[payload][:2]
                ingest_session(memory, "claude-code", path.stem, turns)
            elif kind == "prompt":
                n, turn = payload
                found = lookup(memory, turn.text, project_of(turn.cwd), k, shown_ids[n])
                last = recorded_at.get(n)
                if last is None or (ts - last).total_seconds() >= record_every:
                    # what the background pass sees: the transcript as it stands now
                    for ep in episodes[n]:
                        if ep.start <= ts and (last is None or ep.end > last):
                            so_far = [t for t in ep.turns if t.timestamp <= ts]
                            part = Episode(ep.source, ep.session_id, so_far)
                            store_failures(memory, part, heuristic_bucket(part).task)
                    recorded_at[n] = ts
                if not found:
                    continue
                shown_ids[n] |= {e.id for e in found}
                shown_sigs[n] |= {warning_signature(e) for e in found}
                lines += len(found)
                steps, compactions = sessions[n][2], sessions[n][4]
                stop = (
                    compactions[bisect.bisect_right(compactions, ts)]
                    if (bisect.bisect_right(compactions, ts) < len(compactions))
                    else None
                )
                later = sum(1 for t, _ in steps if t > ts and (stop is None or t < stop))
                overhead += len(render(found)) // CHARS_PER_TOKEN * later
            else:
                n, episode_key, f = payload
                failures += 1
                sig = signature(f.tool, f.command, f.error)
                seen_in = first_seen.setdefault(sig, episode_key)
                if seen_in == episode_key:
                    continue
                repeats += 1
                crossed += seen_in[0] != n
                cost = sessions[n][3].get(f.call_id, 0)
                saved_repeat_tokens += cost
                if sig in shown_sigs[n]:
                    caught += 1
                    saved += cost
    finally:
        memory.close()

    total_steps = sum(len(s[2]) for s in sessions)
    total_tokens = sum(t for s in sessions for _, t in s[2])
    pct = lambda part, whole: round(100 * part / whole, 2) if whole else 0.0  # noqa: E731
    return {
        "sessions": len(sessions),
        "agent_steps": total_steps,
        "tokens": total_tokens,
        "failed_calls": failures,
        "without_mimir": {
            "repeated_failures": repeats,
            "first_failed_in_an_earlier_session": crossed,
            "steps_pct": pct(repeats, total_steps),
            "tokens": saved_repeat_tokens,
            "tokens_pct": pct(saved_repeat_tokens, total_tokens),
        },
        "with_prompt_lookup": {
            "repeats_caught": caught,
            "caught_pct": pct(caught, repeats),
            "lines_shown": lines,
            "tokens_saved": saved,
            "tokens_overhead": overhead,
            "tokens_net": saved - overhead,
            "tokens_net_pct": pct(saved - overhead, total_tokens),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="replay_history", description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=claude_code.DEFAULT_ROOT)
    parser.add_argument("--k", type=int, default=SHOWN, help="failures shown per prompt")
    parser.add_argument("--record-every", type=int, default=RECORD_EVERY, help="seconds")
    args = parser.parse_args()
    print(json.dumps(replay(args.root, args.k, args.record_every), indent=2))


if __name__ == "__main__":
    main()
