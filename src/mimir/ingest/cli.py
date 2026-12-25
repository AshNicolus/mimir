"""mimir-ingest: turn raw agent session logs into Mimir experiences.

mimir-ingest run --model qwen2.5:1.5b
mimir-ingest run --dry-run
mimir-ingest report
"""

from __future__ import annotations

import argparse
import sys

from ..core import Mimir
from ..mcp_server import default_db_path  # one store path for both CLIs
from .clean import asks
from .extract import Extractor, OllamaExtractor
from .failures import failed_calls, scrub, store_failures
from .fallback import heuristic_bucket
from .models import Turn
from .readers import claude_code, cursor
from .report import build_report
from .segment import segment
from .store import store_episode

READERS = {
    "claude-code": claude_code.read_all_sessions,
    "cursor": cursor.read_all_sessions,
}


def build_extractor(model: str | None) -> OllamaExtractor | None:
    return OllamaExtractor(model=model) if model else None


def ingest_session(
    memory: Mimir | None,
    source: str,
    session_id: str,
    turns: list[Turn],
    extractor: Extractor | None = None,
) -> tuple[int, int, int]:
    """Store one session's episodes and failed calls; returns (classified,
    skipped, failures). With no memory it prints what it would store."""
    classified = skipped = failures = 0
    ask = ""
    for episode in segment(source, session_id, turns):
        bucketed = extractor.extract(episode) if extractor else None
        classifier = extractor.name if bucketed else "heuristic"
        if bucketed is None:
            bucketed = heuristic_bucket(episode, earlier_ask=ask)
        ask = (asks(episode) or [ask])[-1]
        if memory is None:
            print(f"[{bucketed.category}] {scrub(bucketed.task)} -> {scrub(bucketed.action)}")
            for f in failed_calls(episode):
                print(f"  failed: {f.action} -> {f.error}")
                if f.fixed_by:
                    print(f"  fixed by: {f.fixed_by}")
            classified += 1
            continue
        exp = store_episode(memory, episode, bucketed, classifier)
        classified += 1 if exp is not None else 0
        skipped += 1 if exp is None else 0
        failures += store_failures(memory, episode, bucketed.task)
    return classified, skipped, failures


def run(args: argparse.Namespace) -> None:
    sessions = READERS[args.source]()
    if args.limit:
        sessions = dict(list(sessions.items())[: args.limit])
    extractor = build_extractor(args.model)

    memory = None if args.dry_run else Mimir(args.db)
    before = memory.count() if memory else 0
    classified = skipped = failures = 0
    try:
        for session_id, turns in sessions.items():
            c, s, f = ingest_session(memory, args.source, session_id, turns, extractor)
            classified, skipped, failures = classified + c, skipped + s, failures + f
        after = memory.count() if memory else 0
    finally:
        if memory is not None:
            memory.close()
    if args.dry_run:
        print(f"{classified} episodes classified, nothing written (dry run)", file=sys.stderr)
    else:
        # The count delta can be smaller than what was stored: re-ingesting a
        # session replaces its earlier rows, and can remove ones stored twice.
        added = after - before
        rows = f"{added} new rows" if added >= 0 else f"{-added} fewer rows"
        print(
            f"{classified} classified, {failures} failed calls, {rows}, {skipped} skipped",
            file=sys.stderr,
        )
    if extractor and extractor.abstained:
        reasons = ", ".join(f"{why} ({n})" for why, n in extractor.abstained.most_common())
        print(
            f"{extractor.abstained.total()} of {classified} episodes fell back to the heuristic: "
            f"{reasons}",
            file=sys.stderr,
        )


def report(args: argparse.Namespace) -> None:
    memory = Mimir(args.db)
    try:
        print(build_report(memory))
    finally:
        memory.close()


def main() -> None:
    # Real session content can hold arbitrary Unicode; a console locked to a
    # narrow codepage (cp1252 on Windows) must not crash a run over it.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(prog="mimir-ingest")
    parser.add_argument("--db", default=default_db_path(), help="Mimir store path")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="ingest raw session logs into the store")
    run_parser.add_argument("--source", choices=sorted(READERS), default="claude-code")
    run_parser.add_argument("--model", default=None, help="Ollama model tag; omit for heuristic")
    run_parser.add_argument("--limit", type=int, default=None, help="cap sessions processed")
    run_parser.add_argument("--dry-run", action="store_true", help="print, don't write anything")
    run_parser.set_defaults(func=run)

    report_parser = sub.add_parser("report", help="print aggregate insights from stored episodes")
    report_parser.set_defaults(func=report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
