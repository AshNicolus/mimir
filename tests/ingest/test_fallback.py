"""heuristic_bucket() and infer_outcome(): the always-succeeds fallback."""

from datetime import datetime, timedelta, timezone

import pytest

from mimir import Outcome
from mimir.ingest.fallback import heuristic_bucket, infer_outcome
from mimir.ingest.models import Episode, ToolCall, Turn

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def episode_of(*texts: str, tool_names: tuple[str, ...] = ()) -> Episode:
    turns = [
        Turn(role="user", text=t, timestamp=BASE + timedelta(minutes=i))
        for i, t in enumerate(texts)
    ]
    if tool_names:
        turns.append(
            Turn(
                role="assistant",
                text="",
                timestamp=BASE + timedelta(minutes=len(texts)),
                tool_calls=[ToolCall(name=n, preview="") for n in tool_names],
            )
        )
    return Episode(source="claude-code", session_id="s1", turns=turns)


def test_fix_keywords_bucket_as_fix():
    assert heuristic_bucket(episode_of("there is a bug in the login flow")).category == "fix"


def test_feature_keywords_bucket_as_feature():
    assert heuristic_bucket(episode_of("add a new export button")).category == "feature"


def test_refactor_keywords_bucket_as_refactor():
    assert heuristic_bucket(episode_of("refactor the auth module")).category == "refactor"


def test_no_signal_falls_back_to_other():
    assert heuristic_bucket(episode_of("what time is it")).category == "other"


def test_task_is_the_first_user_message():
    bucketed = heuristic_bucket(episode_of("fix the flaky test", "some other later text"))
    assert bucketed.task == "fix the flaky test"


def turn(role: str, text: str, minute: int, tools: tuple[str, ...] = ()) -> Turn:
    calls = [ToolCall(name=n, preview="") for n in tools]
    return Turn(role=role, text=text, timestamp=BASE + timedelta(minutes=minute), tool_calls=calls)


def test_action_is_what_the_assistant_said_it_did():
    ep = Episode(
        "claude-code",
        "s1",
        [
            turn("user", "fix the login bug", 0),
            turn("assistant", "Fixed the token\n  expiry check.", 1, tools=("Edit",)),
        ],
    )
    assert heuristic_bucket(ep).action == "Fixed the token expiry check."


def test_action_skips_the_pleasantry_after_the_users_reaction():
    ep = Episode(
        "claude-code",
        "s1",
        [
            turn("user", "fix the login bug", 0),
            turn("assistant", "Fixed the token expiry check.", 1),
            turn("user", "thanks, works now", 2),
            turn("assistant", "You're welcome!", 3),
        ],
    )
    assert heuristic_bucket(ep).action == "Fixed the token expiry check."


def test_action_without_assistant_text_is_scoped_to_the_task():
    with_tools = heuristic_bucket(episode_of("fix it", tool_names=("Edit", "Bash")))
    assert "Bash, Edit" in with_tools.action and "fix it" in with_tools.action
    talk = heuristic_bucket(episode_of("just talking"))
    assert "discussion only" in talk.action and "just talking" in talk.action


def test_heuristic_rows_do_not_pool_into_one_recommendation():
    # Regression: a constant action like "used tools: Bash" collected every
    # episode's wins and won recommend() for any matching task.
    from mimir import Mimir

    memory = Mimir(":memory:")
    for i, work in enumerate(["Patched the login retry loop", "Raised the login pool size"]):
        for n in range(3):
            ep = Episode(
                "claude-code",
                f"s{i}{n}",
                [
                    turn("user", f"login is slow, case {n}", 0),
                    turn("assistant", work, 1, tools=("Bash",)),
                    turn("user", "thanks, works now", 2),
                    turn("assistant", "Glad it helped!", 3),
                ],
            )
            b = heuristic_bucket(ep)
            memory.record(b.task, b.action, outcome=b.outcome)
    stats = memory.storage.aggregate_actions("login slow")
    assert sorted(s.action for s in stats) == [
        "Patched the login retry loop",
        "Raised the login pool size",
    ]


def test_heuristic_bucket_always_sets_an_outcome():
    assert heuristic_bucket(episode_of("anything")).outcome is not None


def test_infer_outcome_reads_positive_reaction():
    assert infer_outcome(episode_of("fix the bug", "thanks, works now")) is Outcome.SUCCESS


def test_infer_outcome_reads_negative_reaction():
    assert infer_outcome(episode_of("fix the bug", "still broken")) is Outcome.FAILURE


def test_infer_outcome_defaults_to_partial_when_ambiguous():
    assert infer_outcome(episode_of("fix the bug", "ok let's move on")) is Outcome.PARTIAL


def test_a_failure_reaction_is_read_before_the_assistants_last_word():
    ep = Episode(
        "claude-code",
        "s1",
        [
            turn("user", "fix the login bug", 0),
            turn("assistant", "Fixed.", 1),
            turn("user", "that\u2019s wrong", 2),
            turn("assistant", "Looking again.", 3),
            turn("assistant", "Here is what I see.", 4),
        ],
    )
    assert infer_outcome(ep) is Outcome.FAILURE


def test_the_opening_ask_is_not_a_reaction():
    assert infer_outcome(episode_of("login is not working")) is Outcome.PARTIAL


def test_harness_text_is_not_a_reaction():
    note = "<system-reminder>it still fails, worse than before</system-reminder>"
    assert infer_outcome(episode_of("fix the bug", note)) is Outcome.PARTIAL


def ran(command: str, signal: str | None, minute: int) -> list[Turn]:
    call = ToolCall(name="Bash", preview=command, id=f"c{minute}")
    result = ToolCall(name="tool_result", preview="", id=f"c{minute}", signal=signal)
    at = BASE + timedelta(minutes=minute)
    return [Turn("assistant", "", at, [call]), Turn("user", "", at, [result])]


@pytest.mark.parametrize(
    ("command", "signal", "expected"),
    [
        ("pytest -q", "passed", Outcome.SUCCESS),
        ("npm test", "failed", Outcome.FAILURE),
        ("git push origin main", None, Outcome.SUCCESS),
        ("git push origin main", "error", Outcome.PARTIAL),
        ("cat old.log", "failed", Outcome.PARTIAL),
        ("cat pytest.log", "failed", Outcome.PARTIAL),
        ("pytest.ini", "failed", Outcome.PARTIAL),
        ("echo 'git push'", None, Outcome.PARTIAL),
        ('git commit -m "then\ngit push"', None, Outcome.PARTIAL),
        ("git commit -F - <<'EOF'\ngit push\nEOF", None, Outcome.PARTIAL),
        ("git commit -F - <<'EOF'\nwhy\nEOF\ngit push", None, Outcome.SUCCESS),
        ("cd app && CI=1 uv run pytest -q", "passed", Outcome.SUCCESS),
        (".venv/bin/python -m pytest", "passed", Outcome.SUCCESS),
        ('CI=1 timeout 300 "$W/bin/python" -m pytest -q', "passed", Outcome.SUCCESS),
        ("timeout 60 .venv/bin/pytest", "failed", Outcome.FAILURE),
        ("git -C app push", None, Outcome.SUCCESS),
    ],
)
def test_outcome_from_what_commands_did(command, signal, expected):
    turns = [turn("user", "fix the login bug", 0), *ran(command, signal, 1)]
    assert infer_outcome(Episode("claude-code", "s1", turns)) is expected


def wrote(kind: str, subject: str, minute: int, signal: str | None = None) -> list[Turn]:
    turns = ran("git commit", signal, minute)
    turns[0].tool_calls[0].subjects = [(kind, subject)]
    return turns


def action_of(*turns: Turn) -> str:
    ask = turn("user", "fix the login bug", 0)
    return heuristic_bucket(Episode("claude-code", "s1", [ask, *turns])).action


def test_action_opens_with_the_pull_requests_then_the_commits():
    action = action_of(
        *wrote("commit", "Raise the token lifetime", 1, signal="passed"),
        *wrote("commit", "Stop login loops", 2),
        *wrote("pr", "Stop login loops", 3),
        turn("assistant", "Both are\n up for review.", 4),
    )
    assert action == "Stop login loops; Raise the token lifetime. Both are up for review."


@pytest.mark.parametrize("signal", ["error", "failed"])
def test_a_commit_that_failed_is_left_out(signal):
    turns = wrote("commit", "Stop login loops", 1, signal=signal)
    assert action_of(*turns, turn("assistant", "The hook failed.", 2)) == "The hook failed."
    assert action_of(turns[0], turn("assistant", "Stopped.", 2)) == "Stopped."  # no result


def test_a_generic_commit_never_stands_alone():
    # Regression guard: recommend() would pool a bare "minor fixes" across unrelated work.
    commit = wrote("commit", "minor fixes", 1)
    said = action_of(*commit, turn("assistant", "Renamed the flag.", 2))
    assert said == "minor fixes. Renamed the flag."
    assert action_of(*commit) == "minor fixes (for: fix the login bug)"


def test_the_last_signal_wins():
    turns = [
        turn("user", "fix the login bug", 0),
        *ran("pytest", "failed", 1),
        *ran("pytest", "passed", 2),
    ]
    assert infer_outcome(Episode("claude-code", "s1", turns)) is Outcome.SUCCESS
    turns.append(turn("user", "still broken", 3))
    assert infer_outcome(Episode("claude-code", "s1", turns)) is Outcome.FAILURE


def test_task_skips_harness_text_and_acknowledgements():
    paste = '<pasted_content id="a1">\nlog\n</pasted_content id="a1">'
    ep = episode_of("<system-reminder>x</system-reminder>", "yeah go ahead", f"{paste} fix the 502")
    assert heuristic_bucket(ep).task == "fix the 502"


def test_an_episode_that_only_carries_on_takes_the_earlier_ask():
    ep = episode_of("yeah go ahead")
    assert heuristic_bucket(ep, earlier_ask="add an export button").task == "add an export button"


def test_asking_for_a_merge_is_not_a_success():
    assert infer_outcome(episode_of("fix the bug", "merge it")) is Outcome.PARTIAL
    assert infer_outcome(episode_of("fix the bug", "merged #88")) is Outcome.SUCCESS


@pytest.mark.parametrize("text", ["nothing works", "it never works", "not great"])
def test_a_negated_positive_is_a_failure(text):
    assert infer_outcome(episode_of("fix the bug", text)) is Outcome.FAILURE


@pytest.mark.parametrize("text", ["still broken", "it\u2019s still not working", "perfect, thanks"])
def test_a_bare_verdict_does_not_become_the_task(text):
    ep = episode_of(text)
    assert heuristic_bucket(ep, earlier_ask="fix the 502").task == "fix the 502"
    # It judges the earlier episode, so this one's outcome stays open.
    assert infer_outcome(ep) is Outcome.PARTIAL


def test_a_report_that_names_the_broken_thing_is_a_task():
    ep = episode_of("login is not working")
    assert heuristic_bucket(ep, earlier_ask="fix the 502").task == "login is not working"


def test_only_the_shell_runs_commands():
    turns = ran("git push", None, 1)
    turns[0].tool_calls[0].name = "Write"
    assert infer_outcome(Episode("claude-code", "s1", turns)) is Outcome.PARTIAL
