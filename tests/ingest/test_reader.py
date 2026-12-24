"""The Claude Code reader: real schema shape, in a fixture, not personal data."""

from pathlib import Path

import pytest

from mimir.ingest.readers.claude_code import parse_entry, parse_timestamp, read_session

FIXTURE = Path(__file__).parent / "fixtures" / "sample_session.jsonl"


def test_reads_the_main_line_only():
    turns = read_session(FIXTURE)
    assert [t.role for t in turns] == ["user", "assistant", "user", "user"]


def test_sidechain_is_dropped():
    turns = read_session(FIXTURE)
    texts = " ".join(t.text for t in turns)
    assert "sub-agent branch" not in texts


def test_malformed_line_is_skipped_not_fatal():
    turns = read_session(FIXTURE)
    assert len(turns) == 4  # the invalid-JSON line contributed nothing, and nothing raised


def test_tool_use_is_captured_as_a_preview_not_inlined():
    turns = read_session(FIXTURE)
    assistant_turn = turns[1]
    assert assistant_turn.tool_calls[0].name == "Edit"
    assert "app.py" in assistant_turn.tool_calls[0].preview


def test_tool_result_is_captured_on_the_next_turn():
    turns = read_session(FIXTURE)
    result_turn = turns[2]
    assert result_turn.tool_calls[0].name == "tool_result"
    assert "edited successfully" in result_turn.tool_calls[0].preview


def test_queue_operation_lines_are_ignored():
    turns = read_session(FIXTURE)
    assert all(t.text != "" or t.tool_calls for t in turns)


def test_parse_entry_rejects_non_user_assistant_roles():
    assert parse_entry({"message": {"role": "system", "content": "x"}}) is None


def test_parse_timestamp_handles_zulu_suffix():
    ts = parse_timestamp("2026-01-01T10:00:00.000Z")
    assert ts is not None and ts.year == 2026


def test_parse_timestamp_rejects_garbage():
    assert parse_timestamp("not a date") is None
    assert parse_timestamp(None) is None


def entry(role, content, **extra):
    message = {"role": role, "content": content}
    return {"timestamp": "2026-01-01T10:00:00Z", "message": message, **extra}


def test_bash_call_previews_the_command_and_keeps_its_id():
    block = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "make test"}}
    [call] = parse_entry(entry("assistant", [block])).tool_calls
    assert (call.preview, call.id) == ("make test", "t1")


BY = "Co-Authored-By: A Bot <bot@example.com>"


@pytest.mark.parametrize(
    ("command", "subjects"),
    [
        (f'git commit -q -m "Retry the login call\n\nWhy.\n\n{BY}"', ["Retry the login call"]),
        ("true && " * 40 + 'git commit -m "Past the preview"', ["Past the preview"]),
        (f'git add -A && git commit -am "Read \\`x\\`" -m "{BY}"', ["Read `x`"]),
        (f"git commit -F - <<'EOF' && git push\nDon't retry\n\n{BY}\nEOF", ["Don't retry"]),
        (f'git commit -m "$(cat <<\'EOF\'\nSay "hi"\n\n{BY}\nEOF\n)"', ['Say "hi"']),
        ("git -c user.name='A B' commit -m 'Keep $HOME as is'", ["Keep $HOME as is"]),
        (f'git commit -m "Fix the port\\n\\n{BY}"', ["Fix the port"]),
        (f"git commit -m $'Fix the port\\n\\n{BY}'", ["Fix the port"]),
        ('git commit --amend -m "Say it better"', ["Say it better"]),
        ('git commit -m "One"; make && git commit -m "Two"', ["One", "Two"]),
        # No subject in the log, and nothing else is read in its place.
        (f'git commit -m "$MSG" -m "{BY}"', []),
        (f'git commit -m wip -m "{BY}"', []),
        ('git commit --amend --no-edit && python -m "tests"', []),
        ("git commit -F msg.txt\ncat <<'EOF'\nnot a subject\nEOF", []),
        ("git commit -F - <<< $MSG\ngit push", []),
        # Mentioned, not run.
        ("echo 'git commit -m \"x\"'", []),
        ("cat > notes.md <<'EOF'\ngit commit -m \"x\"\nEOF", []),
    ],
)
def test_commit_subjects_are_read_from_the_full_command(command, subjects):
    block = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": command}}
    [call] = parse_entry(entry("assistant", [block])).tool_calls
    assert call.subjects == [("commit", s) for s in subjects]


def test_a_pull_request_gives_its_title_not_its_body():
    command = (
        "gh pr create \\\n  --body \"$(cat <<'EOF'\n## Why\ngit commit -m 'x'\nEOF\n)\" \\\n"
        '  --title "Add a login page" && gh pr create --fill --body "--title"'
    )
    block = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": command}}
    [call] = parse_entry(entry("assistant", [block])).tool_calls
    assert call.subjects == [("pr", "Add a login page")]


def test_failed_tool_result_carries_its_error_line_and_the_cwd():
    output = 'Traceback (most recent call last):\n  File "x.py"\n' + "x" * 300 + "\nKeyError: 'gpu'"
    block = {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": output}
    turn = parse_entry(entry("user", [block], cwd="/work/app"))
    [result] = turn.tool_calls
    # read from the full output: the 200-character preview has already cut this line off
    assert result.error == "KeyError: 'gpu'"
    assert result.id == "t1" and turn.cwd == "/work/app"


def test_successful_tool_result_has_no_error():
    block = {"type": "tool_result", "tool_use_id": "t1", "content": "error handling looks fine"}
    assert parse_entry(entry("user", [block])).tool_calls[0].error is None


def user_entry(**extra) -> dict:
    message = {"role": "user", "content": extra.pop("content", "hello")}
    return {"message": message, "timestamp": "2026-01-01T00:00:00Z", **extra}


@pytest.mark.parametrize(
    ("extra", "human"),
    [
        ({}, True),
        ({"origin": {"kind": "human"}}, True),
        ({"origin": {"kind": "task-notification"}}, False),
        ({"isMeta": True}, False),
        ({"isCompactSummary": True}, False),
    ],
)
def test_marks_who_wrote_a_user_turn(extra, human):
    assert parse_entry(user_entry(**extra)).human is human


@pytest.mark.parametrize(
    ("output", "is_error", "signal"),
    [
        ("x" * 500 + "\n257 passed, 12 skipped in 1.9s", False, "passed"),
        ("2 failed, 5 passed in 3s", True, "failed"),
        ("test result: ok. 5 passed; 0 failed; 0 ignored", False, "passed"),
        (" ! [rejected] main -> main (fetch first)", False, "error"),
        ("boom", True, "error"),
        ("1 passed, 1 error in 2s", False, "failed"),
        ("5 passed, 0 errors", False, "passed"),
        ("5 passed in 1s\nlint broke", True, "error"),
        ("all good", False, None),
    ],
)
def test_signal_is_read_from_the_full_output(output, is_error, signal):
    block = {"type": "tool_result", "tool_use_id": "t", "content": output, "is_error": is_error}
    assert parse_entry(user_entry(content=[block])).tool_calls[0].signal == signal


def test_a_malformed_text_block_is_skipped():
    texts = [{"type": "text", "text": None}, {"type": "text", "text": "1 failed"}]
    result = {"type": "tool_result", "tool_use_id": "t", "content": texts}
    parsed = parse_entry(user_entry(content=[result, *texts]))
    assert parsed.tool_calls[0].signal == "failed"
    assert parsed.text == "1 failed"
