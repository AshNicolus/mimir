"""The Claude Code reader: real schema shape, in a fixture, not personal data."""

from pathlib import Path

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
