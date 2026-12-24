"""The MCP server: tool bodies, then the registration layer.

The MimirTools tests need no MCP SDK, which is the point of keeping the logic
separate from the protocol wiring.
"""

import asyncio
import json

import pytest

from mimir import Mimir
from mimir.mcp_server import (
    DEFAULT_DB_PATH,
    MimirTools,
    attempts_to_text,
    build_server,
    clamp,
    default_db_path,
    experience_to_dict,
    parse_outcome,
)


@pytest.fixture
def tools(memory):
    return MimirTools(memory)


def test_record_and_recall_round_trip(tools):
    stored = tools.record_experience("fix login latency", "add a redis cache", "success")
    assert stored["outcome"] == "success"
    assert stored["score"] == 1.0

    found = tools.recall_experiences("login latency")
    assert found["count"] == 1
    assert found["experiences"][0]["id"] == stored["id"]


def test_record_failure_keeps_the_reason(tools):
    stored = tools.record_failure("throttle clients", "fixed window limiter", "missed WebSockets")
    assert stored["outcome"] == "failure"
    assert stored["context"]["failure_reason"] == "missed WebSockets"


def test_recall_can_filter_to_failures(tools):
    tools.record_experience("api latency", "add a cache", "success")
    tools.record_failure("api latency", "raise thread count", "thrashing")

    failures = tools.recall_experiences("api latency", outcome="failure")
    assert [e["action"] for e in failures["experiences"]] == ["raise thread count"]


def test_recommend_reports_the_track_record(tools):
    for _ in range(5):
        tools.record_experience("api latency", "add a cache", "success")

    rec = tools.recommend_action("api latency")
    assert rec["found"] is True
    assert rec["recommended_action"] == "add a cache"
    assert rec["success_count"] == 5
    assert 0.0 < rec["confidence"] <= 1.0
    assert rec["supporting_ids"]


def test_recommend_explains_itself_when_memory_is_empty(tools):
    rec = tools.recommend_action("something never seen")
    assert rec["found"] is False
    assert "record" in rec["detail"]


def test_recommend_can_explore(tools):
    for _ in range(5):
        tools.record_experience("api latency", "add a cache", "success")
    assert tools.recommend_action("api latency", explore=True)["found"] is True


def test_oversized_requests_are_clamped(tools):
    for i in range(12):
        tools.record_experience(f"task {i} about latency", "an action")

    assert tools.recall_experiences("latency", k=10_000)["count"] == 10


def attempt(**fields):
    return {
        "outcome": "success",
        "created_at": "2026-12-20T10:00:00+00:00",
        "task": "fix api latency",
        "action": "add a cache",
        "context": {},
        **fields,
    }


def test_each_attempt_is_one_line_with_what_an_agent_can_use():
    imported = {"agent": "claude-code", "session_id": "058eafd2", "kind": "tool_failure"}
    failed = attempt(
        outcome="failure",
        action="raise the\n  thread count",
        context={
            **imported,
            "failure_reason": "thrashing",
            "project": "github.com/acme/api",
            "fixed_by": "raise the\n  pool size",
        },
    )
    # The caller's own tags show, even ones that share a name with an imported row's.
    tagged = attempt(context={"source": "billing.csv", "repo": "api"})
    assert attempts_to_text([attempt(), failed, tagged]).splitlines() == [
        "success 2026-12-20: add a cache | task: fix api latency",
        "failure 2026-12-20: raise the thread count | reason: thrashing"
        " | fixed by: raise the pool size | task: fix api latency | project=github.com/acme/api",
        "success 2026-12-20: add a cache | task: fix api latency | source=billing.csv, repo=api",
    ]


def test_long_text_is_cut_unless_the_attempt_is_alone():
    context = {"failure_reason": "r" * 5000, "fixed_by": "f" * 5000, "repo": "x" * 5000}
    long = attempt(task="t" * 5000, action="a" * 5000, context=context)
    lines = attempts_to_text([long, long]).splitlines()
    assert len(lines) == 2 and all(len(line) < 833 for line in lines)
    whole = attempts_to_text([long])
    assert all(char * 5000 in whole for char in "tarfx")
    assert "if x:\\n    y()" in attempts_to_text([attempt(action="if x:\n    y()")])


def test_bad_outcome_names_the_valid_options(tools):
    with pytest.raises(ValueError, match="success, failure, partial"):
        tools.record_experience("a task", "an action", outcome="worked-ish")


def test_parse_outcome_accepts_valid_values():
    assert parse_outcome("partial").value == "partial"


# A language model is the caller, so a rejected argument has to say what to send
# instead, without leaking internal model names or linking to library docs.
def test_blank_task_or_action_is_rejected_in_the_callers_terms(tools):
    for field, args in [("task", ("   ", "an action")), ("action", ("a task", ""))]:
        with pytest.raises(ValueError, match=f"{field} must be a non-empty description"):
            tools.record_experience(*args)
        with pytest.raises(ValueError, match=f"{field} must be a non-empty description"):
            tools.record_failure(*args)


def test_out_of_range_score_names_the_range(tools):
    with pytest.raises(ValueError, match="score must be between 0 and 1"):
        tools.record_experience("a task", "an action", score=42.0)


def test_non_numeric_score_is_rejected(tools):
    with pytest.raises(ValueError, match="score must be a number"):
        tools.record_experience("a task", "an action", score="high")


def test_non_object_context_is_rejected(tools):
    with pytest.raises(ValueError, match="context must be an object"):
        tools.record_experience("a task", "an action", context=["not", "a", "dict"])


def test_input_errors_do_not_leak_library_internals(tools):
    with pytest.raises(ValueError) as caught:
        tools.record_experience("  ", "an action")
    message = str(caught.value)
    assert "pydantic" not in message.lower()
    assert "Experience" not in message


def test_contradicting_score_is_reported_back_to_the_caller(tools):
    # The warning would otherwise go to the server's stderr, where no client
    # can see that it stored something self-contradictory.
    result = tools.record_experience("a task", "an action", outcome="failure", score=0.95)
    assert result["outcome"] == "failure"
    assert any("contradicts" in w for w in result["warnings"])


def test_consistent_record_reports_no_warnings(tools):
    assert "warnings" not in tools.record_experience("a task", "an action", outcome="success")


def test_clamp_bounds_values():
    assert clamp(0, 1, 50) == 1
    assert clamp(99, 1, 50) == 50
    assert clamp(7, 1, 50) == 7


def test_serialized_experience_omits_the_embedding(memory):
    exp = memory.record("a task", "an action")
    payload = experience_to_dict(exp)
    assert "embedding" not in payload  # clients can't use hundreds of floats
    assert payload["superseded"] is False


def test_default_db_path_prefers_the_environment(monkeypatch):
    monkeypatch.setenv("MIMIR_DB_PATH", "/tmp/shared.db")
    assert default_db_path() == "/tmp/shared.db"

    monkeypatch.delenv("MIMIR_DB_PATH")
    assert default_db_path() == str(DEFAULT_DB_PATH)


def test_shared_store_is_visible_to_a_second_instance(tmp_path):
    # Two Mimir instances on one file, as two MCP client processes would be.
    db = str(tmp_path / "shared.db")
    first, second = Mimir(db), Mimir(db)
    try:
        MimirTools(first).record_experience("shared task", "shared action", "success")
        found = MimirTools(second).recall_experiences("shared task")
        assert found["experiences"][0]["action"] == "shared action"
    finally:
        first.close()
        second.close()


EXPECTED_TOOLS = {
    "record_experience",
    "record_failure",
    "recall_experiences",
    "recommend_action",
}


@pytest.fixture
def server(tools):
    pytest.importorskip("mcp", reason="the mcp extra is not installed")
    return build_server(tools)


def listed(server):
    # The MCP API is async; drive it directly rather than add a pytest plugin.
    return asyncio.run(server.list_tools())


def test_server_registers_every_tool(server):
    assert {tool.name for tool in listed(server)} == EXPECTED_TOOLS


def test_every_tool_is_described_for_the_model(server):
    for tool in listed(server):
        assert tool.description, f"{tool.name} has no description"


def test_read_and_write_tools_are_annotated(server):
    modes = {t.name: t.annotations.read_only_hint for t in listed(server)}
    assert modes["recall_experiences"] is True
    assert modes["recommend_action"] is True
    assert modes["record_experience"] is False
    assert modes["record_failure"] is False


def test_the_tool_list_stays_cheap(server):
    # A client gives the model all of this every session, used or not. At about
    # 4 characters per token, this holds it under 550 tokens.
    given = [(t.name, t.description, t.input_schema) for t in listed(server)]
    assert len(server.instructions) + len(json.dumps(given)) < 2200


def test_only_the_lookup_asks_to_be_loaded_from_the_start(server):
    # Claude Code hides MCP tools until the agent searches for them, and that search
    # costs a step. Always loading the others would cost every session for nothing.
    always = {t.name for t in listed(server) if (t.meta or {}).get("anthropic/alwaysLoad")}
    assert always == {"recall_experiences"}


def reply(server, name, **args):
    """The text an agent reads back from a tool call."""
    result = asyncio.run(server.call_tool(name, args))
    assert result.structured_content is None  # it would send the whole reply twice
    return "".join(block.text for block in result.content)


def test_an_agent_records_and_looks_up_in_short_text(server, tools):
    assert reply(server, "recall_experiences", query="deploy") == "No matching past attempts."
    assert reply(server, "recommend_action", task="deploy") == "No relevant experience yet."

    task = "fix the deploy"
    saved = reply(server, "record_experience", task=task, action="roll back first")
    assert saved == "Recorded as success."
    failed = reply(server, "record_failure", task=task, action="retry", reason="same error")
    assert failed == "Recorded as failure."
    assert tools.memory.count() == 2

    found = reply(server, "recall_experiences", query="deploy", outcome="failure")
    assert found.startswith("failure ")
    assert found.endswith(": retry | reason: same error | task: fix the deploy")
    best = reply(server, "recommend_action", task="deploy")
    assert best == "confidence 0.23 (1 succeeded, 0 failed, 0 partial): roll back first"


def test_a_contradicting_score_is_reported_in_the_reply(server):
    args = {"task": "a task", "action": "an action", "outcome": "failure", "score": 0.95}
    said = reply(server, "record_experience", **args)
    assert said.startswith("Recorded as failure.\n") and "contradicts" in said


def test_a_rejected_argument_reaches_the_model_with_its_reason(server):
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="score"):
        asyncio.run(server.call_tool("record_experience", {"task": "t", "action": "a", "score": 3}))
