"""Failed tool calls become failure experiences."""

from datetime import datetime, timedelta, timezone

from mimir import Mimir
from mimir.ingest.failures import error_line, failed_calls, scrub, store_failures
from mimir.ingest.models import Episode, ToolCall, Turn

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def episode(*pairs, cwd="/work/app"):
    """One user ask, then (tool, command, error) calls, each answered by a result."""
    turns = [Turn("user", "deploy the app to staging", T0)]
    for i, (tool, command, error) in enumerate(pairs):
        at = T0 + timedelta(seconds=2 * i + 1)
        turns.append(Turn("assistant", "", at, [ToolCall(tool, command, id=f"c{i}")]))
        result = ToolCall("tool_result", error or "ok", id=f"c{i}", error=error)
        turns.append(Turn("user", "", at + timedelta(seconds=1), [result], cwd=cwd))
    return Episode("claude-code", "s1", turns)


def test_error_line_skips_the_exit_code_and_finds_the_message():
    assert error_line("Exit code 127\nzsh: command not found: uvx") == "zsh: command not found: uvx"


def test_error_line_reports_the_exception_of_a_traceback():
    output = "Traceback (most recent call last):\n  File \"x.py\", line 1\nKeyError: 'gpu'"
    assert error_line(output) == "KeyError: 'gpu'"


def test_error_line_is_none_when_nothing_failed():
    assert error_line("Exit code 1") is None  # a grep that matched nothing
    assert error_line("Exit code 1\n# retries on error, then gives up") is None  # file contents


def test_error_line_keeps_permission_denials():
    assert "denied" in error_line("Permission for this action was denied by the classifier.")


def test_scrub_masks_common_credentials():
    assert scrub('curl -H "Authorization: Bearer abcdef123456789"') == (
        'curl -H "Authorization: Bearer ***"'
    )
    assert scrub("OPENAI_API_KEY=sk-live123 python run.py") == "OPENAI_API_KEY=*** python run.py"
    assert scrub("psql postgres://admin:hunter2@db/app") == "psql postgres://admin:***@db/app"
    assert (
        scrub("git push https://ghp_" + "a" * 36 + "@github.com")
        == "git push https://***@github.com"
    )
    assert scrub("ssh deploy@host ./deploy.sh") == "ssh deploy@host ./deploy.sh"


def test_failed_calls_pairs_each_failed_result_with_its_call():
    ep = episode(
        ("Bash", "ssh deploy@host ./deploy.sh", "Host key verification failed."),
        ("Bash", "ls", None),
    )
    [f] = failed_calls(ep)
    assert (f.tool, f.command, f.error) == (
        "Bash",
        "ssh deploy@host ./deploy.sh",
        "Host key verification failed.",
    )
    assert f.project == "/work/app"
    assert f.action == "Bash: ssh deploy@host ./deploy.sh"


def test_failed_calls_skips_file_tool_state_errors():
    ep = episode(("Edit", "app.py", "<tool_use_error>File has not been read yet."))
    assert failed_calls(ep) == []


def test_failed_calls_scrubs_secrets():
    ep = episode(("Bash", "TOKEN=abc123secret curl api", "curl: (6) Could not resolve host: api"))
    assert failed_calls(ep)[0].command == "TOKEN=*** curl api"


def test_store_failures_writes_one_failure_row_per_distinct_failure():
    ep = episode(
        ("Bash", "ssh deploy@host ./deploy.sh", "Host key verification failed."),
        ("Bash", "ssh deploy@host ./deploy.sh", "Host key verification failed."),
    )
    memory = Mimir(":memory:")
    try:
        assert store_failures(memory, ep, "deploy the app to staging") == 1
        [exp] = memory.recall("deploy staging", outcome="failure")
        assert exp.action == "Bash: ssh deploy@host ./deploy.sh"
        assert exp.context["failure_reason"] == "Host key verification failed."
        assert exp.context["project"] == "/work/app"
        assert exp.score == 0.0
    finally:
        memory.close()


def test_store_failures_replaces_rather_than_duplicates_on_reingest():
    ep = episode(("Bash", "make build", "make: *** No rule to make target 'build'.  Stop."))
    memory = Mimir(":memory:")
    try:
        store_failures(memory, ep, "build it")
        store_failures(memory, ep, "build it")
        assert memory.count() == 1
    finally:
        memory.close()
