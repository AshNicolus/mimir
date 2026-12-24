"""Failed tool calls become failure experiences."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from mimir import Mimir
from mimir.ingest.failures import error_line, failed_calls, scrub, store_failures
from mimir.ingest.cli import ingest_session
from mimir.ingest.models import Episode, ToolCall, Turn
from mimir.ingest.readers.claude_code import read_session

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


def test_a_failure_copied_into_a_resumed_session_is_stored_once(tmp_path):
    def entry(second, content, role="user"):
        at = f"2026-01-01T10:00:0{second}Z"
        return {
            "timestamp": at,
            "sessionId": "first",
            "message": {"role": role, "content": content},
        }

    call = {"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": "./deploy.sh"}}
    result = {"type": "tool_result", "tool_use_id": "c1", "is_error": True}
    result["content"] = "Exit code 255\nHost key verification failed."
    copied = [entry(0, "deploy it"), entry(1, [call], "assistant"), entry(2, [result])]
    later = {**entry(3, "now check it"), "sessionId": "resumed"}
    memory = Mimir(":memory:")
    try:
        for name, entries in (("first", copied), ("resumed", [*copied, later])):
            path = tmp_path / f"{name}.jsonl"
            path.write_text("\n".join(json.dumps(e) for e in entries))
            turns = read_session(path)
            if name == "resumed":  # what 0.3.0 left behind: a row under the resumed session's id
                as_before = [replace(t, session_id=None) for t in turns]
                store_failures(memory, Episode("claude-code", name, as_before), "deploy it")
                assert len(memory.recall("deploy", outcome="failure")) == 2
            ingest_session(memory, "claude-code", name, turns)
        [failure] = memory.recall("deploy", outcome="failure")
        assert failure.context["session_id"] == "first"
    finally:
        memory.close()


def test_normalize_remote_gives_one_name_per_repo_and_drops_credentials():
    from mimir.ingest.failures import normalize_remote

    expected = "github.com/Org/repo"
    assert normalize_remote("git@github.com:Org/repo.git") == expected
    assert normalize_remote("https://x-access-token:ghp_secret@github.com/Org/repo") == expected
    assert normalize_remote("ssh://git@GitHub.com:22/Org/repo.git/") == expected
    assert normalize_remote("/srv/git/repo.git") is None  # a local path has no shared name
    assert normalize_remote("file:///srv/git/repo") is None
    assert normalize_remote("C:\\repos\\repo") is None


def clone(path, url):
    (path / ".git").mkdir(parents=True)
    (path / ".git" / "config").write_text(
        f'[core]\n\tbare = false\n[remote "upstream"]\n\turl = /elsewhere\n'
        f'[remote "origin"]\n\turl = {url}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n'
    )
    return path


def test_project_is_the_origin_remote_from_any_folder_of_a_clone(tmp_path):
    from mimir.ingest.failures import project_of

    repo = clone(tmp_path / "laptop-a" / "app", "git@github.com:Org/app.git")
    (repo / "src" / "deep").mkdir(parents=True)
    assert project_of(str(repo)) == "github.com/Org/app"
    assert project_of(str(repo / "src" / "deep")) == "github.com/Org/app"
    other = clone(tmp_path / "laptop-b" / "code" / "app", "https://github.com/Org/app")
    assert project_of(str(other)) == project_of(str(repo))  # two clones, one project


def test_project_follows_a_worktree_to_its_shared_config(tmp_path):
    from mimir.ingest.failures import project_of

    main = clone(tmp_path / "app", "git@github.com:Org/app.git")
    gitdir = main / ".git" / "worktrees" / "feature"
    gitdir.mkdir(parents=True)
    (gitdir / "commondir").write_text("../..\n")
    worktree = tmp_path / "app-feature"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n")
    assert project_of(str(worktree)) == "github.com/Org/app"


def test_project_falls_back_to_the_folder_outside_a_clone(tmp_path):
    from mimir.ingest.failures import project_of

    assert project_of(str(tmp_path)) == str(tmp_path)
    assert project_of(None) is None


def test_failures_recorded_in_a_clone_are_tagged_with_its_remote(tmp_path):
    repo = clone(tmp_path / "app", "git@github.com:Org/app.git")
    ep = episode(("Bash", "make deploy", "make: *** [deploy] Error 1"), cwd=str(repo))
    assert failed_calls(ep)[0].project == "github.com/Org/app"


def test_store_failures_masks_credentials_in_the_task():
    ep = episode(("Bash", "make deploy", "make: *** [deploy] Error 1"))
    memory = Mimir(":memory:")
    try:
        store_failures(memory, ep, "deploy with TOKEN=abcdef123456 set")
        [exp] = memory.recall("deploy", outcome="failure")
        assert exp.task == "deploy with TOKEN=*** set"
    finally:
        memory.close()
