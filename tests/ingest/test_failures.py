"""Failed tool calls become failure experiences."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from mimir import Mimir
from mimir.ingest import failures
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
        signal = "error" if error else None
        result = ToolCall("tool_result", error or "ok", id=f"c{i}", error=error, signal=signal)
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


def fix(command, error, retry, tool="Bash", **result):
    """The fix stored when ``retry`` runs right after the failure and is answered by ``result``."""
    ep = episode(("Bash", command, error), (tool, retry, None))
    answer = ep.turns[-1].tool_calls
    answer[0] = replace(answer[0], **result)
    return failed_calls(ep)[0].fixed_by


NO_PYTHON = ("python run.py --all", "zsh: command not found: python", "python3 run.py --all")


@pytest.mark.parametrize(
    "command, error, retry",
    [
        NO_PYTHON,
        # The shell expands ~ before the error names the path.
        ("cd ~/app && git log", "cd: no such file: /Users/me/app", "cd ~/code/app && git log"),
        # zsh takes =word for a command to look up, and names it without the first "=".
        ("git status; echo ====; git log", "(eval):1: === not found", "git status; git log"),
    ],
)
def test_the_next_command_is_the_fix_when_it_drops_what_the_error_names(command, error, retry):
    assert fix(command, error, retry) == retry


@pytest.mark.parametrize(
    "command, error, retry",
    [
        ("cat a.txt", "cat: a.txt: No such file or directory", "cat b.txt"),  # another file
        ("pytest -q tests/a.py", "E   assert 3 == 4", "pytest -q tests/b.py"),  # names no word
        ("gh pr checks 41", "no checks reported on: 41", "gh pr checks 42"),  # another PR
        # The retry was cut right after "the", so it has not lost that word.
        ("python a.py the list", "Error: denied by the rules", "python a.py the..."),
    ],
)
def test_a_similar_next_command_is_not_always_a_fix(command, error, retry):
    assert fix(command, error, retry) is None


@pytest.mark.parametrize(
    "result",
    [
        {"signal": "failed"},
        {"preview": "Command running in background with ID: b1"},
        {"preview": "zsh: command not found: python3"},  # piped, so it exits 0
        {"id": "another call"},  # interrupted: no result of its own
    ],
)
def test_a_next_command_that_did_not_clearly_work_is_no_fix(result):
    assert fix(*NO_PYTHON, **result) is None


def test_another_tool_is_no_fix():
    assert fix(*NO_PYTHON, tool="mcp__shell__run") is None


def test_only_the_next_command_can_be_the_fix():
    command, error, retry = NO_PYTHON
    ep = episode(("Bash", command, error), ("Bash", "git status", None), ("Bash", retry, None))
    assert failed_calls(ep)[0].fixed_by is None


def test_a_command_sent_before_the_error_came_back_is_no_fix():
    command, error, retry = NO_PYTHON
    ep = episode(("Bash", command, error), ("Bash", retry, None))
    ask, call, failed, alongside, worked = ep.turns
    ep.turns = [ask, call, alongside, failed, worked]
    assert failed_calls(ep)[0].fixed_by is None


def test_a_dry_run_shows_the_fix_under_the_failure(capsys):
    command, error, retry = NO_PYTHON
    ep = episode(("Bash", command, error), ("Bash", retry, None))
    ingest_session(None, "claude-code", "s1", ep.turns)  # no store: only print
    assert f"  failed: Bash: {command} -> {error}\n  fixed by: {retry}\n" in capsys.readouterr().out


def test_importing_again_adds_the_masked_fix_to_the_same_row():
    failed = ("Bash", "TOKEN=abc123secret python run.py", "zsh: command not found: python")
    fixed = ("Bash", "TOKEN=abc123secret python3 run.py", None)
    memory = Mimir(":memory:")
    try:
        store_failures(memory, episode(failed), "run the report")  # the session was still open
        [before] = memory.recall("run the report")
        store_failures(memory, episode(failed, fixed), "run the report")
        [after] = memory.recall("run the report")
        assert after.id == before.id
        assert "fixed_by" not in before.context
        assert after.context["fixed_by"] == "TOKEN=*** python3 run.py"
    finally:
        memory.close()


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


def test_project_keeps_an_internal_git_host(tmp_path):
    repo = clone(tmp_path / "app", "git@git.corp:Org/app.git")
    ep = episode(("Bash", "make deploy", "make: *** [deploy] Error 1"), cwd=str(repo))
    assert failed_calls(ep)[0].project == "git.corp/Org/app"  # clones are matched by it


def test_reimport_leaves_no_unmasked_row_behind(monkeypatch):
    # Two hosts read as one failure once masked, so the second call's old row must go too.
    error = "ssh: connect to host 192.0.2.10: Connection refused"
    ep = episode(
        ("Bash", "ssh root@192.0.2.10 uptime", error),
        ("Bash", "ssh root@192.0.2.11 uptime", error),
    )
    memory = Mimir(":memory:")
    try:
        with monkeypatch.context() as older_version:
            older_version.setattr(failures, "PERSONAL", [])
            assert store_failures(memory, ep, "restart 192.0.2.10") == 2
        first = failures.failure_id("s1", "c0")
        assert store_failures(memory, ep, "restart 192.0.2.10") == 1
        [exp] = memory.recent()
        assert exp.id == first
        assert exp.task == "restart <ip>"
        assert exp.action == "Bash: ssh root@<ip> uptime"
        assert exp.context["failure_reason"] == "ssh: connect to host <ip>: Connection refused"
    finally:
        memory.close()


def test_reimport_leaves_no_unmasked_row_of_a_copied_failure(monkeypatch):
    # The resumed session "s1" copied both calls from "first", whose own log is gone.
    ep = episode(
        ("Bash", "ssh root@192.0.2.10 uptime", "ssh: Connection refused"),
        ("Bash", "ssh root@192.0.2.11 uptime", "ssh: Connection refused"),
    )
    ep.turns = [replace(t, session_id="first") for t in ep.turns]
    memory = Mimir(":memory:")
    try:
        with monkeypatch.context() as older_version:
            older_version.setattr(failures, "PERSONAL", [])
            assert store_failures(memory, ep, "restart it") == 2
        store_failures(memory, ep, "restart it")
        assert [e.action for e in memory.recent()] == ["Bash: ssh root@<ip> uptime"]
    finally:
        memory.close()


def test_failures_that_read_the_same_keep_the_fix_of_either():
    error = "scp: /srv/ap: No such file or directory"
    ep = episode(
        ("Bash", "scp app root@192.0.2.10:/srv/ap", error),
        ("Bash", "scp app root@192.0.2.11:/srv/ap", error),
        ("Bash", "scp app root@192.0.2.11:/srv/app", None),
    )
    memory = Mimir(":memory:")
    try:
        assert store_failures(memory, ep, "copy it") == 1
        assert memory.recent()[0].context["fixed_by"] == "scp app root@<ip>:/srv/app"
    finally:
        memory.close()


def test_a_failed_write_loses_no_fix(monkeypatch):
    error = "scp: /srv/ap: No such file or directory"
    ep = episode(
        ("Bash", "scp app root@192.0.2.10:/srv/ap", error),
        ("Bash", "scp app root@192.0.2.11:/srv/ap", error),
        ("Bash", "scp app root@192.0.2.11:/srv/app", None),
    )
    memory = Mimir(":memory:")
    try:
        with monkeypatch.context() as older_version:
            older_version.setattr(failures, "PERSONAL", [])
            assert store_failures(memory, ep, "copy it") == 2
        with monkeypatch.context() as full_disk:
            full_disk.setattr(memory, "write", lambda exp: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                store_failures(memory, ep, "copy it")
        assert any("fixed_by" in e.context for e in memory.recent())
    finally:
        memory.close()


def test_the_same_failure_in_two_projects_is_stored_for_each():
    ep = episode(*[("Bash", "make deploy", "make: *** [deploy] Error 1")] * 2)
    ep.turns[-1].cwd = "/work/other"
    memory = Mimir(":memory:")
    try:
        store_failures(memory, ep, "deploy")
        assert {e.context["project"] for e in memory.recent()} == {"/work/app", "/work/other"}
    finally:
        memory.close()


def test_a_result_logged_twice_does_not_drop_its_own_row():
    ep = episode(("Bash", "make deploy", "make: *** [deploy] Error 1"))
    ep.turns += ep.turns[1:]
    memory = Mimir(":memory:")
    try:
        store_failures(memory, ep, "deploy")
        assert memory.count() == 1
    finally:
        memory.close()


def test_an_address_on_the_cut_is_not_stored_in_half(tmp_path):
    long = "x" * 185 + " alice@example.com"  # what is cut to 200 characters ends in the address
    call = {"type": "tool_use", "id": "c1", "name": "Bash", "input": {"command": long}}
    result = {"type": "tool_result", "tool_use_id": "c1", "is_error": True}
    result["content"] = f"Error: {long}"
    contents = [("user", f"fix {long}"), ("assistant", [call]), ("user", [result])]
    contents += [("assistant", f"I fixed {long}"), ("user", "thanks")]
    log = tmp_path / "s1.jsonl"
    log.write_text(
        "\n".join(
            json.dumps({"timestamp": f"2026-01-01T10:00:0{i}Z", "message": dict(role=r, content=c)})
            for i, (r, c) in enumerate(contents)
        )
    )
    memory = Mimir(":memory:")
    try:
        ingest_session(memory, "claude-code", "s1", read_session(log))
        episode_row, failure = sorted(memory.recent(), key=lambda e: "failure_reason" in e.context)
        for text in (episode_row.task, episode_row.action, failure.task, failure.action):
            assert "x" * 185 in text and "alice" not in text
        assert failure.context["failure_reason"] == "Error: " + "x" * 185
    finally:
        memory.close()


def test_store_failures_masks_credentials_in_the_task():
    ep = episode(("Bash", "make deploy", "make: *** [deploy] Error 1"))
    memory = Mimir(":memory:")
    try:
        store_failures(memory, ep, "deploy with TOKEN=abcdef123456 set")
        [exp] = memory.recall("deploy", outcome="failure")
        assert exp.task == "deploy with TOKEN=*** set"
    finally:
        memory.close()
