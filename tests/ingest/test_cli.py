"""CLI wiring. Every test points --db at a tmp path; never the real default,
so a test run can never touch the developer's actual Mimir store.
"""

import argparse
import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mimir import Mimir, mcp_server
from mimir.ingest import cli
from mimir.ingest.extract import CallableExtractor, OllamaExtractor
from mimir.ingest.models import Bucketed, ToolCall, Turn

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def fake_sessions():
    return {
        "session-1": [
            Turn(role="user", text="add a login page", timestamp=BASE),
            Turn(role="assistant", text="added it", timestamp=BASE + timedelta(minutes=1)),
        ]
    }


def run_args(db, **overrides):
    defaults = dict(db=db, source="claude-code", model=None, limit=None, dry_run=False)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_build_extractor_is_none_without_a_model():
    assert cli.build_extractor(None) is None


def test_build_extractor_wraps_ollama_when_named():
    extractor = cli.build_extractor("qwen2.5:1.5b")
    assert extractor is not None and extractor.model == "qwen2.5:1.5b"


def test_default_db_path_honors_the_env_var(monkeypatch):
    monkeypatch.setenv("MIMIR_DB_PATH", "/tmp/somewhere/custom.db")
    assert cli.default_db_path() == "/tmp/somewhere/custom.db"


def test_default_db_path_falls_back_when_unset(monkeypatch):
    monkeypatch.delenv("MIMIR_DB_PATH", raising=False)
    # Same store the MCP server uses, so ingested sessions show up there.
    assert cli.default_db_path() == str(mcp_server.DEFAULT_DB_PATH)


def test_run_stores_episodes_with_the_heuristic_bucketer(tmp_path, monkeypatch):
    monkeypatch.setitem(cli.READERS, "claude-code", fake_sessions)
    db = str(tmp_path / "test.db")
    cli.run(run_args(db))
    memory = Mimir(db)
    try:
        assert memory.count() == 1
    finally:
        memory.close()


def test_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(cli.READERS, "claude-code", fake_sessions)
    db = str(tmp_path / "test.db")
    cli.run(run_args(db, dry_run=True))
    printed = capsys.readouterr().out
    assert not (tmp_path / "test.db").exists()
    assert "login" in printed


def test_report_prints_the_built_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(cli.READERS, "claude-code", fake_sessions)
    db = str(tmp_path / "test.db")
    cli.run(run_args(db))
    cli.report(argparse.Namespace(db=db))
    out = capsys.readouterr().out
    assert "experiences" in out


def test_main_parses_report_subcommand(tmp_path, monkeypatch, capsys):
    memory = Mimir(str(tmp_path / "test.db"))
    memory.record("a task", "an action", outcome="success")
    memory.close()
    monkeypatch.setattr("sys.argv", ["mimir-ingest", "--db", str(tmp_path / "test.db"), "report"])
    cli.main()
    assert "experiences" in capsys.readouterr().out


def failing_sessions():
    call = ToolCall("Bash", "ssh deploy@host ./deploy.sh", id="c1")
    result = ToolCall("tool_result", "", id="c1", error="Host key verification failed.")
    return {
        "session-2": [
            Turn(role="user", text="deploy to staging", timestamp=BASE),
            Turn("assistant", "", BASE + timedelta(seconds=1), [call]),
            Turn("user", "", BASE + timedelta(seconds=2), [result], cwd="/work/app"),
        ]
    }


def test_run_also_stores_failed_calls(tmp_path, monkeypatch):
    monkeypatch.setitem(cli.READERS, "claude-code", failing_sessions)
    db = str(tmp_path / "test.db")
    cli.run(run_args(db))
    memory = Mimir(db)
    try:
        [failure] = memory.recall("deploy staging", outcome="failure")
        assert failure.action == "Bash: ssh deploy@host ./deploy.sh"
    finally:
        memory.close()


def test_run_reports_fewer_rows_after_removing_a_duplicate(tmp_path, monkeypatch, capsys):
    [turns] = failing_sessions().values()
    db = str(tmp_path / "test.db")
    for file_name in ("s1", "s2"):  # 0.3.0 took the id from the file, so a copy was a second row
        monkeypatch.setitem(cli.READERS, "claude-code", lambda name=file_name: {name: turns})
        cli.run(run_args(db))
    for turn in turns:
        turn.session_id = "s1"
    cli.run(run_args(db))
    assert "1 failed calls, 1 fewer rows" in capsys.readouterr().err


def test_dry_run_lists_failed_calls(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(cli.READERS, "claude-code", failing_sessions)
    cli.run(run_args(str(tmp_path / "test.db"), dry_run=True))
    assert "failed: Bash: ssh deploy@host ./deploy.sh -> Host key verification failed." in (
        capsys.readouterr().out
    )


def test_dry_run_prints_the_text_as_it_would_be_stored(tmp_path, monkeypatch, capsys):
    turns = [
        Turn("user", "add alice@example.com as an admin", BASE),
        Turn("assistant", "Added alice@example.com.", BASE + timedelta(minutes=1)),
    ]
    monkeypatch.setitem(cli.READERS, "claude-code", lambda: {"s1": turns})
    cli.run(run_args(str(tmp_path / "test.db"), dry_run=True))
    printed = capsys.readouterr().out
    assert "add <email> as an admin" in printed and "alice" not in printed


ANSWER = json.dumps({"response": '{"category": "fix", "task": "t", "action": "a"}'}).encode()
REPLIES = {  # model name -> status, body, bytes promised but never sent
    "good": (200, ANSWER, 0),
    "broken-json": (200, ANSWER[:-9], 0),
    "cut-short": (200, ANSWER[:-9], 9),
    "missing": (404, b'{"error": "model \'missing\' not found"}', 0),
    "not-json": (502, b"<html>", 0),
}


class FakeOllama(BaseHTTPRequestHandler):
    """Imitates Ollama's /api/generate; the model name picks how it answers."""

    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        if model == "slow":
            self.server.finished.wait(30)
            return
        status, body, unsent = REPLIES[model]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body) + unsent))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass  # it would land in the stderr these tests read


@pytest.fixture(scope="module")
def ollama_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    server.finished = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.finished.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def run_two_episodes(tmp_path, monkeypatch, capsys):
    """Runs the CLI with an extractor; returns each row's distiller, and stderr."""

    def run(extractor):
        sessions = {"s1": [Turn("user", "add a login page", BASE)]}
        sessions["s2"] = [Turn("user", "fix the export", BASE)]
        monkeypatch.setitem(cli.READERS, "claude-code", lambda: sessions)
        monkeypatch.setattr(cli, "build_extractor", lambda model: extractor)
        db = str(tmp_path / "test.db")
        cli.run(run_args(db, model=extractor.model))
        memory = Mimir(db)
        try:
            return [e.context["distiller"] for e in memory.recent()], capsys.readouterr().err
        finally:
            memory.close()

    return run


def test_run_credits_the_model_that_answered(ollama_url, run_two_episodes):
    distillers, err = run_two_episodes(OllamaExtractor("good", host=ollama_url))
    assert distillers == ["ollama", "ollama"]
    assert "fell back" not in err


@pytest.mark.parametrize(
    ("model", "why"),
    [
        ("broken-json", "unusable reply"),
        ("cut-short", "unusable reply"),
        ("slow", "no reply within 0.1s"),
        ("missing", "Ollama answered 404: model 'missing' not found"),
        ("not-json", "Ollama answered 502: Bad Gateway"),
    ],
)
def test_run_says_how_many_episodes_fell_back_and_why(ollama_url, run_two_episodes, model, why):
    timeout = 0.1 if model == "slow" else 30.0
    distillers, err = run_two_episodes(OllamaExtractor(model, host=ollama_url, timeout=timeout))
    assert distillers == ["heuristic", "heuristic"]
    assert err.endswith(f"\n2 of 2 episodes fell back to the heuristic: {why} (2)\n")


@pytest.mark.parametrize("error", [ConnectionRefusedError, TimeoutError])
def test_run_tries_an_unreachable_ollama_once(run_two_episodes, monkeypatch, error):
    tries = []

    def connect(address, *args, **kwargs):
        tries.append(address)
        raise error

    monkeypatch.setattr("socket.create_connection", connect)
    distillers, err = run_two_episodes(OllamaExtractor("any"))
    assert tries == [("localhost", 11434)]
    assert distillers == ["heuristic", "heuristic"]
    assert "2 of 2 episodes fell back" in err
    assert "could not reach Ollama at http://localhost:11434 (2)" in err


def test_a_row_is_credited_to_the_extractor_only_when_it_answered(memory):
    answers = iter([Bucketed(category="fix", task="the export", action="a"), None])
    extractor = CallableExtractor(lambda episode: next(answers), name="mine")
    for text in ("fix the export", "add a login page"):
        cli.ingest_session(memory, "claude-code", "s1", [Turn("user", text, BASE)], extractor)
    credited = {e.task: e.context["distiller"] for e in memory.recent()}
    assert credited == {"the export": "mine", "add a login page": "heuristic"}
