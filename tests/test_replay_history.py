"""The history replay, on two made-up sessions that hit the same failure a day apart."""

import json

from benchmarks.replay_history import replay


def session(path, day, prompt, call_id):
    def at(second):
        return f"2026-01-0{day}T10:00:0{second}Z"

    call = {
        "type": "tool_use",
        "id": call_id,
        "name": "Bash",
        "input": {"command": "ssh deploy@host ./deploy.sh"},
    }
    result = {
        "type": "tool_result",
        "tool_use_id": call_id,
        "is_error": True,
        "content": "Exit code 255\nHost key verification failed.",
    }
    usage = {"input_tokens": 10, "cache_read_input_tokens": 990, "output_tokens": 50}
    lines = [
        {"timestamp": at(0), "cwd": "/w/app", "message": {"role": "user", "content": prompt}},
        {
            "timestamp": at(1),
            "cwd": "/w/app",
            "message": {"role": "assistant", "id": f"m{day}", "content": [call], "usage": usage},
        },
        {"timestamp": at(2), "cwd": "/w/app", "message": {"role": "user", "content": [result]}},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines))


def test_replay_counts_the_repeat_and_catches_it_from_the_earlier_session(tmp_path):
    project = tmp_path / "-w-app"
    project.mkdir()
    session(project / "a.jsonl", 1, "deploy the app to staging", "t1")
    session(project / "b.jsonl", 2, "deploy the app to staging again", "t2")

    result = replay(tmp_path)

    assert result["failed_calls"] == 2
    assert result["without_mimir"]["repeated_failures"] == 1
    assert result["without_mimir"]["first_failed_in_an_earlier_session"] == 1
    assert result["without_mimir"]["tokens"] == 1050
    caught = result["with_prompt_lookup"]
    assert caught["repeats_caught"] == 1
    assert caught["tokens_saved"] == 1050


def test_replay_of_an_empty_history_is_all_zeros(tmp_path):
    result = replay(tmp_path)
    assert result["sessions"] == 0
    assert result["with_prompt_lookup"]["repeats_caught"] == 0
