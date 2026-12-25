# Mimir

[![PyPI](https://img.shields.io/pypi/v/mimir-learn.svg)](https://pypi.org/project/mimir-learn/)
[![Python](https://img.shields.io/pypi/pyversions/mimir-learn.svg)](https://pypi.org/project/mimir-learn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/AshNicolus/mimir/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-ashnicolus.github.io%2Fmimir-blue.svg)](https://ashnicolus.github.io/mimir/)

**Experience-driven memory for autonomous agents.** Mimir helps agents learn from their past successes and failures instead of starting from scratch on every task.

> Named after Mímir, the keeper of wisdom in Norse mythology.

**Documentation:** [ashnicolus.github.io/mimir](https://ashnicolus.github.io/mimir/)

<!-- mcp-name: io.github.AshNicolus/mimir -->

## See it work

`pip install mimir-learn`, then paste this into Python:

```python
from mimir import Mimir

with Mimir(":memory:") as memory:  # throwaway store; Mimir() saves to ./mimir.db
    # Past tickets: one fix keeps working...
    for task in ["Login is slow at peak", "Login times out under load", "Slow login after deploy"]:
        memory.record(task=task, action="Cache session lookups in Redis", outcome="success", score=0.9)

    # ...and the obvious fix keeps failing.
    for task in ["Login is slow at peak", "Login times out under load", "Slow login on Mondays"]:
        memory.record_failure(task=task, action="Raise the DB connection pool size",
                              reason="Latency unchanged; the bottleneck was session lookups")

    # A new ticket arrives:
    print(memory.recommend("login is slow again"))
```

```text
Recommended strategy: 'Cache session lookups in Redis'
  confidence: 0.56
  based on 3 experiences (3 success / 0 failure)
```

The pool-size change never comes back, because it has only ever failed. And 3 out
of 3 gives a confidence of 0.56, not 1.0: three tries is not much evidence, and
the number rises as more tickets confirm the fix.

**Use Claude Code or Cursor?** Your past sessions can seed the memory:

```bash
mimir-ingest run --dry-run   # show what Mimir would store from your history; writes nothing
```

For Cursor:

```bash
mimir-ingest run --source cursor --dry-run
```


---

## The problem

Today's agents have memory, but they don't really *learn*.

Most frameworks store one of two things:

- **Conversation history** (LangGraph memory, buffer memory)
- **Documents** (RAG over vector embeddings, or hand-written files like AGENTS.md and CLAUDE.md)

Both let an agent **remember information**. Neither lets it **remember experience**.

```
Task:     Fix authentication latency
Action:   Added Redis cache
Outcome:  Success
```

A month later, unless someone wrote it into a notes file, the agent has no record that this strategy worked, so it works the same class of problem out again.

## Why you need Mimir

If you run agents on real work, you may have seen these symptoms:

- **The agent solves the same problem again.** It fixed a flaky deploy last week, and this week it works out the same fix again from scratch.
- **It repeats mistakes across sessions.** An approach that failed in an earlier session gets tried again, because nothing recorded that it failed.
- **Its knowledge lives in a hand-written file.** AGENTS.md and system prompts capture what you *told* it, not what it *learned*, and someone has to keep them current by hand.
- **You can't answer "how often does this actually work?"** There is no track record behind the agent's choices, so there is nothing to trust, tune, or audit.

Mimir addresses this by giving the agent a track record. Every task it attempts becomes a data point: what was tried, and whether it worked. Then, on the next task:

- `recall()` surfaces the most relevant past attempts, successes and failures both, so the agent starts from evidence instead of from zero.
- `recommend()` returns the single best-supported action with an honest confidence, a conservative success rate you can threshold on. Reuse the strategy when confidence is high, explore when it is low, and never repeat an action that has only ever failed.
- Stale knowledge can fade. Supersede an experience explicitly, or set a half-life and let old evidence lose weight on its own as the world drifts.

The aim is an agent that wastes fewer attempts on the task families it sees often, with a memory you can inspect: every recommendation cites the experiences behind it. In the bundled eval's scripted environment (`python -m benchmarks.eval`), recurring tasks take 1.5 attempts to succeed with `recommend()` against 2.25 without memory. That is a proxy on four made-up task families, not a token or dollar figure: whether real work saves anything depends on how often your tasks recur, what an attempt costs, and whether the agent consults the memory before acting.

And it costs almost nothing to adopt: one `pip install`, a local SQLite file, no server, no LLM in the loop, and two calls (`record` after acting, `recall`/`recommend` before) wired into the agent loop you already have. If you already use Claude Code or Cursor, memory doesn't have to start empty: the bundled `mimir-ingest` command backfills it from the session history those tools keep (Claude Code keeps 30 days by default).

## The idea

Mimir stores **experiences**, not documents:

```
Task  →  Action  →  Outcome  →  Score  →  Context  →  Time
```

Three calls cover it: `record` after a task, then `recall` and `recommend` before
the next one.

```python
from mimir import Mimir

memory = Mimir()  # SQLite file mimir.db in the current directory

# After a task: what was done and how it went
memory.record(
    task="Fix authentication timeout",
    action="Implemented Redis caching",
    outcome="success",
    score=0.95,
)

# Before the next one: relevant past attempts, failures included
past = memory.recall("authentication latency")

# ...and the action with the best track record
rec = memory.recommend("login timeout")
rec.recommended_action  # "Implemented Redis caching"
rec.confidence          # 0.23 after one success; rises as successes add up
```

## How it differs from AGENTS.md / CLAUDE.md

AGENTS.md holds the rules someone wrote. Mimir holds what your agents tried and
whether it worked.

| | AGENTS.md / CLAUDE.md | Mimir |
|---|---|---|
| Holds | Rules and conventions | Every attempt: task, action, outcome |
| Kept current by | Hand edits | Each recorded outcome; replace stale entries with `supersede()`, or set `half_life_days` to let old evidence fade |
| Failures | Only if someone writes them down | Recorded with the reason; an action that has only ever failed is never recommended |
| Context use | The whole file, every session, growing with each rule | What each call returns (one recommendation, or 3 past attempts by default), plus the MCP tool list: under 600 tokens per session from 0.3.1, about 1,000 in 0.3.0 |
| Team state | One repo's notes, as of the last edit | One shared store (SQLite on one machine, Postgres across many): what has been tried, what worked, what is a dead end |
| Trust | Whatever the file says | A confidence computed from the recorded outcomes, citing the experiences behind it |

Use both: AGENTS.md for what doesn't change ("use FastAPI"), Mimir for what the
evidence decides ("the Redis fix works here; the pool-size bump doesn't").

## Design principles

Mimir is built as a **modular monolith Python library**, not a microservice swarm or managed cloud product. The library is the product.

- **No LLM and no web server required for v1.** Storage, retrieval, and ranking come first. Reflection sits behind an interface, so an LLM can be plugged in but is never required.
- **Pluggable seams.** Storage and embeddings are interfaces, and every new experience is stored through one method, so scaling up (SQLite → Postgres → async reflection → Redis cache) is meant to be a swap, not a rewrite.
- **Derived knowledge is rebuildable.** Reflections are computed from raw experiences and can always be regenerated; so will strategies, planned for 0.4.0.
- **Failures are first-class.** Learning from what *didn't* work is treated as importantly as what did.

## Architecture

```
  your agent (library calls)   MCP clients (mimir-mcp)   session logs (mimir-ingest)
               │                         │                          │
               ▼                         ▼                          ▼
┌────────────────────────────────────────────────────────────┐
│  Public API   Mimir()  .record() .recall() .recommend()    │
├────────────────────────────────────────────────────────────┤
│  Write chokepoint   ──►  [validation]                      │   single write path
├──────────────┬───────────────┬─────────────────────────────┤
│  Episodic    │  Reflection   │  Recommendation             │
│  Engine      │  Engine       │  Engine                     │
│  (record/    │  (reflect)    │  (recommend / rank /        │
│   recall)    │               │   confidence)               │
├──────────────┴───────────────┴─────────────────────────────┤
│  Retrieval layer        (keyword + optional vector hybrid) │
├────────────────────────────────────────────────────────────┤
│  Storage interface      SQLite (v1) · Postgres (v2) · …    │   pluggable
├────────────────────────────────────────────────────────────┤
│  Embedding provider     none (default) · your own class    │   pluggable
└────────────────────────────────────────────────────────────┘
```

### Data model

```
Experience
  id, task, action, outcome (success|failure|partial),
  score (0..1), context (json), embedding (nullable),
  created_at, superseded_by (nullable)

Strategy   (derived)  problem_pattern, recommended_action, confidence,
                      success_count, failure_count, source_experience_ids
                      (planned for 0.4.0, not built yet)
Reflection (derived)  id, summary, pattern, supporting_experience_ids, created_at
```

## Installation

```bash
pip install mimir-learn
```

The distribution is named `mimir-learn` on PyPI, but you import it as `mimir`:

```python
from mimir import Mimir
```

That one install is the whole toolkit, all sharing one store:

| You get | What it is | Needs |
|---|---|---|
| `mimir` | The Python library: `record`, `recall`, `recommend`, `reflect` | nothing extra |
| `mimir-ingest` | CLI that backfills memory from Claude Code and Cursor session logs | nothing extra |
| `mimir-mcp` | MCP server, so Claude Code, Codex, and Cursor share one memory | the `mcp` extra |

Optional extras (keyword recall and recommendations work without any of them):

```bash
pip install "mimir-learn[embeddings]"  # sentence-transformers, to write a local embedder
pip install "mimir-learn[vector]"      # sqlite-vec ANN index for fast vector search
pip install "mimir-learn[mcp]"         # MCP server for Claude Code, Codex, and friends
pip install "mimir-learn[postgres]"    # Postgres backend for many agents writing at once
pip install "mimir-learn[all]"         # all of the above
```

To work on Mimir itself, see [CONTRIBUTING.md](https://github.com/AshNicolus/mimir/blob/main/CONTRIBUTING.md): setup, tests, the docs site and how to try a release candidate.

**Requirements:** Python 3.10 or newer, tested in CI on 3.10 through 3.14 on Linux, and on 3.10 and 3.14 on macOS and Windows. Supporting the older end matters for agents, which run on whatever Python their host ships, and Ubuntu 22.04 LTS, still widely deployed, ships 3.10. There are no required external services: storage is a local SQLite file, and semantic search is an optional extra.

## Quick start

```python
from mimir import Mimir

memory = Mimir(db_path="mimir.db")

memory.record(
    task="Fix login latency",
    action="Added Redis cache in front of session lookups",
    outcome="success",
    score=0.9,
    context={"service": "auth", "language": "python"},
)

memory.record_failure(
    task="Throttle abusive clients",
    action="Added a fixed-window rate limiter",
    reason="WebSocket traffic wasn't handled; limiter only saw HTTP",
)

for exp in memory.recall("login is slow", k=5):
    print(exp.action, exp.outcome.value, exp.score)

print(memory.recommend("login times out under load"))
```

## Give your coding agent a memory (MCP)

Claude Code, Codex, and Cursor keep no structured record of what they tried in
earlier sessions and whether it worked. Mimir ships an
[MCP](https://modelcontextprotocol.io) server, so any MCP client can record what
it tried and consult that track record later, with no code changes on your side.
Three steps.

[![Mimir MCP server](https://mcprush.com/badge/ashnicolus-mimir-mcp/card.svg)](https://mcprush.com/to/ashnicolus-mimir-mcp?ref=badge)

### 1. Install

```bash
pip install "mimir-learn[mcp]"
```

The `mimir-mcp` command, which serves Mimir over stdio, needs this extra to run
(`mimir-ingest` needs nothing extra). Your MCP client has
to be able to find that command, so if you installed into a project virtualenv,
either use its absolute path in the config below or install it globally instead:

```bash
uv tool install "mimir-learn[mcp]"    # or: pipx install "mimir-learn[mcp]"
```

### 2. Connect your agent

**Claude Code** (the CLI does it for you; `--scope user` makes it available in
every project rather than just this one):

```bash
claude mcp add --scope user mimir -- mimir-mcp
claude mcp list                       # confirm it connects
```

**Codex**, in `~/.codex/config.toml`:

```toml
[mcp_servers.mimir]
command = "mimir-mcp"
```

**Cursor**, in `~/.cursor/mcp.json` for every project, or `.cursor/mcp.json` for
one. **Claude Desktop** uses the same shape in
`claude_desktop_config.json`, as do most other clients:

```json
{
  "mcpServers": {
    "mimir": {
      "command": "mimir-mcp"
    }
  }
}
```

To keep separate stores per project, or to share one store across machines through
Postgres (see below), set the path explicitly:

```json
{
  "mcpServers": {
    "mimir": {
      "command": "mimir-mcp",
      "env": { "MIMIR_DB_PATH": "/Users/you/.mimir/memory.db" }
    }
  }
}
```

### 3. Tell the agent to use it

Connecting only makes the tools available; the agent still needs to know when to
reach for them. Put something like this in your `CLAUDE.md`, `AGENTS.md`, or
Cursor rules:

> When a command fails, call `recall_experiences` with that command, in the same
> step as your next command. When a fix took several tries to find, save it with
> `record_experience` once it works. Don't record routine work.

On every step the model reads the whole conversation again, usually from a cheaper
cache. A lookup that shares a step with other work adds only its own few hundred
tokens; a call on its own costs one more read of everything. That is also why this
doesn't ask for a record after every task. If you run
[`mimir-ingest`](#backfill-memory-from-past-sessions), leave the recording out: it
stores your tasks and failed commands from the session logs without using a step.

### What the agent gets

| Tool | What it does |
|---|---|
| `recommend_action` | The action with the best track record, plus a confidence you can threshold on |
| `recall_experiences` | Relevant past attempts, one line each, filterable to just the failures |
| `record_experience` | Store what was tried and how it turned out |
| `record_failure` | Store a dead end with the reason, so it is not repeated |

Answers are short text, because the agent pays for every token it reads. The full
records, with ids, scores, and all their context, are in the Python API.

The read-only tools are annotated as such, so clients that honor MCP tool
annotations can prompt you only for writes.

### One memory, many tools

Memory lives in `~/.mimir/memory.db` unless `MIMIR_DB_PATH` says otherwise. Point
several clients at the same path and they genuinely share it: the store is SQLite
in WAL mode, whose locking is per-process rather than per-thread, so concurrent
readers and serialized writers work across separate client processes. What Claude
Code learns in the morning, Codex has in the afternoon.

If a client reports the server failing to start, it is almost always that
`mimir-mcp` is not on the PATH that client inherits. Run `which mimir-mcp`
(`where` on Windows) and paste the absolute path into `command`.

To serve a store with embeddings, a half-life, or a custom backend, build the
server in your own process; the
[Playbook](PLAYBOOK.md#sharing-memory-with-claude-code-codex-and-other-mcp-clients)
shows how.

## Backfill memory from past sessions

An MCP-connected agent only learns from sessions after you connect it. Claude Code
and Cursor have kept a raw history of every session before that, in their own
undocumented formats. `mimir-ingest` reads that history and stores each piece of
work as an experience, so `recall` and `recommend` start with evidence on day
one instead of an empty store.

```bash
mimir-ingest run --dry-run               # print what would be stored; writes nothing
mimir-ingest run                         # ingest Claude Code history, no model needed
mimir-ingest run --source cursor         # or Cursor's
mimir-ingest run --model qwen2.5:1.5b    # classify with a local Ollama model instead
mimir-ingest report                      # counts per category and failed calls
```

It writes to the same store as `mimir-mcp` (`~/.mimir/memory.db`, or
`MIMIR_DB_PATH`; override with `mimir-ingest --db PATH run`), so a connected agent
sees the backfilled work immediately. Re-running is safe: each episode's id comes
from its transcript, so an unchanged episode is updated in place, not duplicated.
An episode that has grown since the last run (a session still in progress) gets a
new id, so it is stored as a new row next to the earlier copy.

| `--source` | Reads | Notes |
|---|---|---|
| `claude-code` (default) | `~/.claude/projects/*/*.jsonl` | one file per session; sub-agent branches are skipped |
| `cursor` | Cursor's `state.vscdb` in `globalStorage` (macOS, Linux, Windows paths handled) | opened read-only; only some messages carry a timestamp, so untimed ones inherit the previous one's |

**How a session becomes experiences.** Each session is split into episodes at
30-minute gaps, since one session often spans unrelated tasks. Each episode is
classified as `feature`, `fix`, `refactor`, or `other`, then stored through
`record_conversation()`, so it gets the same dedupe and provenance as any other
distilled transcript. Without `--model`, a keyword heuristic classifies. The task
is the first message in which the user names some work: text the tool injected
(reminders, notifications), pasted blocks, and replies like "yeah go ahead" are
passed over, and an episode that only carries on takes the previous one's task.
The action names any pull requests and commits that went through, by title and
subject line (Claude Code logs only), then says what the assistant said it did,
cut to 200 characters in all.
With `--model`, a local Ollama model writes a short task and action. If it errors,
times out, or replies with something unusable, that episode falls back to the
heuristic, so one bad reply never stalls a run. If Ollama can't be reached, the
rest of the run falls back too. The run ends by saying how many episodes fell
back and why, and a row's `distiller` is `ollama` only if the model classified it.

**Outcomes are inferred, not observed.** Mimir reads the log and never reruns
anything. The last signal in the episode decides: a test run that passed or failed,
a `git push` or `gh pr merge` that went through, or the user's reaction ("works
now" vs "still broken"). Test and push results come from Claude Code logs only.
Episodes with no signal, often most of them, are stored as `partial`. Treat these rows as weaker evidence than a live `record()`
call. Their context (`agent`, `session_id`, `category`, and `distiller`) lets you
keep them apart:

```python
memory.recall("flaky deploy", context={"agent": "claude-code"})  # only ingested Claude Code work
```

**Failed commands become failures.** An episode's summary says what the agent
ended up doing, not which commands broke on the way. So each tool call whose
result reported an error is also stored as its own `failure` row: the command as
the action, the error line as `failure_reason`, and the repo as `project`. The
repo is named by its git remote (`github.com/your-org/your-repo`), read from
`.git/config` with any credentials dropped, so every teammate's clone and every
subfolder gets the same tag on a shared store. Outside a clone, `project` is the
folder path. Skipped: non-zero exits that print no error (a `grep` with no
match), and the file tools' in-session errors ("file has not been read yet").
When the very next command is clearly the failed one corrected (it is similar,
reports no error, and dropped a word the error named), its preview is kept as
`fixed_by`. When that isn't clear, no fix is stored, and most failures have none.
The same failure twice in one episode is stored once per project. Re-running replaces these rows instead of copying them: each id comes from the
session and the call. Claude Code only for now; the Cursor reader doesn't read
tool errors.

```python
memory.recall("deploy to staging", outcome="failure", context={"project": "github.com/your-org/your-repo"})
```

**Privacy.** Nothing is sent anywhere except the store you point it at. Tool inputs and outputs are cut to 200-character
previews at read time, so full file contents and command output are never stored.
A failed command keeps its preview and one error line, and a commit or pull
request keeps its subject line or title. Before anything is
written, common credential shapes (bearer tokens, `password=` or `*_KEY=` values,
passwords in URLs, well-known key prefixes) are masked in the task, the action,
the failed command, its error line and its fix. The masking is best effort: a credential in a shape it
doesn't know is stored as written, so treat a shared store as you would shell history. `--model` only calls the Ollama server on
localhost; pick a model that runs locally.

Email addresses become `<email>`, IP addresses `<ip>`, internal hostnames `<host>`,
and your home folder `~`, in the same fields. Internal means a private suffix such as
`.internal`, `.local`, or `.corp`, or the machine name in a shell prompt or a path
like `me@web-1:/srv`. This is best effort too: a company hostname on a public domain
is stored as written, and so is your login name outside the home folder's path. The
`project` tag is not masked, because teammates' clones are matched by it; outside a
clone it is the full folder path. `--dry-run` shows the text as it would be stored.

Importing again also masks the rows an earlier version stored, except where the
session log is gone or the episode has grown since. The file itself can still hold
the replaced text, so clean it before you hand it to someone (with your own path if
you use `MIMIR_DB_PATH` or `--db`). `0|0|0` means it is done. If the first number is
`1`, the store was in use, so run it again:

```bash
sqlite3 ~/.mimir/memory.db "INSERT INTO experiences_fts(experiences_fts) VALUES('optimize'); VACUUM; PRAGMA wal_checkpoint(TRUNCATE);"
```

`--limit N` caps how many sessions a run processes, which is handy for a first
trial. Codex support is planned for 0.3.1, once its log format is confirmed
against real samples.

**Measure it on your own history.** `benchmarks/replay_history.py` (in the repo,
not the package) replays your Claude Code sessions in timestamp order. It reports
how often the agent repeated a failure it had already hit in an earlier episode,
and what those steps cost in tokens processed, from the usage Claude Code logs
(most are cache reads, billed at a fraction of the input price). It also
measures one candidate way of using the recorded failures, showing the top
matches for each prompt, where Mimir only knows what had been recorded before
that moment. It prints counts only and never touches your store.

```bash
git clone https://github.com/AshNicolus/mimir && cd mimir && pip install -e .
python -m benchmarks.replay_history
```

## Recommendations

`recommend()` aggregates past experiences for a task and returns the best action.
Its `confidence` is the lower bound of a Beta posterior on the action's success
rate from its raw counts (a Jeffreys prior keeps small samples honest), so it
reads as a success rate: a 9/10 action beats a lucky 1/1, and the number means the
same whatever the query. Relevance and recency steer only which action wins, not
the confidence: with weighting on (the default), an action proven on closely
matching tasks outranks an equally confident one proven on loosely related ones.
Turn weighting off to rank on track record alone:

```python
memory.recommend("login times out under load", weight_by_relevance=False)
```

Pass `explore=True` to draw the winner by Thompson sampling instead of always
exploiting: promising but less-proven actions win a share of calls, which is how
an agent that records its outcomes discovers better strategies over time. Actions
that have only ever failed are still never recommended.

By default actions are grouped by normalized text, so "Added Redis cache" and
"use redis caching" count as separate strategies. Plug in a clusterer to merge
equivalent phrasings and pool their evidence:

```python
from mimir import Mimir, EmbeddingClusterer

memory = Mimir(clusterer=EmbeddingClusterer(my_embedder))
```

`ExactClusterer` is the default and needs no embeddings. Any other strategy can
implement `ActionClusterer`.

## Hybrid recall and the vector index

Configure an embedder and recall becomes hybrid: keyword (SQLite FTS5) and vector
candidates are fused with reciprocal-rank fusion, so an experience can be found by
meaning even when it shares no words with the query. Install the `vector` extra to
back vector search with a [sqlite-vec](https://github.com/asg017/sqlite-vec) ANN
index; without it, recall falls back to an exact Python cosine scan
(numpy-accelerated when numpy is installed). Results are usually the same, but the
index filters after fetching the nearest rows, so a selective filter can return fewer.

Query embeddings are cached in a small per-instance LRU, so an agent retrying the
same query doesn't pay to re-embed it. Tune it with `Mimir(query_cache_size=...)`,
or pass `0` to disable.

## Superseding stale experiences

Knowledge goes stale. Mark an old experience as replaced, and it drops out of
recall and recommendation by default while staying retrievable by id:

```python
# record a replacement and link it in one call
new = memory.record("auth is slow", "add a read cache", supersedes=old_id)

# or link two experiences that already exist
memory.supersede(old_id, new.id)
```

Pass `include_superseded=True` to `recall()` or `recommend()` to see superseded
rows anyway, which is useful for studying concept drift and decay.

## Time decay

Superseding is manual. For gradual staleness, set a half-life so `recommend()`
discounts older evidence: an experience's weight halves every `half_life_days`,
so a recent result outweighs an equally successful but older one. Off by default,
which keeps all evidence equal.

```python
memory = Mimir(half_life_days=30)  # evidence from 30 days ago counts for half
```

The same half-life also reweights `recall()`: a fresh experience outranks an
equally relevant but staler one. Reported counts stay exact; decay only affects
ranking.

## Postgres for many agents at once

SQLite serializes writes, which is plenty for one machine. When a team or a fleet
of agents on several machines should share one memory, point Mimir at Postgres:

```bash
pip install "mimir-learn[postgres]"
```

```python
memory = Mimir("postgresql://mimir:secret@db.internal:5432/agents")
```

Any `postgresql://` URL works wherever a database path does, so the MCP server and
`mimir-ingest` switch over with no code at all:

```bash
export MIMIR_DB_PATH="postgresql://mimir:secret@db.internal:5432/agents"
mimir-mcp                  # every connected client now shares the Postgres store
mimir-ingest run           # backfills into it too
```

- **Same answers as SQLite.** Keyword relevance is BM25 with SQLite FTS5's
  parameters, computed in SQL. The quality eval scores identically on both
  backends, and the whole test suite runs against Postgres in CI. The exception
  is words with non-ASCII letters (like "café"), which the two backends tokenize
  differently.
- **Concurrent writers.** Writes from many processes and machines land without
  serializing on one file. Re-recording the same experience from two writers
  at once leaves one row.
- **Separate stores in one database.** `PostgresStorage(url, schema="team_a")`
  keeps each store in its own schema, created on first use. Schema upgrades take
  an advisory lock, so many agents can start at once.
- **Passwords stay out of sight.** `memory.storage.db_path`, which says where the
  store lives, masks the password.

**Vector recall uses pgvector when the server has it.** With an embedder
configured, Mimir installs the `vector` extension if it can, then builds an HNSW
index on the first embedding it stores. Nearest-neighbour search then runs in
Postgres instead of loading every vector into Python. Managed Postgres services
usually offer pgvector; on your own server, install it first.

- **Existing stores are covered.** The index is built over the embeddings already
  stored, including rows written before the index existed, with no backfill.
- **Big stores aren't blocked at startup.** If a store already holds more than
  10,000 embedded rows, Mimir warns with the `CREATE INDEX CONCURRENTLY`
  statement to run once by hand, and keeps the scan until then.
- **Results are approximate.** HNSW can occasionally miss a slightly closer match.
  When a filtered search comes back with fewer results than asked for, Mimir
  re-runs it as an exact scan.
- **No index, same answers.** Without pgvector (or for embeddings of a different
  dimension, or more than 2,000 dimensions), vector recall is an exact scan in
  Python, the same fallback SQLite uses without sqlite-vec.

## Roadmap

### Next releases

| Release | Planned |
|---|---|
| **0.3.1** | Codex session backfill in `mimir-ingest`, alongside Claude Code and Cursor. An MCP server that costs the agent fewer tokens |
| **0.4.0** | Strategy extraction (phase 4): turn experiences into reusable strategies with confidence. Reflections feed back into `recall()` and `recommend()` |
| **Later** | Async worker for the batch reflection engine, and a Redis cache for hot experiences (scaling path steps 3 and 4) |

### Built so far

| Phase | Goal | Status |
|---|---|---|
| **1: Episodic memory** | `record()` / `recall()`, outcome tracking, SQLite backend | ✅ Done |
| **2: Failure memory** | `record_failure()`, failures queried separately | ✅ Done |
| **3: Reflection engine** | `reflect()`: synthesize patterns across experiences (pluggable, LLM optional) | ✅ Stored as reflections; feeding them into ranking is planned for 0.4.0 |
| **4: Strategy extraction** | Turn experiences into reusable strategies with confidence | Planned for 0.4.0 |
| **5: Recommendation engine** | `recommend()`: rank strategies for a new task | ✅ Beta-posterior confidence over relevance/recency-weighted evidence, pluggable action clustering (non-LLM) |
| **6: Shared org memory** | Multiple agents learn from a shared store | ✅ MCP server over a shared SQLite file, or a Postgres backend for writers on many machines |
| **Session backfill** | `mimir-ingest`: turn existing coding-agent session logs into experiences | ✅ Claude Code and Cursor; Codex planned for 0.3.1 |
| **Failure memory from history** | `mimir-ingest` stores failed Claude Code tool calls (those whose output reports an error) as failures, tagged with the repo | ✅ Done |
| **History replay** | `benchmarks/replay_history.py`: count repeated failures on your own Claude Code history | ✅ Done |
| **Hybrid retrieval** | Keyword + vector recall, optional sqlite-vec ANN index | ✅ Done |
| **Reliability** | Versioned schema with a migration runner; staleness via `superseded_by` and time decay | ✅ Done |
| **Quality eval** | Labeled recall@k / MRR / recommendation-accuracy / decay / attempts-proxy gate in CI | ✅ Done |
| **Concurrency** | Per-thread connections under WAL, so reads don't block each other; writes serialized | ✅ Done |
| **Runtime support** | Run on the Python versions agent hosts actually ship, across Linux, macOS, and Windows | ✅ Python 3.10 and newer |

## Scaling path

Mimir starts as a single SQLite file and grows by swapping seams, no rewrites:

1. **v1**: SQLite, in-process; WAL with per-thread connections, so reads don't block each other while writes serialize. How far read throughput grows with threads depends on the SQLite build; see the Playbook.
2. **v2**: Postgres backend for concurrent multi-agent writes, with a pgvector HNSW index for vector recall. ✅ Done.
3. **v3**: extract the (slow, batch) reflection engine into an async worker.
4. **v4**: Redis cache for hot/recent experiences on the read path.

## Status

Beta, and **published on PyPI** as [`mimir-learn`](https://pypi.org/project/mimir-learn/) (the badge above shows the current release).

What works today, with no LLM anywhere in the read or write path:

- **Episodic and failure memory**, complete and tested.
- **Recommendations** ranked by a Beta-posterior confidence over relevance and recency weighted evidence, with pluggable action clustering, plus an opt-in Thompson-sampling explore mode.
- **Hybrid recall**, keyword and vector fused, with an optional sqlite-vec index and a query-embedding cache.
- **Staleness handling** through explicit superseding and optional time decay.
- **An MCP server**, so Claude Code, Codex, and Cursor can share one memory without any code.
- **A Postgres backend**, for many agents on many machines writing to one store at once, ranking with SQLite's BM25 parameters, with a pgvector index for vector recall.
- **Conversation distillation** behind a pluggable seam, for turning a finished transcript into an experience.
- **Session backfill**, `mimir-ingest`, so memory starts from your existing Claude Code and Cursor history instead of empty.
- **Reflection**, `reflect()`, synthesizing a pattern across a set of experiences behind the same kind of pluggable seam. Stored as a `Reflection`, and rebuildable rather than authoritative; feeding it back into `recall()` and `recommend()` is planned for 0.4.0.
- **Reliability**: versioned schema with a migration runner, concurrent reads under WAL, and a recall@k / recommendation-accuracy gate in CI.

Not built yet: materialized strategy rows, planned for 0.4.0 (see the Roadmap above). See the [Playbook](PLAYBOOK.md) for a basic-to-advanced guide, or run the whole loop yourself in the [demo notebook](https://github.com/AshNicolus/mimir/blob/main/examples/mimir_demo.ipynb). APIs may still change before `1.0`. Feedback and ideas welcome.

## Sponsor

Mimir is free and MIT licensed. If you find it useful, you can [sponsor its development](https://github.com/sponsors/AshNicolus).

## License

MIT
