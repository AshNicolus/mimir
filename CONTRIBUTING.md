# Contributing to Mimir

Bug reports, fixes and documentation corrections are welcome. For a new feature or a change to the public API, please [open an issue](https://github.com/AshNicolus/mimir/issues) first, so we can agree on it before you write the code.

## Set up

You need Python 3.10 or newer. Fork the repository on GitHub, then:

```bash
git clone https://github.com/<your-username>/mimir.git
cd mimir
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev,vector]"
pytest
```

The Postgres tests skip until you give them a database (see [Storage](#storage)).

## Before you push

```bash
ruff format .
ruff check .
pytest
```

CI runs the same checks on Linux, macOS and Windows.

### Search and recommendations

`tests/test_eval.py` fails if search or recommendation quality drops below a floor. If your change affects either one, run this before and after it, and put both results in the pull request:

```bash
python -m benchmarks.eval
```

### Storage

SQLite and Postgres must return the same results, so a change to one usually needs the same change in the other. To run the whole suite on Postgres, start the image CI uses and point the tests at it. Each test gets its own schema, which is dropped afterwards.

```bash
docker run --rm -d --name mimir-pg -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
export MIMIR_TEST_POSTGRES_DSN=postgresql://postgres:postgres@localhost:5432/postgres
export MIMIR_TEST_PGVECTOR=1    # also run the pgvector tests
pytest
```

If you change a table, add a new step to `MIGRATIONS` in both `src/mimir/storage/migrations.py` (SQLite) and `src/mimir/storage/postgres.py`. Don't edit a step that has been released: people's existing stores have already run it.

### Documentation

The [docs site](https://ashnicolus.github.io/mimir/) is built from `README.md` and `PLAYBOOK.md` in the root of the repository. Edit those, not the files in `docs/`. To preview the site (needs Python 3.11 or newer):

```bash
pip install -e ".[docs]"
zensical serve             # http://localhost:8000
zensical build --strict    # what CI runs: a broken link fails
```

The examples under "See it work" and "The idea" in the README run as tests, so their output has to match the code.

## Pull requests

- Branch from `main` and open the pull request against `main`. `staging` is only for release candidates.
- Keep each pull request to one change. If the title needs an "and", it is probably two.
- Add a test that fails without your change.
- Use a short title that says what the change does, such as "Cut the MCP server's token cost".
- If `main` has moved on, update your branch. A pull request has to be up to date to merge.

Two CI results are not a problem with your change. The Benchmark job compares speed with `main` and is only for information (on a pull request from a fork, the table is in the run summary). The macOS jobs are sometimes cancelled because GitHub has no machine free, and they don't block merging.

**Numbers.** Every number in the README or the docs must come from something a reader can run or check. Say in the pull request how you measured it.

**Private data.** Mimir stores what people did in their coding sessions. Never put real session logs, a memory store (`.db` file) or credentials in an issue, a test or a pull request. Use made-up examples.

## Reporting a bug

[Open an issue](https://github.com/AshNicolus/mimir/issues) with your Mimir version (`pip show mimir-learn`), Python version and operating system, what you ran, what you expected and what happened. A few lines that show the problem with `Mimir(":memory:")` help most.

## Releases

This part is for maintainers. `main` is where development happens, and `staging` holds the release candidate:

```
feature branch ──PR──► main ──PR──► staging ──GitHub Release──► PyPI and the MCP Registry
                                      │
                                      └─ every push publishes <version>.devN to TestPyPI
```

1. When work on a new release starts, bump `version` in `pyproject.toml` and the three versions in `server.json` (a test checks them) on `main`, so staging builds are numbered as pre-releases of that version.
2. Merge `main` into `staging` through a pull request, then try the candidate. The extra index is there because TestPyPI doesn't host Mimir's dependencies.

   ```bash
   pip install --pre --index-url https://test.pypi.org/simple/ \
       --extra-index-url https://pypi.org/simple/ mimir-learn
   ```

3. Create the GitHub Release from `staging`. Publishing it uploads the package to PyPI and updates the MCP Registry.
