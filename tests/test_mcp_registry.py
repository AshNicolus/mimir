"""server.json must stay publishable: the MCP registry rejects a version that
isn't on PyPI and a name the package README doesn't claim."""

import json
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # stdlib from 3.11

ROOT = Path(__file__).resolve().parent.parent


def test_server_json_matches_package():
    server = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert server["version"] == version
    assert [p["version"] for p in server["packages"]] == [version]
    # uvx must install the release this entry declares, not whatever is latest or cached.
    from_args = [
        a["value"] for a in server["packages"][0]["runtimeArguments"] if a.get("name") == "--from"
    ]
    assert from_args == [f"mimir-learn[mcp]=={version}"]
    assert f"<!-- mcp-name: {server['name']} -->" in (ROOT / "README.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(("name", "cap"), [("mcp", "<3"), ("sqlite-vec", "<0.2")])
def test_every_extra_keeps_the_cap(name, cap):
    """Installers take the newest version allowed, so without the cap a breaking
    release reaches every new install the day it ships."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"].values()
    named = [req for extra in extras for req in extra if req.startswith(name)]
    assert named and all(req.endswith(cap) for req in named)
