import json
from pathlib import Path

from second_brain.config import Settings
from second_brain.connector import MARKER_START, connect_ides


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        vault_dir=tmp_path / "vault",
        db_path=tmp_path / "data" / "brain.db",
        skills_dir=tmp_path / "skills",
    )


def test_connect_stdio_preserves_existing_configs_and_is_idempotent(tmp_path: Path):
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    (home / ".gemini" / "config").mkdir(parents=True)
    (home / ".config" / "opencode").mkdir(parents=True)

    # Pre-existing configs with user data
    (home / ".gemini" / "config" / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"other": {"command": "echo"}}}),
        encoding="utf-8",
    )
    (home / ".gemini" / "config" / "GEMINI.md").write_text(
        "# User Rule\nAlways respond Turkish.\n",
        encoding="utf-8",
    )
    (home / ".config" / "opencode" / "opencode.json").write_text(
        json.dumps({"model": "opencode-go/gpt-5.6-luna", "mcp": {"servers": {"pw": {}}}}),
        encoding="utf-8",
    )

    s = _settings(tmp_path)
    connect_ides(s, mode="stdio", home=home, appdata=appdata, platform="win32")
    # Run a second time to verify idempotency
    connect_ides(s, mode="stdio", home=home, appdata=appdata, platform="win32")

    ag_json = json.loads((home / ".gemini" / "config" / "mcp_config.json").read_text(encoding="utf-8"))
    assert "other" in ag_json["mcpServers"]
    assert "second-brain" in ag_json["mcpServers"]

    gemini_md = (home / ".gemini" / "config" / "GEMINI.md").read_text(encoding="utf-8")
    assert "# User Rule" in gemini_md
    assert gemini_md.count(MARKER_START) == 1

    oc_json = json.loads((home / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
    assert oc_json["model"] == "opencode-go/gpt-5.6-luna"
    assert "servers" in oc_json["mcp"]
    assert oc_json["mcp"]["second-brain"]["type"] == "local"

    vs_json = json.loads((home / ".copilot" / "mcp-config.json").read_text(encoding="utf-8"))
    assert vs_json["mcpServers"]["second-brain"]["type"] == "stdio"
    assert vs_json["mcpServers"]["second-brain"]["tools"] == ["*"]
    copilot_md = (home / ".copilot" / "copilot-instructions.md").read_text(encoding="utf-8")
    assert copilot_md.count(MARKER_START) == 1


def test_connect_http_and_dry_run(tmp_path: Path):
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    s = _settings(tmp_path)

    actions = connect_ides(
        s,
        mode="http",
        url="http://pi.local:8765/mcp",
        token="tok123",
        dry_run=True,
        home=home,
        appdata=appdata,
        platform="linux",
    )
    assert len(actions) > 0
    assert not (home / ".gemini").exists()
    assert not (home / ".config").exists()

    connect_ides(
        s,
        mode="http",
        url="http://pi.local:8765/mcp",
        token="tok123",
        dry_run=False,
        home=home,
        appdata=appdata,
        platform="linux",
    )
    vs_json = json.loads((home / ".copilot" / "mcp-config.json").read_text(encoding="utf-8"))
    assert vs_json["mcpServers"]["second-brain"]["url"] == "http://pi.local:8765/mcp"
    assert vs_json["mcpServers"]["second-brain"]["headers"]["Authorization"] == "Bearer tok123"


def test_connect_auto_detects_only_installed_ides(tmp_path: Path):
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    (home / ".copilot").mkdir(parents=True)
    s = _settings(tmp_path)

    connect_ides(s, mode="stdio", ides=("auto",), home=home, appdata=appdata, platform="linux")

    assert (home / ".copilot" / "mcp-config.json").exists()
    assert not (home / ".gemini").exists()
    assert not (home / ".config" / "opencode").exists()


def test_connect_claude_and_cursor_auto_detect_and_idempotency(tmp_path: Path):
    home = tmp_path / "home"
    appdata = tmp_path / "appdata"
    (home / ".claude").mkdir(parents=True)
    (home / ".cursor").mkdir(parents=True)
    s = _settings(tmp_path)

    connect_ides(s, mode="stdio", ides=("auto",), home=home, appdata=appdata, platform="linux")
    connect_ides(s, mode="stdio", ides=("auto",), home=home, appdata=appdata, platform="linux")

    claude_cfg = json.loads((home / ".claude.json").read_text(encoding="utf-8"))
    assert claude_cfg["mcpServers"]["second-brain"]["type"] == "stdio"
    claude_md = (home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8")
    assert claude_md.count(MARKER_START) == 1

    cursor_cfg = json.loads((home / ".cursor" / "mcp.json").read_text(encoding="utf-8"))
    assert "second-brain" in cursor_cfg["mcpServers"]
    cursor_rule = (home / ".cursor" / "rules" / "second-brain.mdc").read_text(encoding="utf-8")
    assert "alwaysApply: true" in cursor_rule
    assert "# Second Brain (Always-On Memory Rule)" in cursor_rule
