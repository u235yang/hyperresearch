"""CLI coverage for --platform codex and --platform both."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hyperresearch.cli import app
from hyperresearch.core.vault import Vault

runner = CliRunner()


@pytest.fixture(autouse=True)
def _skip_browser_setup(monkeypatch):
    """Codex installer coverage does not need to install a browser binary."""
    monkeypatch.setattr(
        "hyperresearch.cli.install._setup_crawl4ai",
        lambda _vault: "not_installed",
    )


def test_install_default_remains_claude_only(tmp_path):
    root = tmp_path / "default-project"
    result = runner.invoke(app, ["install", str(root), "--json"])

    assert result.exit_code == 0, result.stdout
    data = json.loads(result.stdout)["data"]
    assert data["platform"] == "claude"
    assert (root / "CLAUDE.md").exists()
    assert (root / ".claude" / "skills" / "hyperresearch" / "SKILL.md").exists()
    assert not (root / "AGENTS.md").exists()
    assert not (root / ".agents").exists()


def test_steps_only_default_preserves_string_json_shape(tmp_vault):
    result = runner.invoke(
        app,
        ["install", str(tmp_vault.root), "--steps-only", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    value = json.loads(result.stdout)["data"]["steps_installed"]
    assert value is None or isinstance(value, str)


def test_steps_only_codex_installs_only_codex_steps(tmp_path):
    root = tmp_path / "steps-only"
    result = runner.invoke(
        app,
        [
            "install",
            str(root),
            "--steps-only",
            "--platform",
            "codex",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert (root / ".agents" / "skills" / "hyperresearch-1-decompose" / "SKILL.md").exists()
    assert not (root / ".agents" / "skills" / "hyperresearch" / "SKILL.md").exists()
    assert not (root / ".claude").exists()
    assert not (root / ".hyperresearch").exists()


def test_global_codex_installs_router_without_project_state(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    result = runner.invoke(
        app,
        ["install", "--global", "--platform", "codex", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    assert (tmp_path / ".agents" / "skills" / "hyperresearch" / "SKILL.md").exists()
    assert (tmp_path / ".codex" / "agents" / "hyperresearch_fetcher.toml").exists()
    assert not (tmp_path / ".codex" / "hooks.json").exists()
    assert not (tmp_path / ".agents" / "skills" / "hyperresearch-1-decompose" / "SKILL.md").exists()
    assert not (tmp_path / ".hyperresearch").exists()
    assert not (tmp_path / "AGENTS.md").exists()


def test_install_codex_platform(tmp_path):
    root = tmp_path / "codex-project"
    result = runner.invoke(
        app,
        ["install", str(root), "--platform", "codex", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    assert (root / "AGENTS.md").exists()
    assert not (root / "CLAUDE.md").exists()
    assert (root / ".agents" / "skills" / "hyperresearch" / "SKILL.md").exists()
    assert (root / ".codex" / "agents" / "hyperresearch_fetcher.toml").exists()
    assert (root / ".codex" / "hooks.json").exists()
    assert not (root / ".claude").exists()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_install_nested_target_creates_target_local_complete_vault(tmp_path):
    parent = tmp_path / "parent"
    parent_result = runner.invoke(
        app,
        ["install", str(parent), "--platform", "codex", "--skip-browser-setup", "--json"],
    )
    assert parent_result.exit_code == 0, parent_result.stdout
    protected = [
        parent / ".hyperresearch" / "config.toml",
        parent / ".hyperresearch" / "hyperresearch.db",
    ]
    hashes_before = {path: _sha256(path) for path in protected}

    child = parent / "child"
    result = runner.invoke(
        app,
        ["install", str(child), "--platform", "codex", "--skip-browser-setup", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    data = json.loads(result.stdout)["data"]
    assert data["vault"] == "created"
    assert data["vault_path"] == str(child.resolve())
    assert (child / ".hyperresearch" / "config.toml").is_file()
    assert (child / ".hyperresearch" / "hyperresearch.db").is_file()
    assert {path: _sha256(path) for path in protected} == hashes_before


@pytest.mark.parametrize("present", ["config.toml", "hyperresearch.db"])
def test_install_incomplete_target_fails_closed(tmp_path, present):
    root = tmp_path / "incomplete"
    metadata = root / ".hyperresearch"
    metadata.mkdir(parents=True)
    (metadata / present).write_bytes(b"incomplete")

    result = runner.invoke(
        app,
        ["install", str(root), "--platform", "codex", "--skip-browser-setup", "--json"],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["error_code"] == "INCOMPLETE_VAULT"
    assert list(metadata.iterdir()) == [metadata / present]
    assert not (root / "AGENTS.md").exists()
    assert not (root / ".agents").exists()
    assert not (root / ".codex").exists()
    assert not (root / "research").exists()


def test_install_skip_browser_setup_preserves_provider(tmp_path, monkeypatch):
    root = tmp_path / "skip-browser"
    vault = Vault.init(root, agent_platform="codex")
    vault.config.web_provider = "builtin"
    vault.config.save(vault.config_path)

    def fail_if_called(_vault):
        raise AssertionError("browser setup must be skipped")

    monkeypatch.setattr("hyperresearch.cli.install._setup_crawl4ai", fail_if_called)
    result = runner.invoke(
        app,
        ["install", str(root), "--platform", "codex", "--skip-browser-setup", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["data"]["crawl4ai"] == "skipped"
    assert Vault(root).config.web_provider == "builtin"


def test_install_hpr_command_reaches_docs_and_codex_assets(tmp_path):
    root = tmp_path / "custom-command"
    command = "./08-tools/scripts/hpr.sh"
    result = runner.invoke(
        app,
        [
            "install",
            str(root),
            "--platform",
            "codex",
            "--skip-browser-setup",
            "--hpr-command",
            command,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.stdout
    assert f"`{command} search" in (root / "AGENTS.md").read_text(encoding="utf-8")
    role = (
        root
        / ".agents"
        / "skills"
        / "hyperresearch"
        / "references"
        / "agents"
        / "hyperresearch-fetcher.md"
    ).read_text(encoding="utf-8")
    assert command in role


@pytest.mark.parametrize("command", ["", "   ", "bad\x00command"])
def test_install_rejects_invalid_hpr_command_before_writes(tmp_path, command):
    root = tmp_path / "invalid-command"
    result = runner.invoke(
        app,
        [
            "install",
            str(root),
            "--platform",
            "codex",
            "--skip-browser-setup",
            "--hpr-command",
            command,
            "--json",
        ],
    )

    assert result.exit_code == 1
    assert json.loads(result.stdout)["error_code"] == "INVALID_HPR_COMMAND"
    assert not root.exists()


def test_install_both_platforms(tmp_path):
    root = tmp_path / "both-project"
    result = runner.invoke(
        app,
        ["install", str(root), "--platform", "both", "--json"],
    )

    assert result.exit_code == 0, result.stdout
    assert (root / "AGENTS.md").exists()
    assert (root / "CLAUDE.md").exists()
    assert (root / ".agents" / "skills" / "hyperresearch" / "SKILL.md").exists()
    assert (root / ".claude" / "skills" / "hyperresearch" / "SKILL.md").exists()


def test_install_rejects_unknown_platform(tmp_path):
    result = runner.invoke(
        app,
        ["install", str(tmp_path), "--platform", "other", "--json"],
    )
    assert result.exit_code == 1
    assert "UNKNOWN_PLATFORM" in result.stdout
