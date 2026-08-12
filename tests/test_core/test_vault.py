"""Tests for vault initialization and discovery."""

import json
from pathlib import Path

import pytest

from hyperresearch.core.vault import Vault, VaultError


def test_init_creates_structure(tmp_path: Path):
    vault = Vault.init(tmp_path / "kb", name="My KB")
    assert vault.is_initialized
    assert (vault.root / ".hyperresearch").is_dir()
    assert (vault.root / ".hyperresearch" / "config.toml").exists()
    assert (vault.root / ".hyperresearch" / "hyperresearch.db").exists()
    assert (vault.root / ".hyperresearch" / "templates").is_dir()
    assert (vault.root / ".hyperresearch" / "exports").is_dir()
    # One visible directory
    assert vault.research_dir.is_dir()
    assert vault.notes_dir.is_dir()
    assert vault.index_dir.is_dir()
    # Sidelined artifacts (stubs, drift) go here so notes/ stays clean
    assert vault.temp_dir.is_dir()
    assert vault.temp_dir.parent == vault.research_dir
    assert vault.temp_dir.name == "temp"


def test_init_custom_dir(tmp_path: Path):
    vault = Vault.init(tmp_path / "kb", name="Custom", research_dir="docs/wiki")
    assert (vault.root / "docs" / "wiki" / "notes").is_dir()
    assert vault.config.research_dir == "docs/wiki"
    assert vault.research_dir == (vault.root / "docs" / "wiki").resolve()


@pytest.mark.parametrize(
    "research_dir",
    [
        "",
        "   ",
        "/tmp/outside",
        "../outside",
        "inside/../outside",
        r"inside\..\outside",
        r"C:\outside",
        r"C:outside",
        r"\\server\share\outside",
    ],
)
def test_init_rejects_unconfined_research_dir(tmp_path: Path, research_dir: str):
    root = tmp_path / "kb"

    with pytest.raises(VaultError, match="research_dir"):
        Vault.init(root, research_dir=research_dir)

    assert not (root / ".hyperresearch").exists()


@pytest.mark.parametrize(
    "research_dir",
    [
        "",
        "/tmp/outside",
        "../outside",
        "inside/../outside",
        r"C:\outside",
        r"\\server\share\outside",
    ],
)
def test_research_dir_property_rejects_tampered_config(
    tmp_path: Path,
    research_dir: str,
):
    vault = Vault.init(tmp_path / "kb")
    config_text = vault.config_path.read_text(encoding="utf-8")
    vault.config_path.write_text(
        config_text.replace(
            'research_dir = "research"',
            f"research_dir = {json.dumps(research_dir)}",
        ),
        encoding="utf-8",
    )

    with pytest.raises(VaultError, match="research_dir"):
        _ = Vault(vault.root).research_dir


def test_open_local_accepts_empty_metadata_as_fresh_target(tmp_path: Path):
    root = tmp_path / "kb"
    (root / ".hyperresearch").mkdir(parents=True)

    assert Vault.open_local(root) is None
    vault = Vault.init(root)

    assert vault.is_initialized


@pytest.mark.parametrize("present", ["config.toml", "hyperresearch.db"])
def test_open_local_rejects_incomplete_metadata(tmp_path: Path, present: str):
    root = tmp_path / "kb"
    metadata = root / ".hyperresearch"
    metadata.mkdir(parents=True)
    (metadata / present).write_bytes(b"incomplete")

    with pytest.raises(VaultError, match="Incomplete hyperresearch vault"):
        Vault.open_local(root)

    assert not Vault(root).is_initialized


def test_init_double_init_raises(tmp_path: Path):
    Vault.init(tmp_path / "kb")
    with pytest.raises(VaultError, match="already initialized"):
        Vault.init(tmp_path / "kb")


def test_discover_finds_vault(tmp_path: Path):
    vault = Vault.init(tmp_path / "kb")
    # Discover from a subdirectory
    sub = vault.notes_dir / "deep"
    sub.mkdir(parents=True)
    found = Vault.discover(start=sub)
    assert found.root == vault.root


def test_discover_raises_when_no_vault(tmp_path: Path):
    with pytest.raises(VaultError, match="No hyperresearch vault"):
        Vault.discover(start=tmp_path)


def test_config_loaded(tmp_vault: Vault):
    assert tmp_vault.config.name == "Test Vault"
    assert tmp_vault.config.auto_sync is True


def test_agent_docs_created(tmp_path: Path):
    vault = Vault.init(tmp_path / "kb")
    assert (vault.root / "CLAUDE.md").exists()
    content = (vault.root / "CLAUDE.md").read_text()
    assert "hyperresearch" in content


def test_init_only_creates_claude_md(tmp_path: Path):
    """Vault.init writes CLAUDE.md ONLY — no AGENTS.md, GEMINI.md, or
    .github/copilot-instructions.md. hyperresearch is Claude Code-only;
    multi-platform doc generation was removed in v0.6."""
    vault = Vault.init(tmp_path / "kb-claude-only")
    assert (vault.root / "CLAUDE.md").exists()
    assert not (vault.root / "AGENTS.md").exists()
    assert not (vault.root / "GEMINI.md").exists()
    assert not (vault.root / ".github" / "copilot-instructions.md").exists()
