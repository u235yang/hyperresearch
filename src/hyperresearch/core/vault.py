"""Vault discovery, initialization, and management."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path, PurePosixPath, PureWindowsPath

from hyperresearch.core.config import VaultConfig
from hyperresearch.core.db import get_connection, init_schema

HYPERRESEARCH_DIR = ".hyperresearch"
CONFIG_FILE = "config.toml"
DB_FILE = "hyperresearch.db"


class VaultError(Exception):
    pass


class IncompleteVaultError(VaultError):
    """The exact target contains only part of a local vault."""


def _resolve_research_dir(root: Path, research_dir: str) -> Path:
    """Validate and resolve a vault's visible research directory.

    ``research_dir`` is persisted in user-editable TOML, so initialization-time
    validation is not sufficient: every property access must re-establish that
    the configured path is relative to, and remains inside, the vault root.
    Windows absolute paths are rejected explicitly even when this code is
    running on POSIX (where ``Path`` would otherwise treat them as filenames).
    """
    if not isinstance(research_dir, str) or not research_dir.strip():
        raise VaultError("research_dir must be a non-empty relative path")
    if "\x00" in research_dir:
        raise VaultError("research_dir must not contain NUL bytes")

    posix_path = PurePosixPath(research_dir)
    windows_path = PureWindowsPath(research_dir)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or bool(windows_path.root)
    ):
        raise VaultError("research_dir must be relative to the vault root")

    # PurePath collapses ``..`` while parsing, so inspect the raw segments.
    # Treat both separators as path boundaries to keep validation independent
    # of the host operating system.
    if ".." in re.split(r"[\\/]", research_dir):
        raise VaultError("research_dir must not contain '..' path segments")

    resolved_root = root.resolve()
    resolved = (resolved_root / research_dir).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        # This also catches an in-root symlink whose target escapes the vault.
        raise VaultError("research_dir resolves outside the vault root") from exc
    return resolved


class Vault:
    """Represents a hyperresearch research base vault."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.hyperresearch_dir = self.root / HYPERRESEARCH_DIR
        self.config_path = self.hyperresearch_dir / CONFIG_FILE
        self.db_path = self.hyperresearch_dir / DB_FILE
        self._conn: sqlite3.Connection | None = None
        self._config: VaultConfig | None = None

    @property
    def config(self) -> VaultConfig:
        if self._config is None:
            self._config = VaultConfig.load(self.config_path)
        return self._config

    @property
    def db(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = get_connection(self.db_path)
            # Ensure schema is up to date — init_schema is idempotent and runs
            # any pending migrations. This fires on every vault open, which is
            # cheap when there's nothing to migrate.
            init_schema(self._conn)
        return self._conn

    @property
    def is_initialized(self) -> bool:
        return (
            self.hyperresearch_dir.is_dir()
            and not self.hyperresearch_dir.is_symlink()
            and self.config_path.is_file()
            and not self.config_path.is_symlink()
            and self.db_path.is_file()
            and not self.db_path.is_symlink()
        )

    # --- Path properties: single source of truth for directory layout ---

    @property
    def research_dir(self) -> Path:
        """The one visible directory at repo root (default: research/)."""
        return _resolve_research_dir(self.root, self.config.research_dir)

    @property
    def notes_dir(self) -> Path:
        return self.research_dir / "notes"

    @property
    def index_dir(self) -> Path:
        return self.research_dir / "index"

    @property
    def temp_dir(self) -> Path:
        """Sidelined notes (link-auto-resolution stubs, agent-drift artifacts).

        Sibling of `notes_dir` and `index_dir`. Files here ARE still synced into
        the DB (so wiki-link targets resolve), but they're kept out of `notes/`
        so that directory listings of research content stay clean.
        """
        return self.research_dir / "temp"

    @property
    def runs_dir(self) -> Path:
        """Per-run workspaces (research/runs/<vault_tag>/).

        All run-scoped pipeline artifacts (scaffold, decomposition, loci,
        critic findings, logs, temp scratch) live under one directory per
        run, so concurrent and sequential runs never collide. Vault notes
        stay global (research/notes/). NOT synced as notes.
        """
        return self.research_dir / "runs"

    def run_dir(self, vault_tag: str) -> Path:
        return self.runs_dir / vault_tag

    @property
    def templates_dir(self) -> Path:
        """Templates live inside .hyperresearch/ (hidden)."""
        return self.hyperresearch_dir / "templates"

    @property
    def exports_dir(self) -> Path:
        """Exports live inside .hyperresearch/ (hidden)."""
        return self.hyperresearch_dir / "exports"

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Vault:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @staticmethod
    def open_local(root: Path) -> Vault | None:
        """Open a complete vault at exactly ``root`` without ancestor lookup.

        ``None`` means the target has no local vault state and is safe to
        initialize. Any partial or aliased metadata fails closed so callers do
        not accidentally combine a parent vault with child-generated assets.
        """
        root = root.resolve()
        metadata = root / HYPERRESEARCH_DIR
        config_path = metadata / CONFIG_FILE
        db_path = metadata / DB_FILE

        if metadata.is_symlink():
            raise IncompleteVaultError(
                f"Incomplete hyperresearch vault at {root}: "
                ".hyperresearch must be a target-local directory"
            )

        config_exists = config_path.exists() or config_path.is_symlink()
        db_exists = db_path.exists() or db_path.is_symlink()
        if config_exists and db_exists:
            if (
                config_path.is_symlink()
                or db_path.is_symlink()
                or not config_path.is_file()
                or not db_path.is_file()
            ):
                raise IncompleteVaultError(
                    f"Incomplete hyperresearch vault at {root}: config and database "
                    "must be target-local regular files"
                )
            return Vault(root)

        if config_exists or db_exists:
            raise IncompleteVaultError(
                f"Incomplete hyperresearch vault at {root}: expected both "
                ".hyperresearch/config.toml and .hyperresearch/hyperresearch.db"
            )

        if metadata.exists() and (
            not metadata.is_dir() or any(metadata.iterdir())
        ):
            raise IncompleteVaultError(
                f"Incomplete hyperresearch vault at {root}: "
                ".hyperresearch contains non-vault state"
            )
        return None

    @staticmethod
    def init(
        root: Path,
        name: str = "Research Base",
        research_dir: str = "research",
        agent_platform: str = "claude",
        hpr_command: str | None = None,
    ) -> Vault:
        """Initialize a new vault at the given path."""
        root = root.resolve()
        hyperresearch_dir = root / HYPERRESEARCH_DIR

        # Validate all user-controlled paths and generated command text before
        # creating anything, so a rejected init never leaves a partial vault.
        kb_dir = _resolve_research_dir(root, research_dir)
        from hyperresearch.core.agent_docs import _resolve_hpr_command

        try:
            resolved_hpr_command = _resolve_hpr_command(hpr_command)
        except ValueError as exc:
            raise VaultError(str(exc)) from exc

        if hyperresearch_dir.is_symlink():
            raise VaultError(f"Vault metadata must be target-local at {root}")
        if hyperresearch_dir.exists() and (
            not hyperresearch_dir.is_dir() or any(hyperresearch_dir.iterdir())
        ):
            raise VaultError(f"Vault already initialized at {root}")

        # Create .hyperresearch/ structure (hidden)
        hyperresearch_dir.mkdir(parents=True, exist_ok=True)
        (hyperresearch_dir / "templates").mkdir()
        (hyperresearch_dir / "exports").mkdir()

        # Create the one visible directory
        (kb_dir / "notes").mkdir(parents=True, exist_ok=True)
        (kb_dir / "index").mkdir(exist_ok=True)
        (kb_dir / "temp").mkdir(exist_ok=True)

        # Write config
        config = VaultConfig(name=name, research_dir=research_dir)
        config.save(hyperresearch_dir / CONFIG_FILE)

        # Initialize database
        vault = Vault(root)
        init_schema(vault.db)
        # Persist and close the initialization transaction before returning.
        # Leaving it to connection finalization can checkpoint the database
        # during a later, unrelated install and defeats parent immutability.
        vault.close()

        # Write default note template
        template_path = hyperresearch_dir / "templates" / "note.md"
        template_path.write_text(
            "---\n"
            "title: \"{{ title }}\"\n"
            "id: \"{{ id }}\"\n"
            "tags: []\n"
            "status: draft\n"
            "type: note\n"
            "created: {{ created }}\n"
            "---\n\n"
            "# {{ title }}\n\n"
        )

        # Inject the selected agent's durable project instructions.
        from hyperresearch.core.agent_docs import inject_agent_docs
        inject_agent_docs(
            root,
            platform=agent_platform,
            hpr_command=resolved_hpr_command,
        )

        return vault

    @staticmethod
    def discover(start: Path | None = None) -> Vault:
        """Walk up from start (default: cwd) to find a vault root."""
        current = (start or Path.cwd()).resolve()
        while True:
            if (current / HYPERRESEARCH_DIR).is_dir():
                return Vault(current)
            parent = current.parent
            if parent == current:
                break
            current = parent
        raise VaultError(
            "No hyperresearch vault found. Run 'hyperresearch init' to create one."
        )

    def auto_sync(self) -> None:
        """Run an incremental sync if auto_sync is enabled."""
        if not self.config.auto_sync:
            return
        from hyperresearch.core.sync import compute_sync_plan, execute_sync

        plan = compute_sync_plan(self)
        if plan.to_add or plan.to_update or plan.to_delete:
            execute_sync(self, plan)
