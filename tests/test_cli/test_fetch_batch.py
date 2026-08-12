"""fetch-batch surfaces per-URL failures in JSON output — driven offline with
a fake provider, no network."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from hyperresearch.cli import app
from hyperresearch.core.runs import add_spend, init_run, load_manifest
from hyperresearch.core.vault import Vault
from hyperresearch.web.base import WebResult

runner = CliRunner()


class _FakeProvider:
    """fetch_many raises to force the batch-fallback lane; fetch then succeeds
    for one URL and fails for the other."""

    name = "fake"

    def fetch_many(self, urls):
        raise RuntimeError("batch boom")

    def fetch(self, url):
        if "bad" in url:
            raise RuntimeError("per-url boom")
        return WebResult(
            url=url,
            title="Good Page",
            content="hello world from the good page " * 20,
        )


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    result = runner.invoke(app, ["init", str(tmp_path / "kb"), "--name", "Batch Test"])
    assert result.exit_code == 0
    return tmp_path / "kb"


def test_fetch_batch_reports_failed_urls(vault_dir: Path, monkeypatch):
    """A URL that fails inside the batch-fallback lane must appear in
    failed_urls with its phase — if it silently vanishes, a caller sees a
    short success list and never learns a source was lost."""
    os.chdir(vault_dir)
    monkeypatch.setattr("hyperresearch.web.base.get_provider", lambda *a, **k: _FakeProvider())

    result = runner.invoke(
        app,
        ["fetch-batch", "http://good.example/ok", "http://bad.example/nope", "--json"],
    )
    assert result.exit_code == 0
    data = json.loads(result.output)

    assert data["ok"] is True
    assert data["data"]["total_fetched"] == 1  # the good URL became a note

    failed = data["data"]["failed_urls"]
    assert len(failed) == 1
    assert failed[0]["url"] == "http://bad.example/nope"
    assert failed[0]["phase"] == "batch-fallback"
    assert "per-url boom" in failed[0]["error"]


def test_fetch_batch_run_tag_counts_only_new_successes(vault_dir: Path, monkeypatch):
    os.chdir(vault_dir)
    monkeypatch.setattr("hyperresearch.web.base.get_provider", lambda *a, **k: _FakeProvider())
    vault = Vault.discover()
    init_run(vault, "batch-run", budget_usd=100)

    first = runner.invoke(
        app,
        ["fetch-batch", "http://good.example/ok", "http://bad.example/nope", "--run-tag", "batch-run", "--json"],
    )
    assert first.exit_code == 0
    assert load_manifest(vault, "batch-run")["spend"] == {
        "estimated_usd": 0.0,
        "sources_fetched": 1,
        "notes_written": 1,
        "agents_spawned": 0,
    }

    duplicate = runner.invoke(
        app,
        ["fetch-batch", "http://good.example/ok", "--run-tag", "batch-run", "--json"],
    )
    assert duplicate.exit_code == 0
    assert load_manifest(vault, "batch-run")["spend"]["sources_fetched"] == 1


def test_fetch_batch_blocked_run_stops_before_provider(vault_dir: Path, monkeypatch):
    os.chdir(vault_dir)
    called = False

    def _provider(*args, **kwargs):
        nonlocal called
        called = True
        return _FakeProvider()

    monkeypatch.setattr("hyperresearch.web.base.get_provider", _provider)
    vault = Vault.discover()
    init_run(vault, "blocked-run", budget_usd=1)
    add_spend(vault, "blocked-run", estimated_usd=1)

    result = runner.invoke(
        app,
        ["fetch-batch", "http://good.example/ok", "--run-tag", "blocked-run", "--json"],
    )
    assert result.exit_code == 1
    assert json.loads(result.output)["error_code"] == "RUN_BLOCKED"
    assert called is False


def test_single_fetch_run_tag_counts_new_but_not_duplicate(vault_dir: Path, monkeypatch):
    os.chdir(vault_dir)
    monkeypatch.setattr("hyperresearch.web.base.get_provider", lambda *a, **k: _FakeProvider())
    vault = Vault.discover()
    init_run(vault, "single-run", budget_usd=100)

    first = runner.invoke(
        app,
        ["fetch", "http://good.example/single", "--run-tag", "single-run", "--json"],
    )
    assert first.exit_code == 0, (first.output, first.exception)
    assert load_manifest(vault, "single-run")["spend"]["sources_fetched"] == 1

    duplicate = runner.invoke(
        app,
        ["fetch", "http://good.example/single", "--run-tag", "single-run", "--json"],
    )
    assert duplicate.exit_code == 1
    assert json.loads(duplicate.output)["error_code"] == "DUPLICATE_URL"
    assert load_manifest(vault, "single-run")["spend"]["sources_fetched"] == 1
