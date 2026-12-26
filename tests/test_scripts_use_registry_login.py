"""Diagnostic scripts must find the account in the local registry
(data/accounts.json, git-ignored). They used to carry a real login."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from core import account_manager, storage

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("name", [
    "check_data_freshness", "cleanup_duplicate_deployments", "why_no_trades",
])
def test_script_reads_the_registered_account(tmp_path, monkeypatch, capsys, name):
    monkeypatch.setattr(account_manager, "ACCOUNTS_DIR", tmp_path / "accounts")
    monkeypatch.setattr(account_manager, "ACCOUNTS_REGISTRY",
                        tmp_path / "accounts.json")
    account_manager.add_account(login=4242, alias="test")
    account_manager.get_deployments_path(4242).write_text(json.dumps([{
        "deployment_id": "only_here", "strategy": "x", "ticker": "EURUSD",
        "tf": "H1", "status": "paper",
    }]))
    storage.init_schema(account_manager.get_db_path(4242))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.main()
    out = capsys.readouterr().out
    assert "only_here" in out
