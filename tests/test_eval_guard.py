"""Tests enforcing Hard Invariant 3: Dev -> Freeze -> Single-Shot Eval anti-leakage guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.guard import (
    EvalLeakageError,
    require_eval_clearance,
    verify_frozen_hash,
    write_frozen_hash,
)


def _make_fake_repo(tmp_path: Path) -> Path:
    (tmp_path / "src" / "adaptive_rag").mkdir(parents=True)
    (tmp_path / "sql").mkdir(parents=True)
    (tmp_path / "splits").mkdir(parents=True)
    (tmp_path / "src" / "adaptive_rag" / "policy.py").write_text(
        "THRESHOLD = 0.5\n", encoding="utf-8"
    )
    (tmp_path / "sql" / "schema.sql").write_text("-- ddl\n", encoding="utf-8")
    (tmp_path / "splits" / "manifest.json").write_text('{"seed": 1}\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\n', encoding="utf-8")
    return tmp_path


def test_dev_split_always_allowed(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    assert require_eval_clearance("dev", allow_eval=False, repo_root=repo) is None


def test_eval_blocked_without_flag_or_freeze(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    with pytest.raises(EvalLeakageError, match="--allow-eval"):
        require_eval_clearance("eval", allow_eval=False, repo_root=repo)

    with pytest.raises(EvalLeakageError, match="Missing freeze lockfile"):
        require_eval_clearance("eval", allow_eval=True, repo_root=repo)


def test_eval_allowed_after_freeze_and_blocked_if_code_mutates(tmp_path: Path) -> None:
    repo = _make_fake_repo(tmp_path)
    write_frozen_hash(repo)
    ok, digest = verify_frozen_hash(repo)
    assert ok is True
    assert len(digest) == 64

    cleared = require_eval_clearance("eval", allow_eval=True, repo_root=repo)
    assert cleared == digest

    # Mutating a threshold after freeze MUST immediately re-lock eval access!
    (repo / "src" / "adaptive_rag" / "policy.py").write_text("THRESHOLD = 0.9\n", encoding="utf-8")
    with pytest.raises(EvalLeakageError, match="mismatch"):
        require_eval_clearance("eval", allow_eval=True, repo_root=repo)
