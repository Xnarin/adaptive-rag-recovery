"""Anti-leakage guard enforcing the Dev -> Freeze -> Single-Shot Eval protocol.

HARD INVARIANT 3:
- All retriever selection, chunker tuning, rule thresholds, and prompts are developed on `dev`.
- Running any script against `eval` MUST fail closed unless:
  1. `splits/frozen.sha256` exists and matches the current code + split manifest hash, AND
  2. The caller explicitly passes `allow_eval=True` (`--allow-eval`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

SplitName = Literal["dev", "eval"]

DEFAULT_TRACKED_DIRS: tuple[str, ...] = ("src", "sql")
DEFAULT_TRACKED_FILES: tuple[str, ...] = ("splits/manifest.json", "pyproject.toml")


class EvalLeakageError(RuntimeError):
    """Raised when attempting to access `eval` before code/config freeze."""


def compute_freeze_digest(repo_root: Path) -> str:
    """Compute a deterministic SHA-256 digest over runtime code, schema, and split manifest."""
    hasher = hashlib.sha256()
    files: list[Path] = []

    for rel_dir in DEFAULT_TRACKED_DIRS:
        base = repo_root / rel_dir
        if base.exists():
            for path in sorted(base.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    files.append(path)

    for rel_file in DEFAULT_TRACKED_FILES:
        path = repo_root / rel_file
        if path.is_file():
            files.append(path)

    for path in sorted(set(files)):
        rel = path.relative_to(repo_root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")

    return hasher.hexdigest()


def write_frozen_hash(repo_root: Path) -> Path:
    """Write `splits/frozen.sha256` capturing the current frozen digest."""
    digest = compute_freeze_digest(repo_root)
    freeze_path = repo_root / "splits" / "frozen.sha256"
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(f"{digest}\n", encoding="utf-8")
    return freeze_path


def verify_frozen_hash(repo_root: Path) -> tuple[bool, str]:
    """Check whether `splits/frozen.sha256` exists and matches the current digest."""
    freeze_path = repo_root / "splits" / "frozen.sha256"
    if not freeze_path.exists():
        return False, f"Missing freeze lockfile: {freeze_path}"

    recorded = freeze_path.read_text(encoding="utf-8").strip()
    if len(recorded) != 64:
        return False, f"Malformed SHA-256 in {freeze_path}: {recorded!r}"

    current = compute_freeze_digest(repo_root)
    if recorded != current:
        return (
            False,
            f"Freeze digest mismatch (recorded={recorded[:12]}..., current={current[:12]}...). "
            "Code or config changed after freeze.",
        )
    return True, recorded


def require_eval_clearance(
    split: SplitName,
    *,
    allow_eval: bool = False,
    repo_root: Path | None = None,
) -> str | None:
    """Block accidental `eval` split usage unless frozen hash matches and `allow_eval=True`.

    Returns the verified frozen digest when `split == 'eval'`, or `None` for `dev`.
    """
    if split == "dev":
        return None
    if not allow_eval:
        raise EvalLeakageError(
            "Blocked access to `eval` split: pass `--allow-eval` ONLY after freezing dev decisions."
        )
    root = repo_root or Path(__file__).resolve().parents[1]
    ok, detail = verify_frozen_hash(root)
    if not ok:
        raise EvalLeakageError(f"Blocked access to `eval` split: {detail}")
    return detail
