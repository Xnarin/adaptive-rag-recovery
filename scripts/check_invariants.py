"""Executable architectural and anti-leakage invariant checker.

Enforces Hard Invariants 2 & 3 from AGENTS.md statically and via runtime schema inspection:
1. `src/adaptive_rag/agent/` must NEVER import `eval` or reference gold-label identifiers.
2. `src/adaptive_rag/` runtime modules must NEVER hardcode `eval_docs.txt` or `eval/` paths.
3. `ObservableState` must keep `extra="forbid"`, `frozen=True`, and expose zero gold fields.
4. If `splits/frozen.sha256` exists, verify its format and tracked file integrity when `--verify-freeze` is passed.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "adaptive_rag"
AGENT_DIR = SRC_DIR / "agent"

FORBIDDEN_GOLD_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "gold_file_path",
        "gold_spans",
        "gold_span",
        "ground_truth",
        "actual_recall",
        "oracle_failure_type",
        "oracle_action",
        "unanswerable_40",
    }
)

FORBIDDEN_RUNTIME_STRINGS: tuple[str, ...] = (
    "eval_docs.txt",
    "unanswerable_40.jsonl",
)


def _iter_py_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*.py") if p.is_file())


def check_agent_isolation() -> list[str]:
    """Ensure `src/adaptive_rag/agent/` cannot import `eval` or touch gold identifiers."""
    violations: list[str] = []
    for py_file in _iter_py_files(AGENT_DIR):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        rel = py_file.relative_to(REPO_ROOT)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "eval":
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden import `{alias.name}` in agent module"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod.split(".")[0] == "eval":
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden `from {mod} import ...` in agent module"
                    )
            elif isinstance(node, ast.Name):
                if node.id in FORBIDDEN_GOLD_IDENTIFIERS:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden gold identifier `{node.id}` in agent module"
                    )
            elif isinstance(node, ast.Attribute):
                if node.attr in FORBIDDEN_GOLD_IDENTIFIERS:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden gold attribute `.{node.attr}` in agent module"
                    )
            elif isinstance(node, ast.arg):
                if node.arg in FORBIDDEN_GOLD_IDENTIFIERS:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden gold parameter `{node.arg}` in agent module"
                    )
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in FORBIDDEN_GOLD_IDENTIFIERS
            ):
                violations.append(
                    f"{rel}:{node.lineno}: forbidden gold literal `{node.value}` in agent module"
                )
    return violations


def check_runtime_no_eval_paths() -> list[str]:
    """Ensure `src/adaptive_rag/` never references evaluation split files directly."""
    violations: list[str] = []
    for py_file in _iter_py_files(SRC_DIR):
        source = py_file.read_text(encoding="utf-8")
        rel = py_file.relative_to(REPO_ROOT)
        for token in FORBIDDEN_RUNTIME_STRINGS:
            if token in source:
                violations.append(
                    f"{rel}: runtime code references forbidden eval artifact `{token}`"
                )
    return violations


def check_observable_state_contract() -> list[str]:
    """Verify Pydantic `ObservableState` enforces strict anti-leakage settings."""
    violations: list[str] = []
    sys.path.insert(0, str(REPO_ROOT / "src"))
    try:
        from adaptive_rag.agent.state import ObservableState
    except Exception as exc:  # pragma: no cover - surfaced directly by harness
        return [f"Failed to import ObservableState: {exc}"]

    cfg = ObservableState.model_config
    if cfg.get("extra") != "forbid":
        violations.append("ObservableState.model_config['extra'] must be 'forbid'")
    if cfg.get("frozen") is not True:
        violations.append("ObservableState.model_config['frozen'] must be True")

    field_names = set(ObservableState.model_fields.keys())
    leaked = field_names & FORBIDDEN_GOLD_IDENTIFIERS
    if leaked:
        violations.append(f"ObservableState exposes forbidden gold fields: {sorted(leaked)}")
    return violations


def check_eval_freeze_integrity(verify_freeze: bool) -> list[str]:
    """Optionally verify `splits/frozen.sha256` against tracked files."""
    freeze_file = REPO_ROOT / "splits" / "frozen.sha256"
    if not verify_freeze or not freeze_file.exists():
        return []
    sys.path.insert(0, str(REPO_ROOT))
    from eval.guard import verify_frozen_hash

    ok, detail = verify_frozen_hash(repo_root=REPO_ROOT)
    return [] if ok else [f"Freeze integrity check failed: {detail}"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify adaptive-rag-recovery architectural invariants."
    )
    parser.add_argument(
        "--verify-freeze",
        action="store_true",
        help="Verify splits/frozen.sha256 matches current code if present.",
    )
    args = parser.parse_args()

    violations: list[str] = []
    violations.extend(check_agent_isolation())
    violations.extend(check_runtime_no_eval_paths())
    violations.extend(check_observable_state_contract())
    violations.extend(check_eval_freeze_integrity(verify_freeze=args.verify_freeze))

    if violations:
        print("INVARIANT CHECK FAILED:")
        for item in violations:
            print(f"  - {item}")
        return 1

    print("ALL ARCHITECTURAL & ANTI-LEAKAGE INVARIANTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
