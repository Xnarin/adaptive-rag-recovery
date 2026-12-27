"""Tests enforcing Hard Invariant 2: zero label leakage into `src/adaptive_rag/agent/`."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from adaptive_rag.agent.state import ObservableState
from scripts.check_invariants import (
    check_agent_isolation,
    check_observable_state_contract,
    check_runtime_no_eval_paths,
)


def test_static_anti_leakage_invariants_pass() -> None:
    assert check_agent_isolation() == []
    assert check_runtime_no_eval_paths() == []
    assert check_observable_state_contract() == []


@pytest.mark.parametrize(
    "forbidden_field",
    [
        "gold_file_path",
        "gold_spans",
        "actual_recall",
        "oracle_failure_type",
    ],
)
def test_observable_state_rejects_gold_fields_at_runtime(forbidden_field: str) -> None:
    with pytest.raises(ValidationError):
        ObservableState.model_validate(
            {
                "query": "What is the termination notice period?",
                forbidden_field: "leaked_value",
            }
        )


def test_observable_state_is_immutable() -> None:
    state = ObservableState(query="Does the NDA allow disclosure to affiliates?")
    with pytest.raises(ValidationError):
        state.retry_count = 1
