"""Runtime recovery agent package (STRICT ANTI-LEAKAGE ZONE — ObservableState only).

Kept intentionally lightweight to avoid circular imports with `adaptive_rag.retrieval`;
import `ontology`, `policy`, `generator`, and `pipeline` from their submodules directly.
"""

from adaptive_rag.agent.state import (
    ActionType,
    CatalogMatch,
    ObservableState,
    ObservedChunk,
    RecoveryDecision,
    ScoreSummary,
    StageTrace,
    TextCues,
)

__all__ = [
    "ActionType",
    "CatalogMatch",
    "ObservableState",
    "ObservedChunk",
    "RecoveryDecision",
    "ScoreSummary",
    "StageTrace",
    "TextCues",
]
