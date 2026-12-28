"""Unit tests for legal ontology, 1-factor recovery policies (`B0-B3b`), fail-closed citations, and blind review export."""

from __future__ import annotations

import json
from pathlib import Path

from adaptive_rag.agent.generator import (
    Citation,
    RawGenerationOutput,
    verify_citations_fail_closed,
)
from adaptive_rag.agent.ontology import (
    expand_query_with_ontology,
    prefix_dominance_ratio,
    strip_contract_prefix,
)
from adaptive_rag.agent.policy import (
    B0NoRetryPolicy,
    B1AlwaysRetryPolicy,
    B2RulePolicy,
    B3aLLMTriggerPolicy,
    B3bLLMFullPolicy,
    MockRouterClient,
    RulePolicyConfig,
    select_rule_action,
)
from adaptive_rag.agent.state import (
    ActionType,
    CatalogMatch,
    ObservableState,
    ObservedChunk,
    ScoreSummary,
    TextCues,
)
from adaptive_rag.retrieval.assembler import PackableChunk
from eval.run_track_b import export_arm_blind_review_sheet


def _make_packable(cid: int, text: str) -> PackableChunk:
    return PackableChunk(
        chunk_id=cid,
        document_id=1,
        file_path="cuad/sample.txt",
        doc_title="Sample Agreement",
        chunk_index=cid,
        section_path="Section 2",
        start_char=0,
        end_char=len(text),
        raw_text=text,
        score=0.9,
    )


def _make_state(
    *,
    query: str,
    top1_sim: float = 0.55,
    margin: float = 0.02,
    top_doc_share: float = 1.0,
    top1_matches_catalog: bool = True,
    truncated: bool = False,
    retry_count: int = 0,
    catalog_sim: float = 0.65,
) -> ObservableState:
    return ObservableState(
        query=query,
        retry_count=retry_count,
        catalog_doc_matches=(
            CatalogMatch(
                document_id=7,
                doc_title="Cooperation Agreement HPIL GINARES",
                sub_dataset="cuad",
                trgm_similarity=catalog_sim,
            ),
        ),
        retrieved_chunks=(
            ObservedChunk(
                chunk_id=101,
                document_id=7 if top1_matches_catalog else 99,
                doc_title="Cooperation Agreement HPIL GINARES" if top1_matches_catalog else "Other",
                chunk_index=3,
                section_path="Section 1",
                start_char=0,
                end_char=50,
                raw_text="Sample clause text about governing provisions...",
                dense_sim=top1_sim,
                rrf_score=top1_sim,
            ),
        ),
        score_summary=ScoreSummary(
            top1_dense_sim=top1_sim,
            top1_rrf=top1_sim,
            top5_rrf=top1_sim - margin,
            rrf_margin_top1_top5=margin,
            top_doc_share=top_doc_share,
            unique_docs_in_top_k=1 if top_doc_share == 1.0 else 3,
        ),
        text_cues=TextCues(
            has_cross_reference_cue=False,
            has_sentence_truncation_cue=truncated,
            top1_matches_catalog_doc=top1_matches_catalog,
        ),
    )


def test_ontology_prefix_stripping_and_legal_concept_expansion() -> None:
    q = (
        "Consider the Cooperation Agreement between HPIL ENERGYTECH Inc. and "
        "GINARES GROUP AG for Renewable Energy Projects; What is the governing law for this contract?"
    )
    doc_ref, clause_q = strip_contract_prefix(q)
    assert doc_ref is not None and "HPIL ENERGYTECH" in doc_ref
    assert clause_q == "What is the governing law for this contract?"
    assert prefix_dominance_ratio(q) > 0.60

    expanded_noshop, ids_noshop = expand_query_with_ontology(
        "Consider the Merger Agreement between Penn Virginia and Lonestar; Where is the No-Shop Clause?"
    )
    assert "no_shop_non_solicitation" in ids_noshop
    assert "non-solicitation" in expanded_noshop
    assert "Penn Virginia" not in expanded_noshop

    expanded_consid, ids_consid = expand_query_with_ontology(
        "Consider the Merger Agreement; What is the Type of Consideration?"
    )
    assert "merger_consideration" in ids_consid
    assert "effect on capital stock" in expanded_consid


async def test_1factor_policy_separation_b0_b1_b2_b3a_b3b() -> None:
    cfg = RulePolicyConfig()
    # Confident Pass-1 state: B0 answers, B2 answers, B1 still retries, B3a/B3b follow router.
    confident_state = _make_state(
        query="What is the confidentiality term?",
        top1_sim=0.85,
        margin=0.10,
        top_doc_share=1.0,
        top1_matches_catalog=True,
        truncated=False,
    )
    d_b0 = await B0NoRetryPolicy(cfg).decide(confident_state)
    d_b1 = await B1AlwaysRetryPolicy(cfg).decide(confident_state)
    d_b2 = await B2RulePolicy(cfg).decide(confident_state)
    assert d_b0.action == ActionType.ANSWER
    assert d_b2.action == ActionType.ANSWER
    assert d_b1.action in {
        ActionType.FILTER_DOCUMENT,
        ActionType.EXPAND_NEIGHBORS,
        ActionType.REWRITE_QUERY,
    }

    # Uncertain state with heavy contract prefix: B1, B2, and B3a(RETRY) MUST pick the IDENTICAL action!
    polluted_state = _make_state(
        query=(
            "Consider the Cooperation Agreement between HPIL ENERGYTECH Inc. and "
            "GINARES GROUP AG for Renewable Energy Projects; What is the governing law?"
        ),
        top1_sim=0.52,
        top1_matches_catalog=False,
    )
    expected_rule = select_rule_action(polluted_state, cfg, policy_name="ref")
    assert expected_rule.action == ActionType.FILTER_DOCUMENT
    assert expected_rule.rewritten_query == "What is the governing law?"

    d1 = await B1AlwaysRetryPolicy(cfg).decide(polluted_state)
    d2 = await B2RulePolicy(cfg).decide(polluted_state)
    d3a = await B3aLLMTriggerPolicy(MockRouterClient(trigger_decision="RETRY"), cfg).decide(
        polluted_state
    )
    assert d1.action == d2.action == d3a.action == ActionType.FILTER_DOCUMENT

    # B3b can choose its own tool and custom rewrite, but respects MAX_RETRIES = 1 on retry_count=1.
    b3b = B3bLLMFullPolicy(
        MockRouterClient(
            full_action=ActionType.REWRITE_QUERY,
            rewritten_query="governed by laws of the state jurisdiction",
        )
    )
    d3b_p1 = await b3b.decide(polluted_state)
    assert d3b_p1.action == ActionType.REWRITE_QUERY
    assert d3b_p1.rewritten_query == "governed by laws of the state jurisdiction"

    post_retry_state = _make_state(query="What is the governing law?", retry_count=1)
    d3b_p2 = await b3b.decide(post_retry_state)
    assert d3b_p2.action == ActionType.ANSWER


def test_fail_closed_verbatim_citation_verifier_separates_valid_misattributed_and_hallucinated() -> (
    None
):
    c1 = _make_packable(
        10, "Either party may terminate this Agreement upon thirty (30) days notice."
    )
    c2 = _make_packable(20, "This Agreement is governed by the laws of the State of Delaware.")
    chunks = (c1, c2)

    # 1) Valid verbatim quote
    ok = verify_citations_fail_closed(
        RawGenerationOutput(
            decision=ActionType.ANSWER,
            answer="30 days notice is required.",
            citations=(Citation(chunk_id=10, quote="thirty (30) days notice"),),
        ),
        chunks,
    )
    assert ok.decision == ActionType.ANSWER
    assert ok.citation_validity is True
    assert ok.fail_closed_triggered is False

    # 2) Misattributed quote (exists in chunk 20, cited as chunk 10) -> Fail-Closed ABSTAIN!
    mis = verify_citations_fail_closed(
        RawGenerationOutput(
            decision=ActionType.ANSWER,
            answer="Delaware law governs.",
            citations=(Citation(chunk_id=10, quote="laws of the State of Delaware"),),
        ),
        chunks,
    )
    assert mis.decision == ActionType.ABSTAIN
    assert mis.citation_validity is False
    assert mis.fail_closed_triggered is True
    assert mis.misattributed_count == 1
    assert mis.unsupported_count == 0

    # 3) Fabricated quote -> Fail-Closed ABSTAIN!
    hall = verify_citations_fail_closed(
        RawGenerationOutput(
            decision=ActionType.ANSWER,
            answer="Immediate termination allowed.",
            citations=(Citation(chunk_id=10, quote="terminate immediately without any notice"),),
        ),
        chunks,
    )
    assert hall.decision == ActionType.ABSTAIN
    assert hall.fail_closed_triggered is True
    assert hall.unsupported_count == 1

    # 4) Empty citations on ANSWER -> Fail-Closed ABSTAIN!
    empty = verify_citations_fail_closed(
        RawGenerationOutput(decision=ActionType.ANSWER, answer="Yes.", citations=()),
        chunks,
    )
    assert empty.decision == ActionType.ABSTAIN
    assert empty.fail_closed_triggered is True


def test_arm_blind_review_exporter_hides_arm_labels(tmp_path: Path) -> None:
    records = [
        {
            "query_id": "cuad:0001",
            "arm_id": "B2_rule_gate_rule_action",
            "query": "What is the governing law?",
            "decision": "ANSWER",
            "answer": "Delaware.",
            "citations": [{"chunk_id": 1, "quote": "State of Delaware"}],
            "cost_usd": 0.001,
        },
        {
            "query_id": "cuad:0001",
            "arm_id": "B3b_llm_trigger_llm_action",
            "query": "What is the governing law?",
            "decision": "ANSWER",
            "answer": "Delaware law.",
            "citations": [{"chunk_id": 1, "quote": "State of Delaware"}],
            "cost_usd": 0.003,
        },
    ]
    sheet_path, key_path = export_arm_blind_review_sheet(
        records, output_path=tmp_path / "blind.jsonl", sample_queries=40, seed=7
    )
    sheet_text = sheet_path.read_text(encoding="utf-8")
    assert "B2_rule_gate_rule_action" not in sheet_text
    assert "B3b_llm_trigger_llm_action" not in sheet_text

    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    assert set(key_data["cuad:0001"].values()) == {
        "B2_rule_gate_rule_action",
        "B3b_llm_trigger_llm_action",
    }
