"""Lightweight Legal Clause Ontology & Query Prefix Decomposer.

Built from empirical Track A `dev` failure analysis (never touches `eval`):
1. Solves **Entity / Contract-Name Domination** (`HPIL ENERGYTECH` ranking #19/23 on
   `"governing law"`) via `strip_contract_prefix`, isolating the pure legal clause question
   once `FILTER_DOCUMENT` narrows the target contract.
2. Solves **Legal Concept <-> Contract Expression Gap** (`No-Shop` -> `non-solicitation /
   Acquisition Proposal`, `Type of Consideration` -> `Effect on Capital Stock / conversion of
   shares`) via a curated, zero-GraphDB legal concept ontology used by `REWRITE_QUERY`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ClauseConcept:
    """Single canonical legal clause concept mapping query shorthand to contract wording."""

    concept_id: str
    domain: str
    trigger_patterns: tuple[str, ...]
    contract_terms: tuple[str, ...]


# Curated legal clause ontology covering CUAD, MAUD, ContractNLI, and PrivacyQA concepts.
LEGAL_CLAUSE_ONTOLOGY: tuple[ClauseConcept, ...] = (
    ClauseConcept(
        concept_id="no_shop_non_solicitation",
        domain="maud",
        trigger_patterns=(
            r"\bno[\s\-]?shop\b",
            r"\bsolicit",
            r"\bgo[\s\-]?shop\b",
            r"\bfiduciary\s+out\b",
        ),
        contract_terms=(
            "non-solicitation",
            "acquisition proposal",
            "superior proposal",
            "competing proposal",
            "intervening event",
            "change of recommendation",
            "match right",
        ),
    ),
    ClauseConcept(
        concept_id="merger_consideration",
        domain="maud",
        trigger_patterns=(
            r"\btype\s+of\s+consideration\b",
            r"\bmerger\s+consideration\b",
            r"\bconsideration\b",
        ),
        contract_terms=(
            "effect on capital stock",
            "conversion of shares",
            "merger consideration",
            "exchange ratio",
            "per share",
            "cash and stock",
            "common stock converted into the right to receive",
        ),
    ),
    ClauseConcept(
        concept_id="closing_conditions_covenants",
        domain="maud",
        trigger_patterns=(
            r"\bclosing\s+condition",
            r"\bcompliance\s+with\s+covenants\b",
            r"\baccuracy\s+of\s+representations\b",
            r"\bmaterial\s+adverse\s+effect\b",
        ),
        contract_terms=(
            "conditions to the merger",
            "additional conditions to obligations",
            "performed in all material respects",
            "representations and warranties",
            "material adverse effect",
            "consummate the merger",
        ),
    ),
    ClauseConcept(
        concept_id="ordinary_course_covenants",
        domain="maud",
        trigger_patterns=(
            r"\bordinary\s+course\b",
            r"\binterim\s+operating\b",
            r"\bconduct\s+of\s+business\b",
        ),
        contract_terms=(
            "conduct of business pending the merger",
            "ordinary course of business consistent with past practice",
            "commercially reasonable efforts",
            "prior written consent",
            "covenants",
        ),
    ),
    ClauseConcept(
        concept_id="termination_fee_remedies",
        domain="maud",
        trigger_patterns=(
            r"\btermination\s+fee\b",
            r"\bbreak[\s\-]?up\s+fee\b",
            r"\bspecific\s+performance\b",
            r"\bdrop\s+dead\b",
            r"\bout(?:side)?\s+date\b",
        ),
        contract_terms=(
            "termination fee",
            "reverse termination fee",
            "end date",
            "outside date",
            "effect of termination",
            "specific performance",
            "willful breach",
        ),
    ),
    ClauseConcept(
        concept_id="governing_law_venue",
        domain="cuad",
        trigger_patterns=(
            r"\bgoverning\s+law\b",
            r"\bchoice\s+of\s+law\b",
            r"\bjurisdiction\b",
            r"\bvenue\b",
        ),
        contract_terms=(
            "governed by",
            "construed in accordance with the laws of",
            "without regard to conflicts of law",
            "exclusive jurisdiction",
            "applicable law",
        ),
    ),
    ClauseConcept(
        concept_id="liability_cap_indemnity",
        domain="cuad",
        trigger_patterns=(
            r"\bcap\s+on\s+liability\b",
            r"\blimitation\s+of\s+liability\b",
            r"\buncapped\s+liability\b",
            r"\bliquidated\s+damages\b",
            r"\bindemnif",
        ),
        contract_terms=(
            "limitation of liability",
            "sole and exclusive remedy",
            "consequential incidental indirect special punitive damages",
            "aggregate liability shall not exceed",
            "indemnification",
            "money damages",
        ),
    ),
    ClauseConcept(
        concept_id="term_expiration_renewal",
        domain="cuad",
        trigger_patterns=(
            r"\bexpiration\s+date\b",
            r"\brenewal\s+term\b",
            r"\bnotice\s+period\s+to\s+terminate\b",
            r"\btermination\s+for\s+convenience\b",
            r"\beffective\s+date\b",
        ),
        contract_terms=(
            "term and termination",
            "initial term",
            "automatically renew",
            "prior written notice",
            "terminate without cause",
            "remain in effect until",
        ),
    ),
    ClauseConcept(
        concept_id="anti_assignment_change_of_control",
        domain="cuad",
        trigger_patterns=(
            r"\banti[\s\-]?assignment\b",
            r"\bassign(?:ment)?\b",
            r"\bchange\s+of\s+control\b",
            r"\btransfer\s+this\s+agreement\b",
        ),
        contract_terms=(
            "may not assign or transfer",
            "prior written consent",
            "change of control",
            "merger consolidation sale of substantially all assets",
            "successors and assigns",
        ),
    ),
    ClauseConcept(
        concept_id="exclusivity_non_compete",
        domain="cuad",
        trigger_patterns=(
            r"\bnon[\s\-]?compete\b",
            r"\bexclusiv",
            r"\bmost\s+favored\b",
            r"\brofr\b",
            r"\bright\s+of\s+first\b",
        ),
        contract_terms=(
            "non-competition",
            "exclusive right",
            "competing product or service",
            "right of first refusal",
            "most favored nation",
            "covenant not to compete",
        ),
    ),
    ClauseConcept(
        concept_id="ip_license_ownership",
        domain="cuad",
        trigger_patterns=(
            r"\bip\s+ownership\b",
            r"\bintellectual\s+property\b",
            r"\blicense\s+grant\b",
            r"\bsource\s+code\b",
            r"\bjoint\s+ip\b",
        ),
        contract_terms=(
            "intellectual property rights",
            "non-exclusive royalty-free license",
            "work made for hire",
            "derivative works",
            "sole and exclusive owner",
        ),
    ),
    ClauseConcept(
        concept_id="nda_confidentiality_disclosure",
        domain="contractnli",
        trigger_patterns=(
            r"\bconfidential\s+information\b",
            r"\bdisclos",
            r"\bthird\s+part",
            r"\bemployees?\b",
            r"\breturn\s+or\s+destroy\b",
            r"\bcompelled\b",
            r"\breverse\s+engineer",
            r"\bno\s+license\b",
        ),
        contract_terms=(
            "receiving party",
            "disclosing party",
            "need to know",
            "representatives employees affiliates",
            "publicly available",
            "required by law or court order",
            "return or destroy all copies",
            "no right or license is granted",
        ),
    ),
    ClauseConcept(
        concept_id="privacy_data_collection_sharing",
        domain="privacy_qa",
        trigger_patterns=(
            r"\bpersonal\s+(?:data|information)\b",
            r"\bshare\b",
            r"\bsell\b",
            r"\bcollect\b",
            r"\bcookies?\b",
            r"\bdelete\b",
            r"\bopt[\s\-]?out\b",
            r"\blocation\b",
            r"\bchildren\b",
        ),
        contract_terms=(
            "information we collect",
            "third-party service providers",
            "advertising analytics partners",
            "data retention deletion",
            "opt out unsubscribe",
            "cookies and tracking technologies",
            "personally identifiable information",
        ),
    ),
)

# Matches LegalBench-RAG-style contract prefix: "Consider the <Contract Name>; <Question>"
_PREFIX_SEMICOLON_RE = re.compile(
    r"^\s*(?:Consider|In|Regarding|For)\s+(?:the\s+)?(?P<doc_ref>[^;?]{8,220}?)\s*[;:]\s*(?P<question>.+?)\s*$",
    re.IGNORECASE,
)


def strip_contract_prefix(query: str) -> tuple[str | None, str]:
    """Separate leading contract/company framing from the core legal clause question.

    Example:
        "Consider the Cooperation Agreement between HPIL and GINARES; What is the governing law?"
        -> ("Cooperation Agreement between HPIL and GINARES", "What is the governing law?")
    """
    match = _PREFIX_SEMICOLON_RE.match(query)
    if match:
        doc_ref = match.group("doc_ref").strip(" '\"")
        clause_q = match.group("question").strip()
        if len(clause_q) >= 8:
            return doc_ref, clause_q
    return None, query.strip()


def prefix_dominance_ratio(query: str) -> float:
    """Return fraction of query characters consumed by the contract-name prefix (0.0 if none)."""
    doc_ref, clause_q = strip_contract_prefix(query)
    if doc_ref is None or not query:
        return 0.0
    total = len(doc_ref) + len(clause_q)
    return len(doc_ref) / total if total > 0 else 0.0


def expand_query_with_ontology(query: str) -> tuple[str, tuple[str, ...]]:
    """Expand a legal query with contract-language synonyms from `LEGAL_CLAUSE_ONTOLOGY`.

    Always strips any leading contract-name prefix before expansion so embedding mass stays
    focused on the legal clause semantics rather than repeated party names.
    """
    _doc_ref, clause_q = strip_contract_prefix(query)
    matched_ids: list[str] = []
    expansion_terms: list[str] = []

    for concept in LEGAL_CLAUSE_ONTOLOGY:
        if any(re.search(pat, clause_q, flags=re.IGNORECASE) for pat in concept.trigger_patterns):
            matched_ids.append(concept.concept_id)
            for term in concept.contract_terms:
                if term.lower() not in clause_q.lower() and term not in expansion_terms:
                    expansion_terms.append(term)

    if not expansion_terms:
        return clause_q, ()

    # Cap expansion cleanly to avoid diluting the original clause question.
    expanded = f"{clause_q} | Legal clause concepts: {', '.join(expansion_terms[:8])}"
    return expanded, tuple(matched_ids)
