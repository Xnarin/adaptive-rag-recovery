"""Tests enforcing Hard Invariant 1: exact character offset preservation across all chunk profiles."""

from __future__ import annotations

import hashlib

import pytest

from adaptive_rag.ingestion.chunker import IndexProfile, chunk_document
from adaptive_rag.ingestion.loader import DocumentRecord

SAMPLE_CONTRACT = """MASTER SERVICES AGREEMENT

ARTICLE 1. DEFINITIONS
1.1 Confidential Information means any non-public technical, financial, or commercial information disclosed by one party to the other party in connection with this Agreement.

1.2 Affiliate means any entity that directly or indirectly controls, is controlled by, or is under common control with a party.

ARTICLE 2. TERMINATION AND NOTICE
2.1 Termination for Convenience. Either party may terminate this Agreement for convenience upon thirty (30) days' prior written notice to the other party.

2.2 Survival. Sections 1.1, 3.1, and 5.2 shall survive any expiration or termination of this Agreement. """ + (
    "Additional covenant language ensuring this clause exceeds twelve hundred characters so that "
    "oversized paragraph splitting along sentence boundaries is exercised thoroughly. " * 18
)


def _sample_doc() -> DocumentRecord:
    return DocumentRecord(
        file_path="cuad/acme_msa.txt",
        sub_dataset="cuad",
        doc_title="Acme Master Services Agreement",
        content_sha256=hashlib.sha256(SAMPLE_CONTRACT.encode("utf-8")).hexdigest(),
        raw_content=SAMPLE_CONTRACT,
    )


@pytest.mark.parametrize(
    "profile",
    [IndexProfile.NAIVE_500, IndexProfile.NAIVE_500_HDR, IndexProfile.STRUCT_HDR],
)
def test_exact_offset_invariance_for_all_profiles(profile: IndexProfile) -> None:
    doc = _sample_doc()
    chunks = chunk_document(doc, profile)
    assert len(chunks) >= 3

    for expected_idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == expected_idx
        assert 0 <= chunk.start_char < chunk.end_char <= len(doc.raw_content)
        # Hard Invariant 1: raw_text MUST equal the untouched slice of raw_content.
        assert doc.raw_content[chunk.start_char : chunk.end_char] == chunk.raw_text

        if profile == IndexProfile.NAIVE_500:
            assert chunk.indexed_text == chunk.raw_text
        else:
            # Headers live ONLY in indexed_text, never mutating raw_text.
            assert chunk.indexed_text.startswith("[Document: Acme Master Services Agreement")
            assert chunk.indexed_text.endswith(chunk.raw_text)


def test_struct_hdr_respects_max_chars_and_detects_sections() -> None:
    doc = _sample_doc()
    chunks = chunk_document(doc, IndexProfile.STRUCT_HDR)
    assert all(len(c.raw_text) <= 1200 for c in chunks)
    sections = {c.section_path for c in chunks if c.section_path}
    assert any("ARTICLE 1" in s for s in sections)
    assert any("ARTICLE 2" in s for s in sections)
