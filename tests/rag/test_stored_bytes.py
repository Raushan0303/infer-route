"""What a document counts for in its tenant's storage. That a real table grows by no more: test_storage_limit_postgres.py."""
import pytest

from app.rag.store import Document, DocumentIdTaken, VectorStore, _jsonb_bytes, _stored_bytes


@pytest.mark.parametrize("value, size", [
    ({}, 4), ([], 4), ("", 4), ("abc", 7), ("\u0939\u093f", 10), (None, 4), (True, 4), (False, 4),
    (7, 12), (1234, 14), (3.25, 14),
    ({"a": 7}, 4 + 5 + 12), ({"a": None, "b": "xy"}, 4 + 5 + 4 + 5 + 6),
    ([7, "a"], 4 + 12 + 5), ((7, "a"), 4 + 12 + 5), ({"a": [{"b": 7}]}, 4 + 5 + 4 + 4 + 5 + 12),
])
def test_metadata_counts_with_the_place_postgres_keeps_for_each_value(value, size):
    assert _jsonb_bytes(value) == size


ROW = 480 + 4 * 6  # the row, and four times the six letters of its names


@pytest.mark.parametrize("content, metadata, more", [
    ("abc", {}, 8),  # 1.07 x (3 + 4)
    ("x" * 2000, {}, 2145), ("x" * 2001, {}, 3216),  # past 2,000 bytes it is kept in pieces
    ("\u0939" * 667, {}, 3216),  # 2,001 bytes
    ("", {"k": "x" * 1987}, 2140), ("", {"k": "x" * 1988}, 3212),  # and so is metadata
])
def test_a_document_counts_its_row_names_text_and_metadata(content, metadata, more):
    doc = Document(id="ab", content=content, metadata=metadata)
    assert _stored_bytes("t1", "kb", doc, with_vector=False) == ROW + more
    assert _stored_bytes("t1", "kb", doc, with_vector=True) == ROW + more + 8400  # a page of its own


def test_an_id_held_elsewhere_is_named():
    assert "'faq-1'" in str(DocumentIdTaken("faq-1")) and DocumentIdTaken("faq-1").doc_id == "faq-1"


@pytest.mark.asyncio
async def test_a_vector_counts_when_the_document_has_one_or_is_still_to_get_it():
    bare, short = Document(id="ab", content="abc"), Document(id="cd", content="abc", embedding=[1.0])
    assert await VectorStore._sizes("t1", "kb", [bare, short]) == {"ab": ROW + 8, "cd": ROW + 8 + 8400}
    assert await VectorStore._sizes("t1", "kb", [bare], with_vectors=True) == {"ab": ROW + 8 + 8400}
