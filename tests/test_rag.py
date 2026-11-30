"""Layer 3: chunking, embedding, store, retrieval, persistence."""

from pathlib import Path

import numpy as np
import pytest

from biosentinel.rag.chunking import Document, chunk_document
from biosentinel.rag.embeddings import HashingEmbedder
from biosentinel.rag.ingest import build_index, load_documents
from biosentinel.rag.retriever import Retriever
from biosentinel.rag.store import InMemoryVectorStore

CORPUS = Path(__file__).parent / "fixtures" / "corpus"


@pytest.fixture(scope="module")
def retriever():
    emb = HashingEmbedder()
    return Retriever(emb, build_index(load_documents(CORPUS), emb), k=3, min_score=0.15)


def test_chunks_follow_headings_and_ids_are_stable():
    doc = Document("d1", "T", "# A\n\npara one\n\n## B\n\npara two")
    c1, c2 = chunk_document(doc)
    assert (c1.section, c1.text) == ("A", "para one")
    assert (c2.section, c2.text) == ("A > B", "para two")
    assert c1.id.startswith("c") and len(c1.id) == 9
    assert [c.id for c in chunk_document(doc)] == [c1.id, c2.id]  # deterministic


def test_long_paragraph_is_windowed_with_overlap():
    text = "".join(f"{i:04d}" for i in range(1250))  # 5000 distinct chars, one paragraph
    chunks = chunk_document(Document("d", "T", text), max_chars=1000, overlap_chars=100)
    assert all(len(c.text) <= 1000 for c in chunks)
    assert sum(len(c.text) for c in chunks) >= 5000
    assert chunks[0].text[-100:] == chunks[1].text[:100]  # overlap preserved
    assert chunks[-1].text.endswith(text[-50:])  # nothing lost at the end


def test_identical_chunks_are_deduplicated():
    doc = Document("d", "T", "same para\n\n" * 3 + "# H\n\nother")
    assert len(chunk_document(doc, max_chars=10, overlap_chars=2)) == 2


def test_paragraphs_are_packed_up_to_limit():
    paras = [f"paragraph {i} " + "word " * 48 for i in range(10)]  # 10 × ~255 chars
    doc = Document("d", "T", "\n\n".join(paras))
    chunks = chunk_document(doc, max_chars=600, overlap_chars=50)
    assert 4 <= len(chunks) <= 6
    assert all(len(c.text) <= 600 for c in chunks)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_document(Document("d", "T", "x"), max_chars=100, overlap_chars=100)


def test_source_rendering_escapes_attributes():
    doc = Document("d", 'Ti"tle<x>', "# S\n\nbody")
    src = chunk_document(doc)[0].as_source()
    assert src.startswith('<source id="c') and "Ti'tle(x)" in src and src.endswith("</source>")


def test_hashing_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder(dim=256)
    v = e.embed(["fruit fly treatment", "fruit fly treatment", ""])
    assert v.shape == (3, 256)
    assert np.allclose(np.linalg.norm(v[0]), 1.0)
    assert np.array_equal(v[0], v[1])
    assert np.linalg.norm(v[2]) == 0  # empty text → zero vector, no NaN


def test_front_matter_is_parsed():
    docs = {d.doc_id: d for d in load_documents(CORPUS)}
    assert docs["mango"].url == "https://example.test/mango"
    assert docs["mango"].title.startswith("TEST FIXTURE")
    assert "---" not in docs["mango"].text


@pytest.mark.parametrize(
    "q,expected_doc",
    [
        ("Do I need a permit to import mangoes?", "mango"),
        ("fruit fly treatment for mango", "mango"),
        ("bark on timber pallets", "timber"),
        ("hairy brown larvae in grain", "khapra"),
    ],
)
def test_retrieval_finds_the_right_document(retriever, q, expected_doc):
    hits = retriever.search(q)
    assert hits, "expected at least one hit"
    assert hits[0].chunk.doc_id == expected_doc
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_irrelevant_query_returns_nothing(retriever):
    assert retriever.search("best pizza recipe in Melbourne") == []
    assert retriever.search("   ") == []


def test_store_is_idempotent_and_versioned():
    emb = HashingEmbedder(64)
    docs = load_documents(CORPUS)
    s = build_index(docs, emb)
    v1, n = s.version, len(s)
    chunks = [c for d in docs for c in chunk_document(d)]
    s.add(chunks, emb.embed([c.text for c in chunks]))
    assert len(s) == n and s.version == v1
    assert InMemoryVectorStore("other").version != v1


def test_save_and_load_round_trip(tmp_path, retriever):
    store = retriever.store
    store.save(tmp_path / "idx")
    loaded = InMemoryVectorStore.load(tmp_path / "idx")
    assert loaded.version == store.version and len(loaded) == len(store)
    r2 = Retriever(retriever.embedder, loaded, k=3)
    assert r2.search("bark on timber")[0].chunk.id == retriever.search("bark on timber")[0].chunk.id
    some_id = retriever.search("bark")[0].chunk.id
    assert loaded.get(some_id) is not None and loaded.get("nope") is None


def test_add_length_mismatch():
    with pytest.raises(ValueError):
        InMemoryVectorStore("x").add([], np.zeros((1, 4)))


def test_empty_store_search():
    assert InMemoryVectorStore("x").search(np.zeros(4), 3) == []
