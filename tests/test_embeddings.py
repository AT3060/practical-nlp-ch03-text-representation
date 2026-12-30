"""
Tests for textrep.embeddings, using tiny hand-made KeyedVectors (no download).
The nearest-neighbour search is checked against gensim's own implementation.
"""

import numpy as np
import pytest
from gensim.models import KeyedVectors

from textrep.embeddings import cosine_similarity, document_vectors, most_similar, oov_rate


@pytest.fixture
def kv():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(50)] + ["king", "queen", "man", "woman"]
    vectors = rng.normal(size=(len(words), 8)).astype(np.float32)
    kv = KeyedVectors(vector_size=8)
    kv.add_vectors(words, vectors)
    return kv


def test_cosine_similarity_basics():
    assert cosine_similarity([2, 0], [5, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 2]) == 0.0


def test_most_similar_matches_gensim(kv):
    ours = most_similar(kv, "w3", topn=5)
    theirs = kv.most_similar("w3", topn=5)
    assert [w for w, _ in ours] == [w for w, _ in theirs]
    np.testing.assert_allclose([s for _, s in ours], [s for _, s in theirs], rtol=1e-5)


def test_analogy_matches_gensim(kv):
    ours = most_similar(kv, positive=["king", "woman"], negative=["man"], topn=3)
    theirs = kv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
    assert [w for w, _ in ours] == [w for w, _ in theirs]


def test_most_similar_excludes_query_and_respects_restrict_vocab(kv):
    result = most_similar(kv, "w0", topn=100, restrict_vocab=10)
    words = [w for w, _ in result]
    assert "w0" not in words and len(words) == 9
    assert set(words) <= {f"w{i}" for i in range(10)}


def test_document_vectors_average_and_oov(kv):
    docs = [["w1", "w2"], ["unknown"], ["w1", "unknown"]]
    matrix, coverage = document_vectors(docs, kv)
    np.testing.assert_allclose(matrix[0], (kv["w1"] + kv["w2"]) / 2, rtol=1e-6)
    assert not matrix[1].any()                       # no known word -> zero vector
    np.testing.assert_allclose(matrix[2], kv["w1"], rtol=1e-6)
    assert coverage == pytest.approx(3 / 5)
    assert oov_rate(docs, kv) == pytest.approx(2 / 5)


def test_document_vectors_weighted(kv):
    matrix, _ = document_vectors([["w1", "w2"]], kv, weights={"w1": 3.0, "w2": 1.0})
    np.testing.assert_allclose(matrix[0], (3 * kv["w1"] + kv["w2"]) / 4, rtol=1e-6)
