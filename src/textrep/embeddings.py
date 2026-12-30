"""
embeddings.py - "Distributed Representations" (book, Chapter 3).

Word embeddings (word2vec, fastText, GloVe) give every word a DENSE vector of
~100-300 numbers, learned so that words used in similar contexts get similar
vectors. Three small tools to work with them:

    cosine_similarity   how similar two vectors are (1 = same direction)
    most_similar        the nearest neighbours of a word, computed from scratch
                        (the tests check it against gensim's own method)
    document_vectors    "going beyond words": a text = the average of its word
                        vectors, the simple baseline the book describes

The functions accept any gensim KeyedVectors object (model.wv for a model you
trained, or a pre-trained model from gensim.downloader).
"""

import contextlib
import io

import numpy as np

PRETRAINED_DEFAULT = "glove-wiki-gigaword-100"


def load_pretrained(name: str = PRETRAINED_DEFAULT):
    """
    Load pre-trained word vectors with gensim's downloader.

    The first call downloads the model to ~/gensim-data (GloVe 100d: 128 MB),
    later calls load it from disk. gensim prints a progress line for every
    downloaded chunk, which would add thousands of lines to a notebook, so we
    silence that output.
    """
    import gensim.downloader as api

    print(f"Loading '{name}' (the first time this downloads it) ...")
    with contextlib.redirect_stdout(io.StringIO()):
        return api.load(name)


def cosine_similarity(a, b) -> float:
    """
    cos(a, b) = (a . b) / (|a| |b|); 0 if either vector is all zeros.

    >>> cosine_similarity([1, 0], [1, 0])
    1.0
    >>> cosine_similarity([1, 0], [0, 1])
    0.0
    >>> round(cosine_similarity([1, 1], [1, 0]), 4)
    0.7071
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return 0.0 if norm == 0 else float(a @ b / norm)


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (zero rows stay zero)."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return matrix / norms


def most_similar(keyed_vectors, positive, negative=(), topn: int = 10,
                 restrict_vocab: int = None) -> list:
    """
    Nearest neighbours by cosine similarity - also solves analogies:

        most_similar(kv, positive=["king", "woman"], negative=["man"])
        ~ "king - man + woman = ?"

    Like word2vec's original code (and gensim), the query words themselves
    are excluded from the answer. restrict_vocab=N searches only the N most
    frequent words, which is faster and avoids rare noise.

    Returns a list of (word, similarity) pairs, most similar first.
    """
    if isinstance(positive, str):
        positive = [positive]
    words = keyed_vectors.index_to_key
    vectors = keyed_vectors.vectors
    if restrict_vocab is not None:
        words, vectors = words[:restrict_vocab], vectors[:restrict_vocab]
    unit = _unit_rows(vectors.astype(np.float64))

    # The query: sum of the unit vectors of positive words minus negative words
    query = np.zeros(vectors.shape[1])
    for word in positive:
        query += _unit_rows(keyed_vectors[word][None, :].astype(np.float64))[0]
    for word in negative:
        query -= _unit_rows(keyed_vectors[word][None, :].astype(np.float64))[0]
    query /= np.linalg.norm(query)

    similarities = unit @ query
    exclude = set(positive) | set(negative)
    order = np.argsort(-similarities)
    result = []
    for i in order:
        if words[i] not in exclude:
            result.append((words[i], float(similarities[i])))
            if len(result) == topn:
                break
    return result


def document_vectors(docs, keyed_vectors, weights: dict = None):
    """
    Represent each tokenized document by the (weighted) mean of its word vectors.

    Words without a vector (out of vocabulary) are skipped; a document with
    no known word at all gets a zero vector. `weights` (e.g. IDF values) can
    give rare words more influence than frequent ones.

    Returns (matrix of shape [n_docs, dim], coverage), where coverage is the
    share of all tokens that had a vector.

    Note: models with subword information (fastText) have a vector for ANY
    word, so their coverage is always 1.0.
    """
    dim = keyed_vectors.vector_size
    matrix = np.zeros((len(docs), dim), dtype=np.float32)
    known = total = 0
    for row, doc in enumerate(docs):
        total += len(doc)
        vecs, wts = [], []
        for token in doc:
            if token in keyed_vectors:            # for fastText this is always True
                vecs.append(keyed_vectors[token])
                wts.append(1.0 if weights is None else weights.get(token, 1.0))
        known += len(vecs)
        if vecs:
            matrix[row] = np.average(np.vstack(vecs), axis=0, weights=wts)
    coverage = known / total if total else 0.0
    return matrix, coverage


def oov_rate(docs, keyed_vectors) -> float:
    """Share of tokens (not types) that have no vector in keyed_vectors."""
    total = sum(len(d) for d in docs)
    missing = sum(1 for d in docs for t in d if t not in keyed_vectors)
    return missing / total if total else 0.0
