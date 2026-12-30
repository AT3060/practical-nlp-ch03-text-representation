"""
Tests for textrep.vectorizers.

The most important tests compare our from-scratch vectorizers with
scikit-learn's: if both give exactly the same matrix, our implementation of
the formulas is right.
"""

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf

from textrep.vectorizers import (BagOfNGrams, BagOfWords, OneHotEncoder, TfidfVectorizer,
                                 build_vocabulary, ngrams, simple_tokenize)

# The book's toy corpus (Chapter 3)
TOY = ["Dog bites man.", "Man bites dog.", "Dog eats meat.", "Man eats food."]
TOY_TOKENS = [simple_tokenize(t) for t in TOY]

# A slightly bigger corpus with repeated words, to exercise counts and min_df
CORPUS = [
    "the movie was not good , the acting was not good either",
    "a good movie with good acting",
    "not a movie i would watch again",
    "the plot was thin but the acting was great",
    "great great great film",
    "",                                   # an empty document must not break anything
]
CORPUS_TOKENS = [t.split() for t in CORPUS]


def sklearn_kwargs(ngram_range=(1, 1), min_df=1):
    # Tell scikit-learn to use OUR tokens unchanged
    return dict(tokenizer=lambda d: d, preprocessor=lambda d: d, lowercase=False,
                token_pattern=None, ngram_range=ngram_range, min_df=min_df)


def test_simple_tokenize_toy_corpus():
    assert TOY_TOKENS[0] == ["dog", "bites", "man"]
    assert TOY_TOKENS[3] == ["man", "eats", "food"]


def test_ngrams_counts():
    tokens = ["a", "b", "c", "d"]
    assert ngrams(tokens, (2, 2)) == ["a b", "b c", "c d"]
    assert len(ngrams(tokens, (1, 3))) == 4 + 3 + 2
    assert ngrams(["a"], (2, 2)) == []
    with pytest.raises(ValueError):
        ngrams(tokens, (0, 1))


def test_vocabulary_of_toy_corpus_matches_book():
    vocab = build_vocabulary(TOY_TOKENS)
    assert sorted(vocab) == ["bites", "dog", "eats", "food", "man", "meat"]
    assert list(vocab.values()) == list(range(6))


def test_min_df_and_max_features():
    vocab = build_vocabulary(CORPUS_TOKENS, min_df=2)
    assert "good" in vocab and "plot" not in vocab
    top = build_vocabulary(CORPUS_TOKENS, max_features=3)
    assert len(top) == 3 and "great" in top


def test_one_hot_rows_and_oov():
    enc = OneHotEncoder().fit(TOY_TOKENS)
    matrix = enc.transform(["dog", "and", "man"])
    assert matrix.shape == (3, 6)
    assert matrix[0].sum() == 1 and matrix[2].sum() == 1
    assert matrix[1].sum() == 0                     # "and" is out of vocabulary


def test_one_hot_needs_fit():
    with pytest.raises(RuntimeError):
        OneHotEncoder().transform(["dog"])


@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2), (2, 3)])
@pytest.mark.parametrize("binary", [False, True])
def test_bag_of_ngrams_equals_sklearn(ngram_range, binary):
    ours = BagOfNGrams(ngram_range=ngram_range, binary=binary).fit_transform(CORPUS_TOKENS)
    theirs = CountVectorizer(binary=binary, **sklearn_kwargs(ngram_range)).fit(CORPUS_TOKENS)
    assert ours.shape == (len(CORPUS), len(theirs.vocabulary_))
    np.testing.assert_array_equal(ours.toarray(), theirs.transform(CORPUS_TOKENS).toarray())


def test_bag_of_words_forgets_order_but_bigrams_do_not():
    bow = BagOfWords().fit_transform(TOY_TOKENS[:2]).toarray()
    assert (bow[0] == bow[1]).all()                 # "dog bites man" == "man bites dog"
    bon = BagOfNGrams((1, 2)).fit_transform(TOY_TOKENS[:2]).toarray()
    assert not (bon[0] == bon[1]).all()


def test_unseen_words_are_ignored_at_transform_time():
    bow = BagOfWords().fit(TOY_TOKENS)
    assert bow.transform([["cat", "and", "dog"]]).toarray().sum() == 1


@pytest.mark.parametrize("ngram_range", [(1, 1), (1, 2)])
@pytest.mark.parametrize("sublinear_tf", [False, True])
@pytest.mark.parametrize("min_df", [1, 2])
def test_tfidf_equals_sklearn(ngram_range, sublinear_tf, min_df):
    ours = TfidfVectorizer(ngram_range=ngram_range, min_df=min_df,
                           sublinear_tf=sublinear_tf).fit(CORPUS_TOKENS)
    theirs = SkTfidf(sublinear_tf=sublinear_tf, **sklearn_kwargs(ngram_range, min_df)).fit(
        CORPUS_TOKENS)
    np.testing.assert_allclose(ours.idf_, theirs.idf_)
    np.testing.assert_allclose(ours.transform(CORPUS_TOKENS).toarray(),
                               theirs.transform(CORPUS_TOKENS).toarray(), atol=1e-12)


def test_tfidf_rows_have_unit_length_and_empty_doc_stays_zero():
    X = TfidfVectorizer().fit_transform(CORPUS_TOKENS).toarray()
    lengths = np.linalg.norm(X, axis=1)
    np.testing.assert_allclose(lengths[:-1], 1.0)
    assert lengths[-1] == 0


def test_book_idf_formula():
    tfidf = TfidfVectorizer(idf="book", norm=None).fit(TOY_TOKENS)
    idf = tfidf.idf_dict()
    # "dog" occurs in 3 of the 4 documents, "food" in 1 of 4
    assert idf["dog"] == pytest.approx(np.log(4 / 3))
    assert idf["food"] == pytest.approx(np.log(4 / 1))


def test_invalid_options():
    with pytest.raises(ValueError):
        TfidfVectorizer(idf="other")
    with pytest.raises(ValueError):
        TfidfVectorizer(norm="l1")
