"""
vectorizers.py - the book's "Basic Vectorization Approaches", written from scratch.

All four approaches share one idea (book, Chapter 3): build a VOCABULARY V of
the corpus, give every word an index 0 ... |V|-1, and describe a text by a
vector whose dimensions are those words.

    OneHotEncoder    each WORD   -> a |V|-dimensional vector with a single 1
    BagOfWords       each TEXT   -> how often every vocabulary word occurs
    BagOfNGrams      each TEXT   -> the same, but the "words" are n-grams
                                    (sequences of n tokens), so some word
                                    order survives
    TfidfVectorizer  each TEXT   -> bag of n-grams, re-weighted so that words
                                    that occur in every text count less

Inputs are TOKENIZED texts: a list of documents, each a list of tokens. This
keeps tokenization (Chapter 2) separate from representation (Chapter 3).

Text vectors are stored as SciPy CSR sparse matrices: on IMDB a document uses
a few hundred of several hundred thousand dimensions, so storing all the zeros
would need tens of gigabytes. The tests check that every vectorizer gives
exactly the same numbers as its scikit-learn counterpart.
"""

import re
from collections import Counter

import numpy as np
from scipy import sparse


def simple_tokenize(text: str) -> list:
    """
    Lowercase and keep only runs of letters/digits - enough for the toy corpus.
    (For real data we use the Chapter 2 package `textprep`.)

    >>> simple_tokenize("Dog bites man.")
    ['dog', 'bites', 'man']
    """
    return re.findall(r"\w+", text.lower())


def ngrams(tokens: list, n_range=(1, 1)) -> list:
    """
    All n-grams of a token list for n in n_range (inclusive), joined with spaces.

    >>> ngrams(["dog", "bites", "man"], (1, 2))
    ['dog', 'bites', 'man', 'dog bites', 'bites man']
    """
    low, high = n_range
    if low < 1 or high < low:
        raise ValueError(f"invalid n_range {n_range}")
    grams = []
    for n in range(low, high + 1):
        grams.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return grams


def build_vocabulary(docs, n_range=(1, 1), min_df: int = 1, max_features: int = None) -> dict:
    """
    Map every n-gram that occurs in at least `min_df` documents to an index.

    Indices follow ALPHABETICAL order, like scikit-learn, so results are
    reproducible and comparable. With max_features, only the most frequent
    n-grams (by total count, ties broken alphabetically) are kept.

    >>> build_vocabulary([["dog", "bites", "man"], ["man", "bites", "dog"]])
    {'bites': 0, 'dog': 1, 'man': 2}
    """
    doc_freq, total = Counter(), Counter()
    for doc in docs:
        grams = ngrams(doc, n_range)
        total.update(grams)
        doc_freq.update(set(grams))           # set(): count each n-gram once per document
    terms = [t for t, df in doc_freq.items() if df >= min_df]
    if max_features is not None and len(terms) > max_features:
        terms = sorted(terms, key=lambda t: (-total[t], t))[:max_features]
    return {term: i for i, term in enumerate(sorted(terms))}


class OneHotEncoder:
    """
    One-hot encoding (book, Chapter 3): every word is a vector of length |V|
    with a 1 at the word's index and 0 everywhere else. A text becomes a
    MATRIX with one row per token.

    Words that were not seen during fit() are out-of-vocabulary (OOV) and get
    an all-zero row - one of the weaknesses the book lists.

    >>> enc = OneHotEncoder().fit([["dog", "bites", "man"]])
    >>> enc.transform(["man", "bites", "cat"]).tolist()
    [[0, 0, 1], [1, 0, 0], [0, 0, 0]]
    """

    def __init__(self):
        self.vocabulary_ = None

    def fit(self, docs):
        self.vocabulary_ = build_vocabulary(docs)
        return self

    def transform(self, doc: list) -> np.ndarray:
        if self.vocabulary_ is None:
            raise RuntimeError("call fit() first")
        matrix = np.zeros((len(doc), len(self.vocabulary_)), dtype=int)
        for row, token in enumerate(doc):
            index = self.vocabulary_.get(token)
            if index is not None:              # OOV tokens stay all-zero
                matrix[row, index] = 1
        return matrix


class BagOfNGrams:
    """
    Bag of n-grams (book, Chapter 3): count how often each n-gram of the
    vocabulary occurs in a text. ngram_range=(1, 1) is the classic bag of
    words; (1, 2) adds bigrams such as "not good", which keep a little word
    order.

    binary=True records only presence (0/1) instead of counts - the book's
    variant for tasks where frequency matters less than occurrence.

    >>> bon = BagOfNGrams(ngram_range=(1, 2)).fit([["dog", "bites", "man"]])
    >>> sorted(bon.vocabulary_)
    ['bites', 'bites man', 'dog', 'dog bites', 'man']
    >>> bon.transform([["man", "bites", "dog"]]).toarray().tolist()
    [[1, 0, 1, 0, 1]]
    """

    def __init__(self, ngram_range=(1, 1), binary: bool = False, min_df: int = 1,
                 max_features: int = None):
        self.ngram_range = tuple(ngram_range)
        self.binary = binary
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary_ = None

    def fit(self, docs):
        self.vocabulary_ = build_vocabulary(docs, self.ngram_range, self.min_df,
                                            self.max_features)
        return self

    def _counts(self, docs) -> sparse.csr_matrix:
        """Build the CSR matrix directly: for each document, its column indices and counts."""
        if self.vocabulary_ is None:
            raise RuntimeError("call fit() first")
        indptr, indices, values = [0], [], []
        for doc in docs:
            counts = Counter(g for g in ngrams(doc, self.ngram_range) if g in self.vocabulary_)
            for gram, count in counts.items():
                indices.append(self.vocabulary_[gram])
                values.append(count)
            indptr.append(len(indices))
        matrix = sparse.csr_matrix(
            (np.array(values, dtype=np.int64), np.array(indices, dtype=np.int64), indptr),
            shape=(len(indptr) - 1, len(self.vocabulary_)))
        matrix.sort_indices()                  # canonical order, like scikit-learn
        return matrix

    def transform(self, docs) -> sparse.csr_matrix:
        matrix = self._counts(docs)
        if self.binary:
            matrix.data[:] = 1
        return matrix

    def fit_transform(self, docs) -> sparse.csr_matrix:
        docs = list(docs)
        return self.fit(docs).transform(docs)

    def get_feature_names(self) -> list:
        return sorted(self.vocabulary_, key=self.vocabulary_.get)


class BagOfWords(BagOfNGrams):
    """
    Bag of words = bag of n-grams with n = 1.

    >>> bow = BagOfWords().fit([["dog", "bites", "man"], ["man", "bites", "dog"]])
    >>> bow.transform([["dog", "bites", "man"], ["man", "bites", "dog"]]).toarray().tolist()
    [[1, 1, 1], [1, 1, 1]]

    Both texts get the SAME vector: bag of words forgets word order.
    """

    def __init__(self, binary: bool = False, min_df: int = 1, max_features: int = None):
        super().__init__((1, 1), binary, min_df, max_features)


class TfidfVectorizer(BagOfNGrams):
    """
    TF-IDF (book, Chapter 3): weight term t in document d by

        TF(t, d) * IDF(t)

    TF  = how often t occurs in d (raw count; or 1 + log(count) with sublinear_tf).
    IDF = how RARE t is across the N training documents. Two formulas:

        idf="book"   IDF(t) = log(N / df(t))                   (as printed in the book)
        idf="smooth" IDF(t) = log((1 + N) / (1 + df(t))) + 1   (scikit-learn's default)

    df(t) is the number of documents containing t. The smooth version never
    divides by zero and never gives a word weight 0 just because it occurs in
    every document. Finally each document vector is scaled to length 1
    (norm="l2"), so long and short reviews become comparable.

    >>> docs = [["dog", "bites", "man"], ["man", "bites", "dog"], ["dog", "eats", "meat"]]
    >>> tfidf = TfidfVectorizer(idf="book", norm=None).fit(docs)
    >>> {t: round(w, 3) for t, w in tfidf.idf_dict().items()}
    {'bites': 0.405, 'dog': 0.0, 'eats': 1.099, 'man': 0.405, 'meat': 1.099}
    """

    def __init__(self, ngram_range=(1, 1), min_df: int = 1, max_features: int = None,
                 idf: str = "smooth", sublinear_tf: bool = False, norm: str = "l2"):
        super().__init__(ngram_range, False, min_df, max_features)
        if idf not in ("smooth", "book"):
            raise ValueError("idf must be 'smooth' or 'book'")
        if norm not in ("l2", None):
            raise ValueError("norm must be 'l2' or None")
        self.idf = idf
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.idf_ = None

    def fit(self, docs):
        docs = list(docs)
        super().fit(docs)
        counts = self._counts(docs)
        n_docs = counts.shape[0]
        # df(t) = number of documents with a non-zero count in column t
        df = np.bincount(counts.indices, minlength=counts.shape[1]).astype(float)
        if self.idf == "smooth":
            self.idf_ = np.log((1 + n_docs) / (1 + df)) + 1
        else:
            self.idf_ = np.log(n_docs / df)
        return self

    def transform(self, docs) -> sparse.csr_matrix:
        if self.idf_ is None:
            raise RuntimeError("call fit() first")
        matrix = self._counts(docs).astype(float)
        if self.sublinear_tf:
            np.log(matrix.data, out=matrix.data)
            matrix.data += 1
        matrix = matrix @ sparse.diags(self.idf_)          # multiply column t by IDF(t)
        matrix = sparse.csr_matrix(matrix)
        if self.norm == "l2":
            lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
            lengths[lengths == 0] = 1                       # empty documents stay zero
            matrix = sparse.diags(1 / lengths) @ matrix
        matrix = sparse.csr_matrix(matrix)
        matrix.sort_indices()
        return matrix

    def idf_dict(self) -> dict:
        """IDF value of every vocabulary term, in alphabetical order."""
        return {term: float(self.idf_[i]) for term, i in sorted(self.vocabulary_.items())}
