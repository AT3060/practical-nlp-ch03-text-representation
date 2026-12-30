"""
textrep - text representation, from one-hot vectors to sentence embeddings.

Companion project to Chapter 3 ("Text Representation") of
*Practical Natural Language Processing* (Vajjala et al., O'Reilly 2020).

The package follows the chapter's structure:

    textrep.vectorizers  -> "Basic Vectorization Approaches", written from scratch
                            with NumPy/SciPy: one-hot encoding, bag of words,
                            bag of n-grams, TF-IDF
    textrep.embeddings   -> "Distributed Representations": cosine similarity,
                            nearest neighbours, and "going beyond words" by
                            averaging word vectors into document vectors
    textrep.evaluation   -> comparing representations on one downstream task
    textrep.data         -> IMDB (the book's sentiment dataset), tokenized with
                            my Chapter 2 package `textprep`

Typical use:

    >>> from textrep import TfidfVectorizer
    >>> docs = [["dog", "bites", "man"], ["man", "bites", "dog"], ["dog", "eats", "meat"]]
    >>> X = TfidfVectorizer().fit_transform(docs)
    >>> X.shape
    (3, 5)
"""

from textrep.vectorizers import (BagOfNGrams, BagOfWords, OneHotEncoder, TfidfVectorizer,
                                 simple_tokenize)
from textrep.embeddings import cosine_similarity, document_vectors, most_similar

__version__ = "0.1.0"
__all__ = ["OneHotEncoder", "BagOfWords", "BagOfNGrams", "TfidfVectorizer", "simple_tokenize",
           "cosine_similarity", "most_similar", "document_vectors"]
