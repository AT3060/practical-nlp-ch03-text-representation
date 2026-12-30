# textrep: From One-Hot Vectors to Sentence Embeddings

[![tests](https://github.com/AT3060/practical-nlp-ch03-text-representation/actions/workflows/tests.yml/badge.svg)](https://github.com/AT3060/practical-nlp-ch03-text-representation/actions/workflows/tests.yml)

**Practical NLP series · Chapter 3.** A hands-on companion to Chapter 3 (*"Text Representation"*) of
[*Practical Natural Language Processing*](https://www.oreilly.com/library/view/practical-natural-language/9781492054047/)
(Vajjala, Majumder, Gupta & Surana, O'Reilly 2020).

Machine-learning models need numbers, not text. This project works through the chapter's ways of turning text into vectors and then asks the practical question: **which representation works best for a real task, and at what cost?**

1. **From scratch:** one-hot encoding, bag of words, bag of n-grams and TF-IDF, implemented with NumPy/SciPy and verified against scikit-learn.
2. **Word embeddings:** pre-trained GloVe, and word2vec (CBOW and SkipGram) and fastText trained on 72,500 IMDB reviews, evaluated intrinsically.
3. **Benchmark:** 10 representations on IMDB sentiment with the same classifier and splits, including doc2vec and a 2026 sentence-transformer.
4. **Visualization:** t-SNE of words, UMAP of reviews, and an export for the TensorFlow Embedding Projector.

Tokenization reuses **[`textprep`](https://github.com/AT3060/practical-nlp-ch02-text-preprocessing)**, my Chapter 2 package, installed straight from its v1.0 release with its best configuration from that project's experiment.

## What's inside

| Module | Book section | Contents |
|---|---|---|
| `textrep.vectorizers` | Basic Vectorization Approaches | `OneHotEncoder`, `BagOfWords`, `BagOfNGrams`, `TfidfVectorizer` (book and smoothed IDF), all returning SciPy sparse matrices |
| `textrep.embeddings` | Distributed Representations, Going Beyond Words | cosine similarity, nearest neighbours and analogies from scratch, (IDF-weighted) averaged document vectors, OOV rate |
| `textrep.evaluation` | (extrinsic evaluation) | Logistic Regression with C tuned on validation, McNemar's test (from `textprep`) |
| `textrep.data` | | IMDB including the 50,000 unlabelled reviews, same splits as Chapters 1–2, cached tokenization with `textprep` |

**Quality:** 44 tests with `pytest`, including docstring examples. The from-scratch vectorizers are checked to give **exactly** the same matrices as scikit-learn, and `most_similar` the same neighbours as gensim. The tests run on every push and Pull Request via **GitHub Actions**, on Python 3.11–3.13.

### Quick example

```python
from textrep import BagOfNGrams, TfidfVectorizer, simple_tokenize

docs = [simple_tokenize(t) for t in ["Dog bites man.", "Man bites dog.", "Dog eats meat.", "Man eats food."]]
TfidfVectorizer(idf="book", norm=None).fit(docs).idf_dict()
# {'bites': 0.693, 'dog': 0.288, 'eats': 0.693, 'food': 1.386, 'man': 0.288, 'meat': 1.386}

BagOfNGrams(ngram_range=(1, 2)).fit_transform(docs).shape   # (4, 14)
```

## Notebooks

| Notebook | Content |
|---|---|
| [01_vectorization_from_scratch](notebooks/01_vectorization_from_scratch.ipynb) | The book's toy corpus step by step, the weaknesses of each method, vocabulary size and sparsity on IMDB, our TF-IDF vs scikit-learn |
| [02_word_embeddings](notebooks/02_word_embeddings.ipynb) | GloVe neighbours and analogies, word2vec CBOW vs SkipGram on IMDB, Google analogy test and WordSim-353, fastText for typos and unseen words |
| [03_document_vectors_benchmark](notebooks/03_document_vectors_benchmark.ipynb) | 10 representations, one classifier, McNemar tests, accuracy vs cost |
| [04_visualizing_embeddings](notebooks/04_visualizing_embeddings.ipynb) | t-SNE of word groups (GloVe vs IMDB model), UMAP of reviews with silhouette scores, Embedding Projector export |

## Results

<!-- Filled in after running notebooks 02 and 03 -->

*Run the notebooks to fill in this section (see "How to run").*

### Key findings
<!-- 3–5 bullet points based on the results -->

## Project structure

```
practical-nlp-ch03-text-representation/
├── src/textrep/             # the package (installed with pip install -e .)
├── tests/                   # pytest tests, run by GitHub Actions
├── notebooks/               # 01 → 04, run in order
├── kaggle/run_on_kaggle.ipynb   # runs all four notebooks on Kaggle and packs the outputs
├── results/                 # result tables (.md/.json), created by notebooks 02-03
├── figures/                 # plots, created by notebooks 03-04
├── .github/workflows/       # CI: tests on every push and Pull Request
└── pyproject.toml           # package metadata and dependencies
```

## How to run

gensim publishes Windows packages for Python 3.10–3.13 only, so the project needs one of those versions. With Anaconda:

```bash
git clone https://github.com/AT3060/practical-nlp-ch03-text-representation.git
cd practical-nlp-ch03-text-representation

conda create -p ./.venv python=3.12 -y
conda activate ./.venv                 # in Git Bash first: source ~/anaconda3/etc/profile.d/conda.sh

pip install -e ".[dev,notebooks]"      # the package, textprep (from GitHub), tests, Jupyter, sentence-transformers
pytest                                 # run all tests
jupyter lab                            # then run notebooks 01 → 04
```

### …or on Kaggle

[`kaggle/run_on_kaggle.ipynb`](kaggle/run_on_kaggle.ipynb) clones this repository on a Kaggle machine, installs the package, runs notebooks 01 → 04 in fresh kernels, and packs the executed notebooks, `results/` and `figures/` into `ch03_outputs.zip`. Upload it to Kaggle, turn **Internet** on (optionally a **GPU**, used by the sentence-transformer), and use **Save & Run All**.

The first notebook downloads IMDB (about 84 MB) and tokenizes about 80,000 reviews; the tokens are cached in `data/`. Notebook 02 downloads GloVe (128 MB) and trains three embedding models; notebook 03 downloads the sentence-transformer (about 90 MB). Nothing in `data/` is committed.

## Tech stack

Python · NumPy · SciPy · scikit-learn · gensim (word2vec, fastText, doc2vec) · sentence-transformers · UMAP · t-SNE · pandas · Matplotlib · pytest · GitHub Actions

## References

Vajjala, S., Majumder, B., Gupta, A., & Surana, H. (2020). *Practical Natural Language Processing.* O'Reilly Media, Chapter 3.
Maas, A. et al. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL. (IMDB dataset)
Mikolov, T. et al. (2013). *Efficient Estimation of Word Representations in Vector Space.* (word2vec, analogy test set)
Pennington, J., Socher, R., & Manning, C. (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.
Bojanowski, P. et al. (2017). *Enriching Word Vectors with Subword Information.* TACL. (fastText)
Le, Q. & Mikolov, T. (2014). *Distributed Representations of Sentences and Documents.* ICML. (doc2vec)
Reimers, N. & Gurevych, I. (2019). *Sentence-BERT.* EMNLP. (sentence-transformers)
Finkelstein, L. et al. (2002). *Placing Search in Context: The Concept Revisited.* ACM TOIS. (WordSim-353)

The code in this repository is my own implementation; it is not copied from the book.

## License

[MIT](LICENSE)
