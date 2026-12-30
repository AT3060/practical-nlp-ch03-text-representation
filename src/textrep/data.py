"""
data.py - the IMDB Large Movie Review Dataset, the book's sentiment dataset.

Two parts of the dataset are used:

* the 50,000 LABELLED reviews, split exactly as in my Chapter 1 and 2
  projects, so all results are comparable:
      train       90% of the 25,000 official training reviews  (22,500)
      validation  the other 10%                                   (2,500)
      test        a fixed, balanced sample of 5,000 official test reviews
* the 50,000 UNLABELLED reviews that come with the dataset. Word embeddings
  need lots of text but no labels, so word2vec, fastText and doc2vec are
  trained on train + unlabelled (72,500 reviews). Validation and test
  reviews are never used for training anything.

Tokenization uses my Chapter 2 package `textprep` with its best configuration
from that project's experiment ("03_no_punctuation": clean HTML/Unicode ->
NLTK tokens -> lowercase -> drop punctuation). Tokenized splits are cached in
data/tokens/, because tokenizing 80,000 reviews takes several minutes.
"""

import gzip
import tarfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

# src/textrep/data.py -> parents[2] = project root (works with pip install -e .)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

IMDB_URL = "http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"  # as in the book
HF_MIRROR = "stanfordnlp/imdb"
VALIDATION_SHARE = 0.10
EVAL_TEST_SIZE = 5000
RANDOM_STATE = 42

# The pre-processing that won the Chapter 2 experiment
TEXTPREP_CONFIG = {"name": "03_no_punctuation", "clean": True, "tokenizer": "nltk",
                   "lowercase": True, "remove_punctuation": True, "stopwords": "keep",
                   "normalizer": "none"}


def _download_from_stanford(attempts: int = 3) -> dict:
    """Download the archive (~84 MB) and read train, test and unlabelled reviews."""
    archive = DATA_DIR / "aclImdb_v1.tar.gz"
    for attempt in range(1, attempts + 1):
        try:
            print(f"Downloading {IMDB_URL} (about 84 MB), attempt {attempt}/{attempts} ...")
            urllib.request.urlretrieve(IMDB_URL, archive)
            break
        except Exception as error:
            print(f"  failed: {error}")
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)

    rows = {"train": [], "test": [], "unsup": []}
    # Paths look like aclImdb/train/pos/0_9.txt (id_rating.txt) or aclImdb/train/unsup/0_0.txt.
    # We read them in archive order, exactly like the Chapter 2 project, so that
    # train_test_split below produces the very same splits.
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if not (member.isfile() and len(parts) == 4 and parts[3].endswith(".txt")):
                continue
            text = None
            if parts[1] in ("train", "test") and parts[2] in ("pos", "neg"):
                text = tar.extractfile(member).read().decode("utf-8")
                rating = int(parts[3].rsplit("_", 1)[1].split(".")[0])
                rows[parts[1]].append({"text": text, "label": 1 if parts[2] == "pos" else 0,
                                       "rating": rating})
            elif parts[1] == "train" and parts[2] == "unsup":
                text = tar.extractfile(member).read().decode("utf-8")
                rows["unsup"].append({"text": text})
    archive.unlink()
    return {name: pd.DataFrame(r) for name, r in rows.items()}


def _download_from_hf_mirror() -> dict:
    """Fallback: the same reviews from the Hugging Face Hub (no star ratings there)."""
    from datasets import load_dataset

    print(f"Downloading the mirror '{HF_MIRROR}' from the Hugging Face Hub ...")
    hf = load_dataset(HF_MIRROR)
    frames = {}
    for ours, theirs in (("train", "train"), ("test", "test")):
        df = hf[theirs].to_pandas()[["text", "label"]]
        df["rating"] = pd.NA
        frames[ours] = df
    frames["unsup"] = hf["unsupervised"].to_pandas()[["text"]]
    return frames


def _ensure_raw_csvs() -> None:
    paths = {name: DATA_DIR / f"imdb_raw_{name}.csv" for name in ("train", "test", "unsup")}
    if all(p.exists() for p in paths.values()):
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        frames = _download_from_stanford()
    except Exception as error:
        print(f"Stanford download failed ({error}). Trying the mirror ...")
        frames = _download_from_hf_mirror()
    for name, path in paths.items():
        frames[name].to_csv(path, index=False)
    print(f"Saved a local copy to: {DATA_DIR}")


def load_imdb() -> dict:
    """
    Return {"train", "validation", "test", "unlabelled"} as DataFrames with RAW text.

    The labelled splits have the columns text, label (0 = negative,
    1 = positive) and rating; "unlabelled" has only text.
    """
    from sklearn.model_selection import train_test_split

    _ensure_raw_csvs()
    read = dict(keep_default_na=False, na_values={"rating": [""]})
    full_train = pd.read_csv(DATA_DIR / "imdb_raw_train.csv", **read)
    full_test = pd.read_csv(DATA_DIR / "imdb_raw_test.csv", **read)
    unlabelled = pd.read_csv(DATA_DIR / "imdb_raw_unsup.csv", keep_default_na=False)

    train, val = train_test_split(full_train, test_size=VALIDATION_SHARE,
                                  stratify=full_train["label"], random_state=RANDOM_STATE)
    test, _ = train_test_split(full_test, train_size=EVAL_TEST_SIZE,
                               stratify=full_test["label"], random_state=RANDOM_STATE)
    return {"train": train.reset_index(drop=True),
            "validation": val.reset_index(drop=True),
            "test": test.reset_index(drop=True),
            "unlabelled": unlabelled.reset_index(drop=True)}


def tokenize_splits(data: dict, progress: bool = True) -> dict:
    """
    Tokenize every split with textprep (config 03_no_punctuation), using a cache.

    Returns {split: list of token lists}. The cache files in data/tokens/ hold
    one review per line, tokens separated by spaces (tokens never contain
    spaces or line breaks). Delete the folder to re-tokenize.
    """
    from textprep import Pipeline
    from textprep.resources import ensure_nltk_data

    ensure_nltk_data("punkt_tab")          # NLTK's tokenizer data (downloaded once)
    cache_dir = DATA_DIR / "tokens"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline.from_dict(TEXTPREP_CONFIG)
    tokens = {}
    for split, df in data.items():
        path = cache_dir / f"{split}.txt.gz"
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                lines = f.read().split("\n")[:-1]          # the file ends with a newline
        else:
            lines = pipe.process_many(df["text"], as_strings=True, progress=progress)
            # Safety: a line break inside a token would shift every later review
            lines = [" ".join(line.split()) for line in lines]
            with gzip.open(path, "wt", encoding="utf-8") as f:
                f.write("".join(line + "\n" for line in lines))
        if len(lines) != len(df):
            raise RuntimeError(f"cache {path} has {len(lines)} lines for {len(df)} reviews - "
                               "delete data/tokens/ and run again")
        tokens[split] = [line.split() for line in lines]
    return tokens
