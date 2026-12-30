"""Tests for textrep.data that need no download."""

from textprep import Pipeline
from textprep.resources import ensure_nltk_data

from textrep.data import TEXTPREP_CONFIG


def test_textprep_config_is_the_chapter2_winner():
    ensure_nltk_data("punkt_tab")
    pipe = Pipeline.from_dict(TEXTPREP_CONFIG)
    assert pipe.describe() == "clean -> nltk tokens -> lowercase -> -punctuation"
    assert pipe.process("A <b>GREAT</b> film, isn't it?<br />10/10!") == [
        "a", "great", "film", "is", "n't", "it", "10/10"]
