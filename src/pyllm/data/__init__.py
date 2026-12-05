"""Bundled training corpora and the shipped Pokémon checkpoint."""

from pathlib import Path

CORPUS_DIR = Path(__file__).parent
POKEMON_CHECKPOINT = CORPUS_DIR / "pokemon.npz"
PEBBLE_CHECKPOINT = CORPUS_DIR / "pebble.npz"

# The dice settings that suit each bundled brain. The Pokémon brain learned its
# 149 names so well that at a gentle temperature it mostly recites them, so names
# roll boldly (temperature 3) but only from the 3 likeliest letters, which keeps
# them sounding like names. Pebble code has strict rules, so it rolls carefully.
POKEMON_TEMPERATURE = 3.0
POKEMON_TOP_K = 3
PEBBLE_TEMPERATURE = 0.7


def load_corpus(name: str = "pokemon") -> str:
    """Read one of the bundled text corpora and hand back its text.

    A corpus is just a big text file we train on. The Pokémon one is a list of
    real Pokémon names -- small enough to train on a laptop in minutes, but full
    of the sounds and shapes that make a name feel Pokémon-ish, so the model can
    learn to dream up new ones.
    """
    return (CORPUS_DIR / f"{name}_corpus.txt").read_text(encoding="utf-8")
