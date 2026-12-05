"""A friendly one-call way to make PyLLM write something.

Loading a model from disk and wiring up sampling every time would be a chore, so
this is the "just give me some text" front door: call `generate_pokemon()` to
dream up creatures, or `generate_pebble()` to write Pebble code. The trained
brain is loaded once and kept warm (cached) so the second call is instant. This
is also the door PyStack knocks on to let Pebble programs use PyLLM.
"""

from pathlib import Path

import numpy as np

from pyllm.checkpoint import load
from pyllm.data import (
    PEBBLE_CHECKPOINT,
    PEBBLE_TEMPERATURE,
    POKEMON_CHECKPOINT,
    POKEMON_TEMPERATURE,
    POKEMON_TOP_K,
)
from pyllm.generate import generate
from pyllm.models import LanguageModel
from pyllm.pebble import referee as pebble_referee
from pyllm.tokenizer import Tokenizer

_CACHE: dict[str, tuple[LanguageModel, Tokenizer]] = {}


def _load_cached(path: Path) -> tuple[LanguageModel, Tokenizer]:
    """Load a checkpoint once and remember it, so later calls are instant."""
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = load(path)
    return _CACHE[key]


def generate_pokemon(
    prompt: str = "",
    max_new_tokens: int = 60,
    temperature: float = POKEMON_TEMPERATURE,
    seed: int | None = None,
    top_k: int | None = POKEMON_TOP_K,
) -> str:
    """Dream up new Pokémon-ish names using the bundled Pokémon brain.

    The defaults roll boldly (a high temperature) but only from the few likeliest
    letters (top-k), so most names come out new instead of copied from the 149
    real ones the brain learned. Pass `temperature=0.8, top_k=None` to hear it
    mostly recite real Pokémon.
    """
    model, tokenizer = _load_cached(POKEMON_CHECKPOINT)
    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        rng=np.random.default_rng(seed),
    )


def generate_pebble(
    prompt: str = "let ",
    max_new_tokens: int = 120,
    temperature: float = PEBBLE_TEMPERATURE,
    seed: int | None = None,
    *,
    constrained: bool = False,
) -> str:
    """Write Pebble-flavoured code using the bundled Pebble brain.

    With `constrained=True` a grammar referee vetoes every illegal character, so
    what comes back is always real, parseable Pebble.
    """
    model, tokenizer = _load_cached(PEBBLE_CHECKPOINT)
    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        rng=np.random.default_rng(seed),
        referee=pebble_referee if constrained else None,
    )
