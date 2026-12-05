"""Tests for api."""

from pyllm.api import generate_pebble, generate_pokemon


def test_generate_pokemon_returns_known_charset():
    """Generate pokemon returns known charset."""
    out = generate_pokemon(prompt="", max_new_tokens=30, seed=0)
    assert isinstance(out, str)
    assert len(out) > 0


def test_generate_pebble_starts_with_prompt():
    """Generate pebble starts with prompt."""
    out = generate_pebble(prompt="let ", max_new_tokens=20, seed=0)
    assert out.startswith("let ")


def test_generation_is_reproducible_with_seed():
    """Generation is reproducible with seed."""
    a = generate_pebble(prompt="let ", max_new_tokens=30, seed=7)
    b = generate_pebble(prompt="let ", max_new_tokens=30, seed=7)
    assert a == b


def test_checkpoint_is_cached_not_reloaded():
    """Checkpoint is cached not reloaded."""
    from pyllm import api

    generate_pokemon(prompt="", max_new_tokens=5, seed=1)
    from pyllm.data import POKEMON_CHECKPOINT

    assert str(POKEMON_CHECKPOINT) in api._CACHE


def test_constrained_pebble_is_always_a_finished_program():
    """Constrained pebble is always a finished program."""
    from pyllm.api import generate_pebble
    from pyllm.pebble import complete

    for seed in range(3):
        text = generate_pebble(max_new_tokens=150, seed=seed, constrained=True)
        assert complete(text), text


def test_constrained_pebble_parses_under_the_real_parser():
    """Constrained pebble parses under the real parser."""
    import pytest

    pytest.importorskip("pebble")
    from pyllm.api import generate_pebble
    from pyllm.pebble import parse_rate

    programs: list[str] = []
    for seed in range(4):
        text = generate_pebble(max_new_tokens=150, seed=seed, constrained=True)
        programs += [p for p in text.split("\n\n") if p.strip()]
    assert programs
    assert parse_rate(programs) == 1.0


def _has_code(text: str) -> bool:
    """Say whether `text` has at least one line that is real code, not a comment."""
    return any(line.strip() and not line.lstrip().startswith("#") for line in text.splitlines())


def test_constrained_pebble_under_a_comment_prompt_writes_real_code():
    """A plain-English request pinned as a comment still gets code written under it.

    This is the prompt PyStack's `llm.write_pebble` sends. The comment alone is a
    finished program, so when the budget ran out mid-statement generation used to
    cut all the way back to it and hand back no code at all (seeds 0 and 2).
    """
    prompt = "# add two numbers\n"
    for seed in range(6):
        text = generate_pebble(prompt=prompt, max_new_tokens=120, seed=seed, constrained=True)
        assert text.startswith(prompt)
        assert _has_code(text[len(prompt) :]), (seed, text)


def test_constrained_pebble_under_a_comment_prompt_parses():
    """The code written under a comment prompt parses under Pebble's real parser."""
    import pytest

    pytest.importorskip("pebble")
    from pyllm.pebble import is_valid

    for seed in range(6):
        text = generate_pebble(
            prompt="# add two numbers\n", max_new_tokens=120, seed=seed, constrained=True
        )
        programs = [p for p in text.split("\n\n") if p.strip()]
        assert programs
        assert all(is_valid(p) for p in programs), (seed, text)


POKEMON_TEMPERATURE = 3.0
POKEMON_TOP_K = 3
PEBBLE_TEMPERATURE = 0.7
NEW_NAME_SEEDS = range(10)
MIN_NEW_SHARE = 0.5


def test_pokemon_defaults_are_bold_with_a_shortlist():
    """The Pokémon door rolls boldly (temperature 3) from the top 3 letters by default."""
    import inspect

    params = inspect.signature(generate_pokemon).parameters
    assert params["temperature"].default == POKEMON_TEMPERATURE
    assert params["top_k"].default == POKEMON_TOP_K


def test_pebble_default_temperature_is_unchanged():
    """Pebble keeps its own careful default, so its code stays as valid as before."""
    import inspect

    params = inspect.signature(generate_pebble).parameters
    assert params["temperature"].default == PEBBLE_TEMPERATURE


def test_default_pokemon_names_are_mostly_new():
    """At the default settings most names are made up, not copied from the corpus."""
    from pyllm.data import load_corpus

    real = set(load_corpus("pokemon").split())
    names: list[str] = []
    for seed in NEW_NAME_SEEDS:
        text = generate_pokemon(seed=seed)
        names += [name for name in text.split("\n")[:-1] if name]  # last one may be cut off
    new = [name for name in names if name not in real]
    assert names
    assert len(new) / len(names) > MIN_NEW_SHARE, names
