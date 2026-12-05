---
title: "Build your own language model in Python, step by step"
description: "A hands-on tutorial: build a tiny character-level language model in about 70 lines of plain Python that counts letters in Pokémon names, then invents new ones with a seeded dice and a temperature knob."
---

# Build Your Own Language Model, Step by Step

In this tutorial you'll write a tiny language model from nothing, in about
70 lines of plain Python. You don't need numpy or anything else
installed, just Python 3.10 or newer and a text editor.

A language model plays a guessing game: given the text so far, what comes
next? PyLLM's [guessing game](concepts/how-a-model-learns.md) page uses the
same example you're about to build, guessing the next letter of a Pokémon
name. Your model will learn by counting. It reads 149 Pokémon names, keeps a
tally of which letter follows which, and then makes up new names by rolling
a weighted dice one letter at a time.

This is the first rung of PyLLM's teaching ladder, the bigram ("bi" means
two: the letter you're on and the one after it). PyLLM's own `Bigram` keeps
the same kind of table but learns it by trial and error. Yours fills it in
by counting, which is quicker to write and easier to see inside.

Make a new file called `tiny_llm.py` and build it up as you go.

## Step 1: Count Which Letter Comes Next

First, the training text: the same Pokémon names that PyLLM's bundled model
learned from. `.split()` chops the big string into a list of names
wherever there's a space or a new line.

A name has a start and an end, and the model needs to learn those too. So
before counting, each name gets a full stop stuck on both ends, and the
full stop means "edge of a name". `.bulbasaur.` tells the model that `b`
is a good way to start a name and that `r` is a good place to stop.
PyLLM's own Pokémon model uses the new line after each name for the same
job.

```python
import random
from collections import Counter, defaultdict

NAMES = """
bulbasaur ivysaur venusaur charmander charmeleon charizard squirtle wartortle
blastoise caterpie metapod butterfree weedle kakuna beedrill pidgey pidgeotto
pidgeot rattata raticate spearow fearow ekans arbok pikachu raichu sandshrew
sandslash nidoran nidorina nidoqueen nidorino nidoking clefairy clefable vulpix
ninetales jigglypuff wigglytuff zubat golbat oddish gloom vileplume paras parasect
venonat venomoth diglett dugtrio meowth persian psyduck golduck mankey primeape
growlithe arcanine poliwag poliwhirl poliwrath abra kadabra alakazam machop machoke
machamp bellsprout weepinbell victreebel tentacool tentacruel geodude graveler golem
ponyta rapidash slowpoke slowbro magnemite magneton farfetchd doduo dodrio seel
dewgong grimer muk shellder cloyster gastly haunter gengar onix drowzee hypno krabby
kingler voltorb electrode exeggcute exeggutor cubone marowak hitmonlee hitmonchan
lickitung koffing weezing rhyhorn rhydon chansey tangela kangaskhan horsea seadra
goldeen seaking staryu starmie scyther jynx electabuzz magmar pinsir tauros magikarp
gyarados lapras ditto eevee vaporeon jolteon flareon porygon omanyte omastar kabuto
kabutops aerodactyl snorlax articuno zapdos moltres dratini dragonair dragonite
mewtwo mew
""".split()

EDGE = "."


def count_next(names, size=1):
    """Count which letter comes next after every run of `size` letters."""
    counts = defaultdict(Counter)
    for name in names:
        padded = EDGE * size + name + EDGE
        for i in range(size, len(padded)):
            counts[padded[i - size : i]][padded[i]] += 1
    return counts
```

`size` is how many letters the model looks back. You'll use 1 until
Step 5. For every position in a padded name, `count_next` takes the
`size` letters just before it (the context) and adds one to the tally for
the letter that comes next. A `Counter` is a dictionary that counts things,
and `defaultdict(Counter)` hands you a fresh, empty `Counter` the first
time you look up a context it hasn't seen.

Try it:

```python
bigram = count_next(NAMES)
print(len(NAMES), "names")
print(bigram["q"])
print(bigram[EDGE].most_common(5))
```

```text
149 names
Counter({'u': 2})
[('m', 15), ('p', 15), ('s', 14), ('g', 12), ('d', 10)]
```

Only two names have a `q` in them (squirtle and nidoqueen), and both times
a `u` came next. Asking `bigram[EDGE]` what follows the edge marker tells
you how names start: `m` and `p` are the favourites.

## Step 2: Turn Counts into Chances

A tally isn't a guess yet. To roll a dice you need chances, numbers between
0 and 1 that add up to 1. Divide each count by the total and you've got
them.

```python
def chances(followers):
    """Turn follower counts into chances that add up to 1."""
    total = sum(followers.values())
    return {letter: count / total for letter, count in followers.items()}
```

Try it on the letter `z`:

```python
print(bigram["z"])
print(chances(bigram["z"]))
```

```text
Counter({'a': 3, 'u': 1, 'e': 1, 'i': 1, 'z': 1, '.': 1})
{'a': 0.375, 'u': 0.125, 'e': 0.125, 'i': 0.125, 'z': 0.125, '.': 0.125}
```

`z` turned up 8 times. Three times an `a` came next (alakazam, zapdos and
charizard), so `a` gets 3 out of 8, which is 0.375. The `.` is there
because electabuzz ends on a `z`. This little dictionary is the whole
model's opinion about what follows `z`. PyLLM's models finish every guess
with the same kind of thing: a chance for each possible next character.

## Step 3: A Temperature Knob

PyLLM has a boldness dial called [temperature](concepts/sampling.md). Below
1 the model plays it safe and picks its favourites even more often. Above
1 it gets braver and gives the rare letters more of a look-in.

You can build the same knob by squashing or stretching the counts before
turning them into chances. Raise each count to the power of
`1 / temperature`. At temperature 0.5 that squares every count, so a 3
becomes 9 while a 1 stays 1, and the leader pulls ahead. At temperature 2
it takes the square root, so a 3 shrinks to about 1.7 and the field evens
out. At temperature 1 nothing changes. PyLLM divides its scores by the
temperature, and for a counting model like this one that works out to the
same thing.

```python
def heat(followers, temperature):
    """Squash or stretch the counts: below 1 favours the leaders, above 1 evens things out."""
    return {letter: count ** (1 / temperature) for letter, count in followers.items()}
```

Try three settings on the letters after `z`, rounding so they're easier to
read:

```python
for temperature in (0.5, 1.0, 2.0):
    odds = chances(heat(bigram["z"], temperature))
    print(temperature, {letter: round(chance, 2) for letter, chance in odds.items()})
```

```text
0.5 {'a': 0.64, 'u': 0.07, 'e': 0.07, 'i': 0.07, 'z': 0.07, '.': 0.07}
1.0 {'a': 0.38, 'u': 0.12, 'e': 0.12, 'i': 0.12, 'z': 0.12, '.': 0.12}
2.0 {'a': 0.26, 'u': 0.15, 'e': 0.15, 'i': 0.15, 'z': 0.15, '.': 0.15}
```

`a` stays the favourite at every setting. The temperature changes how
far ahead of the others it is.

## Step 4: Roll the Dice, One Letter at a Time

To invent a name, start with nothing and look up the
chances for what follows the edge marker. Roll the dice to pick a letter,
stick it on the end, then look up what follows that letter. Keep going
until the dice land on the edge marker, which means the name is finished.
That loop of guess, add and guess again is how PyLLM writes too, and how
much bigger language models write as well.

```python
def make_name(counts, rng, temperature=1.0):
    """Invent one name, a letter at a time, until the model picks the edge marker."""
    size = len(next(iter(counts)))
    name = ""
    while True:
        context = (EDGE * size + name)[-size:]
        odds = chances(heat(counts[context], temperature))
        letter = rng.choices(list(odds), weights=list(odds.values()))[0]
        if letter == EDGE:
            return name
        name += letter


def dream(counts, how_many, seed=0, temperature=1.0):
    """Invent several names with a seeded dice, so every run gives the same ones."""
    rng = random.Random(seed)
    return [make_name(counts, rng, temperature) for _ in range(how_many)]
```

`make_name` works out the model's `size` from the length of any context in
the table, pads the start of the name with edge markers, and keeps the
last `size` letters as the context. `rng.choices` is Python's weighted
dice: it picks one item from a list, with each item's weight setting how
likely it is.

The dice in `dream` is a `random.Random` with a seed. A seeded dice gives
the same rolls every time you start it with the same seed, so your names
will match the ones on this page. PyLLM's command line has a `--seed` for
the same reason. Change the seed and you'll get different names.

```python
print(dream(bigram, 6, seed=1))
print(dream(bigram, 6, seed=1) == dream(bigram, 6, seed=1))
```

```text
['crore', 'abuldgr', 'pstmpizemarfrme', 'ste', 'mabeelthangrlaboragattlean', 'ra']
True
```

Some of those could pass for monsters and some are a mouthful. Now turn
the temperature knob both ways:

```python
print(dream(bigram, 6, seed=1, temperature=0.5))
print(dream(bigram, 6, seed=1, temperature=2.0))
```

```text
['sheodo', 'genggons', 'slon', 'pridsarffar', 'kash', 'piwharatha']
['cuggo', 'nbulicr', 'priwzas', 'h', 'spieeeoiee', 'bbolevorthofagnshdueastrfeyubl']
```

At 0.5 the names stick to common letter pairs and read more easily. At 2
the rare pairs get their chance and you get `spieeeoiee`.

## Step 5: Look Further Back

Your model has a short memory: it only ever sees the one letter it's on.
After a `p` it has no idea whether it's in the middle of `pikachu` or
`slowpoke`, so it can't keep a name on track for long. That's why
`mabeelthangrlaboragattlean` wanders off.

The fix is more context. `count_next` already takes a `size`, so you can
count which letter follows each pair of letters (a trigram) or each run of
three, with no new code. Here's what follows `i` on its own, and what
follows `pi`:

```python
trigram = count_next(NAMES, size=2)
print(bigram["i"].most_common(4))
print(trigram["pi"])
```

```text
[('n', 12), ('d', 9), ('t', 7), ('r', 5)]
Counter({'d': 4, 'n': 2, 'e': 1, 'k': 1, 'x': 1})
```

Knowing the `p` changes the guess: after `pi` the favourite is `d`
(pidgey and friends), and `k` for pikachu is in there too. Now dream with
two and then three letters of context, using the same seed as before:

```python
for size in (2, 3):
    names = dream(count_next(NAMES, size), 6, seed=1)
    print(size, names, [name for name in names if name in NAMES])
```

```text
2 ['clowliwrat', 'kingaskharagne', 'buter', 'see', 'omanytuffingle', 'fla'] []
3 ['cloysterpie', 'golduck', 'blastly', 'persian', 'omanyta', 'joltreebell'] ['golduck', 'persian']
```

The list at the end of each line shows which "new" names are really
Pokémon from the training list. Looking two letters back gives names that
sound much more like Pokémon. Looking three back gives great mash-ups
like `joltreebell`, but `golduck` and `persian` are copied straight from
the list. With only 149 names, most runs of three letters only ever
appeared in one name, so the model has just one way forward and ends up
reciting what it read. More context helps, but a counting model needs far
more text to fill in its tallies as the context grows.

## The Whole Program

Here's everything together, with a demo at the bottom that dreams up eight
names at each size. Save it as `tiny_llm.py` and run `python tiny_llm.py`:

<!-- tutorial:program:start -->
```python
import random
from collections import Counter, defaultdict

NAMES = """
bulbasaur ivysaur venusaur charmander charmeleon charizard squirtle wartortle
blastoise caterpie metapod butterfree weedle kakuna beedrill pidgey pidgeotto
pidgeot rattata raticate spearow fearow ekans arbok pikachu raichu sandshrew
sandslash nidoran nidorina nidoqueen nidorino nidoking clefairy clefable vulpix
ninetales jigglypuff wigglytuff zubat golbat oddish gloom vileplume paras parasect
venonat venomoth diglett dugtrio meowth persian psyduck golduck mankey primeape
growlithe arcanine poliwag poliwhirl poliwrath abra kadabra alakazam machop machoke
machamp bellsprout weepinbell victreebel tentacool tentacruel geodude graveler golem
ponyta rapidash slowpoke slowbro magnemite magneton farfetchd doduo dodrio seel
dewgong grimer muk shellder cloyster gastly haunter gengar onix drowzee hypno krabby
kingler voltorb electrode exeggcute exeggutor cubone marowak hitmonlee hitmonchan
lickitung koffing weezing rhyhorn rhydon chansey tangela kangaskhan horsea seadra
goldeen seaking staryu starmie scyther jynx electabuzz magmar pinsir tauros magikarp
gyarados lapras ditto eevee vaporeon jolteon flareon porygon omanyte omastar kabuto
kabutops aerodactyl snorlax articuno zapdos moltres dratini dragonair dragonite
mewtwo mew
""".split()

EDGE = "."


def count_next(names, size=1):
    """Count which letter comes next after every run of `size` letters."""
    counts = defaultdict(Counter)
    for name in names:
        padded = EDGE * size + name + EDGE
        for i in range(size, len(padded)):
            counts[padded[i - size : i]][padded[i]] += 1
    return counts


def chances(followers):
    """Turn follower counts into chances that add up to 1."""
    total = sum(followers.values())
    return {letter: count / total for letter, count in followers.items()}


def heat(followers, temperature):
    """Squash or stretch the counts: below 1 favours the leaders, above 1 evens things out."""
    return {letter: count ** (1 / temperature) for letter, count in followers.items()}


def make_name(counts, rng, temperature=1.0):
    """Invent one name, a letter at a time, until the model picks the edge marker."""
    size = len(next(iter(counts)))
    name = ""
    while True:
        context = (EDGE * size + name)[-size:]
        odds = chances(heat(counts[context], temperature))
        letter = rng.choices(list(odds), weights=list(odds.values()))[0]
        if letter == EDGE:
            return name
        name += letter


def dream(counts, how_many, seed=0, temperature=1.0):
    """Invent several names with a seeded dice, so every run gives the same ones."""
    rng = random.Random(seed)
    return [make_name(counts, rng, temperature) for _ in range(how_many)]


if __name__ == "__main__":
    for size in (1, 2, 3):
        names = dream(count_next(NAMES, size), 8, seed=7)
        real = [name for name in names if name in NAMES]
        print(f"Looking {size} back:", ", ".join(names))
        print(f"  copied from the list: {len(real)} of {len(names)}")
```
<!-- tutorial:program:end -->

<!-- tutorial:output:start -->
```text
Looking 1 back: ma, ve, venir, kermeme, haler, monow, r, vee
  copied from the list: 0 of 8
Looking 2 back: mer, paraticat, chu, rag, on, chops, mandew, machorio
  copied from the list: 0 of 8
Looking 3 back: mewtwo, pidgeodude, rapidgey, golduck, shell, magneton, haunter, grimer
  copied from the list: 5 of 8
```
<!-- tutorial:output:end -->

Looking one letter back, you get short, odd sounds like `kermeme` and
`monow`. Two letters back gives `paraticat` and `machorio`, which you
could believe were real. Three letters back gives `pidgeodude` and
`rapidgey`, but five of the eight are real Pokémon the model has simply
repeated.

## Make It Better

You've built a working language model, and the big idea is the same one
PyLLM uses: give every possible next character a chance, roll a dice, add
the character, and go again. What changes as you climb PyLLM's ladder is
how those chances are worked out. Here are some things to try, with the
PyLLM pages that explain each step:

- Learn the table instead of counting it. PyLLM's `Bigram` starts with a
  table of random scores and improves them by playing the guessing game:
  guess, measure how surprised it was by the right answer (the loss), work
  out which way to nudge each number (the gradient), and nudge. See
  [how a model learns](concepts/how-a-model-learns.md) and
  [the breadcrumb trail](concepts/autograd.md), which is how PyLLM works
  out every gradient automatically. You can train one with
  `uv run pyllm train --model bigram`.
- Give letters a place on a map. Your table treats every context as a
  stranger, so `pi` learns nothing from `pa`. PyLLM's `MLP` model turns
  each character into a short list of numbers called an embedding, and
  characters that behave alike end up close together. See
  [embeddings](concepts/embeddings.md).
- Look back further without the table blowing up. Your three-letter
  version already had to copy whole names. PyLLM's GPT uses attention, so
  each position can look back over earlier characters and pick out the
  ones that matter. The bundled Pokémon model can see up to 16 characters
  back. See [attention](concepts/attention.md) and
  [how a Transformer is built](concepts/transformer.md).
- Add a top-k guardrail to your dice, so only the few most likely letters
  can ever be picked. See [sampling](concepts/sampling.md).
- Read in bigger pieces than single letters. Big language models such as
  the ones behind chatbots also predict the next piece of text, but those
  pieces are tokens that are often whole words or chunks of words, and
  they learn from far more text than 149 names. See
  [tokens](concepts/tokens.md).

Or install PyLLM and compare its names with yours:
`pip install fromscratch-pyllm`, then `pyllm --seed 0`.

<!-- series:next-tutorial:start -->
## What's Next

Want to go deeper? The [PyLLM docs](index.md) explain every idea from this tutorial in more detail and show what the full project can do.

Next tutorial: [PyScheduler](https://robcox2910.github.io/pyscheduler/tutorial/): you'll build a job scheduler that starts jobs on a pretend clock, waits for the jobs they need and retries failures.

Or pick any other tutorial from the [Build It Yourself](https://robcox2910.github.io/tutorials/) page. Each one stands on its own, so you can start wherever you like.
<!-- series:next-tutorial:end -->
