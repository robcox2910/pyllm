---
title: "How a language model picks the next word: temperature and top-k"
description: "How a language model turns scores into a choice with a weighted dice, and how temperature and top-k change what it writes, with real runs in Python."
---

# Sampling: How the Model Chooses What to Say Next

The model never hands you a single answer. It hands you a *score for every
possible next letter*. Turning those scores into an actual choice is called
**sampling**, and how boldly we choose changes the whole personality of the
output.

## The Dice Analogy

Think of the scores as a weighted dice: letters the model likes have bigger
sides. **Sampling** is rolling that dice.

- **Temperature** is the boldness dial.
  - `temperature = 0`: never roll — always take the single best guess. Safe, but
    it repeats itself and gets stuck.
  - `temperature = 1`: roll fairly, trusting the model's confidence.
  - `temperature > 1`: flatten the dice so even unlikely letters get a chance —
    wilder, more surprising, sometimes nonsense.
- **top-k** is a guardrail: "only allow the k most likely letters onto the dice."
  It stops the wild rolls from picking something absurd while still letting the
  model be creative among sensible options.

## A Tiny Worked Example

Scores favour `u` after `q`. At `temperature = 0.2` you'll almost always get
`qu...`. Crank it to `temperature = 1.5` and you might see `qx` or `qe` — rarer,
riskier names. `top-k = 3` keeps the surprises to the three best letters only.

## Try It Yourself

PyLLM comes with a small trained model that writes Pokémon names, one letter
at a time. Here it is at four settings (inside a copy of the repository; if
you installed with `pip`, leave out `uv run`). `--seed 0` fixes the dice
rolls, so you should see the same names as here. `--top-k 0` switches the
shortlist off.

```console
$ uv run pyllm --temperature 0 --max-new-tokens 40
dorina
nidoqueen
nidorino
nidoking
clefa

$ uv run pyllm --seed 0 --temperature 1.5 --top-k 0 --max-new-tokens 40
ndbell
victafble
vulpix
nizweepinbell
vi

$ uv run pyllm --seed 0 --temperature 3 --top-k 0 --max-new-tokens 40
oh

purasps
makhrell
koom
zubgtqatablnte

$ uv run pyllm --seed 0 --temperature 1.5 --top-k 3 --max-new-tokens 40
gen
omarowth
hyaunte
ometapod
butterfree
```

At `0` the model always takes its best guess, so it gives the same answer every
time, mostly real names it learned during training. At `1.5` it invents new ones
like `victafble` and `nizweepinbell`. At `3` with no shortlist the dice are so
flat that nonsense like `zubgtqatablnte` gets through. Adding `--top-k 3` lets
only the three best letters onto the dice, so the new names (`omarowth`,
`hyaunte`) still look like Pokémon. A name can be cut short at the end
(`clefa`, `vi`) because the model stops after 40 characters.

## The Default for Pokémon Names

This model learned its 149 names very well, so a gentle roll mostly recites
them. To choose a default, we generated names with 20 different seeds at each
setting (100 characters each) and counted how many were copies of real names
and how many passed a simple "looks like a name" check: 3 to 12 letters with
at least one vowel, no letter three times in a row, no more than three
consonants or three vowels in a row, and every pair of neighbouring letters
also found in some real Pokémon name.

| Temperature | Top-k | Copies of real names | Look like names |
| --- | --- | --- | --- |
| 0.8 | off | 92% | 93% |
| 1.5 | off | 66% | 86% |
| 2.0 | off | 32% | 69% |
| 3.0 | off | 3% | 31% |
| 3.0 | 3 | 24% | 82% |

Turning the temperature up on its own trades copies for nonsense. With the
top-3 shortlist the bold rolls stay among sensible letters, so `pyllm` and
`generate_pokemon()` use temperature 3 with top-k 3 by default. Most names come
out new, a quarter are still real ones, and some new ones are odd. Writing
Pebble code is different: it has strict rules, so `pyllm pebble` keeps its
careful default of temperature 0.7 with no shortlist.

## Why Does This Matter?

Sampling is the knob between *boring-but-correct* and *creative-but-chaotic*.
Many chatbots and other text-writing programs have a setting like this under
the hood; picking it well can be the difference between a dull answer and a
delightful one.

## What's Next

The Pokémon model learned from a list of real names. Next, see what to do when
there is almost nothing to learn from in [When There's No Data, Grow Your Own](grow-your-own-data.md).
