---
title: "Grow your own training data: harvest, generate, grade"
description: "How PyLLM teaches a model a brand-new language with almost no examples: harvest real snippets, generate valid programs and grade the output with a real parser."
---

# When There's No Data, Grow Your Own

A language model learns from examples. But what if the thing you want to teach has almost
no examples in the world? Pebble is a brand-new language — there's no giant pile
of Pebble code to learn from. So we do something clever: we **grow our own data**
and we **measure it**. Here's the analogy: instead of foraging for wild berries
that might be poisonous, we plant our own garden where we control every seed — and
we still taste-test everything before we serve it.

Three steps: **harvest**, **generate**, **grade**.

## 1. Harvest: Gather the Real Examples That Do Exist

Pebble's documentation is full of small, hand-written code snippets. We scoop
every one of them out (the `harvest` step) — genuine, idiomatic Pebble written by
a human. There aren't many, but they're gold: they show how real Pebble *feels*.

The build script (`scripts/build_pebble_corpus.py`) looks for Pebble's docs in a
`pebble-lang` folder next to `pyllm`, or wherever `--pebble-docs PATH` points. If
the folder isn't there it stops with an error instead of quietly leaving the gold
out; pass `--no-harvest` if you really do want generated programs only.

## 2. Generate: Grow Unlimited Fresh Examples

This is the key trick. We wrote a little robot (`generator.py`) that builds Pebble
programs by rolling dice at every choice — "loop or print? add or multiply? which
variable?" — but it only ever makes moves the grammar allows. So **every program
it writes is valid by construction**. Where there was almost no data, we now have
as much as we want, and it's always correct.

## 3. Grade: Measure Quality with a Perfect Ruler

Because we *own* the Pebble toolchain (the programs that read and run Pebble
code), we have a perfect answer key. We feed a program to Pebble's own
**parser** (the part that reads code and checks it follows the rules) — the same
one the real language uses — and ask "does this parse?" Count the percentage that pass
and you have an honest, objective quality score (the `parse_rate`). No guessing,
no vibes: the parser is the judge.

## A Tiny Worked Example

Ask the trained model to continue `let `. On its own, the tiny bundled model
usually writes code that looks like Pebble but doesn't parse, and its grade is
low. With [the referee](the-referee.md) switched on, it writes, for example:

```console
$ uv run pyllm pebble --seed 1 --constrained --score --max-new-tokens 120
let result = (n + 62) % (5 - result)
let result = compute()
print(n - 56)

parse rate: 100.0% of 1 programs
```

Pebble's parser accepts it. (Parsing only checks the shape of the code, so it
doesn't mind that `n` and `compute` were never set up.) Do this for a thousand
programs and report the percentage — that's the model's grade.

## Why Does This Matter?

"Grow your own data and measure it" is a very useful idea in AI.
When you can *generate* examples and *check* them automatically, you can teach a
model almost anything — even a language that didn't exist last week.

## See Also

- [Pebble](https://robcox2910.github.io/pebble-lang/) -- the little language whose documentation snippets we harvest as training data.

## What's Next

The tiny model still writes a lot of code that doesn't parse. Next, see how to
make every program valid in [The Referee](the-referee.md).
