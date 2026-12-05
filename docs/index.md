---
title: "Build your own GPT from scratch in Python"
description: "A small GPT-style language model built from scratch in Python and NumPy: autograd, attention, a Transformer, a tokenizer, training and sampling."
---

# PyLLM: Build your own GPT from scratch in Python

An educational large language model built from scratch in Python.

A language model is a program that has read lots of text and learned to
guess what comes next, one small piece at a time. Many chatbots today are built
on very large ones (that is the "large" in large language model). PyLLM's models
are tiny, so you can read every line and train one on your own computer.

Part of the "from scratch in Python" series. Built step by step with
test-driven development (TDD: write a failing test first, then the code that
makes it pass), and every concept is explained with analogies a 12-year-old
can follow. The only dependency is numpy (a library for fast maths on big
grids of numbers) — the autograd engine, neural-net
layers, attention, the Transformer, the tokenizer, the optimizer, the training
loop, and sampling are all ours.

## Install

```bash
pip install fromscratch-pyllm
```

Or get the whole series at once with `pip install fromscratch-pystack`. To read the code or run the tests, clone it from [GitHub](https://github.com/robcox2910/pyllm).

## Quick Start

To run the commands on this page from a copy of the code, you need
[uv](https://docs.astral.sh/uv/getting-started/installation/), the tool this
project uses to manage Python packages:

```bash
git clone https://github.com/robcox2910/pyllm.git
cd pyllm
uv sync --all-extras
uv run pytest
```

If you installed with `pip` instead, leave out `uv run` and type `pyllm ...`
directly.

## Dream up new Pokémon (generates instantly)

PyLLM ships with a tiny pre-trained GPT, so it starts writing Pokémon names
the moment you launch it, with no training wait:

```console
$ uv run pyllm --seed 1 --max-new-tokens 40
goltortle
blat
oddish
glytuf
zubaute
ira
```

`oddish` is a real Pokémon; the others are new. (`ira` may be a longer name cut
short, because the model stopped after 40 characters.)

The model learned its 149 training names so well that, rolled gently, it
mostly recites them. So by default it rolls boldly (`--temperature 3`) but
only from the 3 likeliest next letters (`--top-k 3`). Over 20 seeds, about 1 name
in 4 is still a real Pokémon, and some new ones come out odd (`siliwhihih`).
Turn the dial down and switch the shortlist off (`--top-k 0`) to hear it recite:

```console
$ uv run pyllm --seed 0 --temperature 0.8 --top-k 0 --max-new-tokens 40
machop
machoke
machamp
bellsprout
weepin
```

`--temperature` is the boldness dial (0 = safe and always the same, higher =
wilder), and `--top-k` is the guardrail (see [Sampling](concepts/sampling.md)). Start from
a prompt with `--prompt "pi"`. From Python, `generate_pokemon()` uses the same
defaults.

## Train your own model

Pick a rung on the teaching ladder (`bigram`, `mlp`, or `gpt`) and point it at
any text file (defaults to the bundled Pokémon corpus):

```console
$ uv run pyllm train --model gpt --steps 2000 --seed 0 --out mine.npz
step 0: loss 3.4070
...
final loss 0.2996; saved checkpoint to mine.npz

$ uv run pyllm --checkpoint mine.npz --max-new-tokens 60
```

## The flagship: teach PyLLM to write Pebble

There's no corpus of [Pebble](https://github.com/robcox2910/pebble-lang) code in
the wild — so we *grow our own*. A generator emits **random-but-provably-valid**
Pebble ASTs (abstract syntax trees: the tree shape a parser turns code into;
100% parse under Pebble's own parser), a harvester scrapes real
snippets from Pebble's docs, and — because we own the language toolchain — we
**grade** the trained model by running its output back through Pebble's real
parser and reporting what percentage parses:

```console
$ uv run pyllm pebble --seed 7 --temperature 0.5 --score
let total = n * (5 + n)
        let a = 6
    }
    let a = result * (6 - result)
...
parse rate: 0.0% of 1 programs
```

The bundled checkpoint is *tiny* (a small GPT that reads one character at a time), so it writes
Pebble-*flavoured* code and only some of it parses — and that's the whole point:
the parser is an honest, objective judge, so you can watch the score go up as you
train longer or bigger.

### Call in the referee: always-valid Pebble

Add `--constrained` and a from-scratch grammar **referee** vetoes every character
that would break Pebble's rules, so the model rolls again until it picks a legal
one. Same tiny brain — but now every program it returns parses:

```console
$ uv run pyllm pebble --seed 7 --constrained --score
let total = result + j * 3

parse rate: 100.0% of 1 programs
```

From Python: `generate_pebble(constrained=True)`. See
[The referee](concepts/the-referee.md).

Grow a fresh synthetic corpus with `uv run pyllm gen-corpus`. Live scoring needs
the optional `fromscratch-pebble` dependency (`uv sync --all-extras`); generation and
training work without it. See [When there's no data, grow your own](concepts/grow-your-own-data.md).

## See how text becomes tokens

```console
$ uv run pyllm tokenize --text "pika"
'p' -> 16
'i' -> 9
'k' -> 11
'a' -> 1
```

## The teaching ladder

Each rung is a real, trainable language model that fixes a weakness of the one
below it, so you feel *why* each idea exists:

1. **Bigram** — "what character usually comes next?" A lookup table.
2. **MLP** (multi-layer perceptron) — a small neural net over the last few
   characters (embeddings + a hidden layer).
3. **GPT** (generative pre-trained transformer) — stacked Transformer blocks (multi-head attention + feed-forward +
   LayerNorm + residuals) with positional information. The real thing.

## Learn the ideas

Kid-friendly explanations live in the [concept pages](concepts/README.md):
the breadcrumb trail (autograd), tokens, embeddings, attention, how a Transformer
is built, how a model learns, sampling, the referee, and — the flagship lesson —
growing your own data. Start with
[the breadcrumb trail](concepts/autograd.md) and read them in order.

Want to build one yourself first? The
[step-by-step tutorial](tutorial.md) has you write a tiny language model
in about 70 lines of plain Python. It counts which letter follows which
in Pokémon names, then invents new names one letter at a time, with a
temperature knob and a look at what more context does.

## Developing alongside a sibling

PyLLM uses a released version of [Pebble](https://github.com/robcox2910/pebble-lang)
from PyPI (`fromscratch-pebble`, the optional `pebble` extra). To try an
unreleased Pebble change, install your local checkout over the released one:

```bash
uv pip install -e ../pebble-lang
uv run --no-sync pytest
```

Use `uv run --no-sync` while you do this: a plain `uv run` (like `uv sync`)
puts the released version back, which is how you undo the override.

## Releasing

1. Merge the change to `main`.
2. Release it: `gh release create vX.Y.Z --target main --generate-notes`
   (or push a `vX.Y.Z` tag); the release workflow publishes it to PyPI.
   A change to the public API bumps the minor version (`v0.1.0` → `v0.2.0`);
   anything else bumps the patch (`v0.1.0` → `v0.1.1`).
3. Projects that use PyLLM (like [PyStack](https://github.com/robcox2910/pystack))
   upgrade by raising their `fromscratch-pyllm>=X.Y.Z` floor and running
   `uv lock --upgrade-package fromscratch-pyllm`, in a pull request so CI checks the pair.

## PyLLM inside PyStack

PyLLM is **the brain** of a family of educational projects, each building a real
system from scratch to teach how it works. They're tied together by
**[PyStack](https://github.com/robcox2910/pystack)**, where a Pebble program can
even `import "llm"` and ask PyLLM to write more code.

Once PyLLM is installed as a PyStack plugin, any Pebble program can call it:

```pebble
import "llm"
let code = llm_generate("a function that adds two numbers")
print(code)
```
