---
title: "Build your own GPT from scratch in Python"
description: "A small GPT-style language model built from scratch in Python and NumPy: autograd, attention, a Transformer, a tokenizer, training and sampling."
---

# PyLLM: Build Your Own GPT from Scratch in Python

A language model is a program that has read lots of text and learned to guess
what comes next, one small piece at a time, like a friend who can finish your
sentences. PyLLM builds a tiny one from scratch in Python, small enough to read
every line and train on your own computer.

## What You'll Learn

- How a network learns from its mistakes by following a trail of breadcrumbs
  backwards (autograd).
- How text becomes numbers (tokens) and numbers get meaning (embeddings).
- How attention and the Transformer let a model look back at what it has read.
- How training works: guess, measure the surprise, nudge the weights, repeat.
- How the model picks what to write next, and how a grammar referee keeps
  generated code valid.

The only dependency is numpy (a library for fast maths on big grids of
numbers). The autograd engine, neural-net layers, attention, the Transformer,
the tokeniser, the optimiser, the training loop and sampling are all written
here, test first.

## Where to Start

1. Build a tiny name-inventing model yourself in the
   [tutorial](tutorial.md), in about 70 lines of plain Python.
2. Then read the first concept page,
   [the breadcrumb trail (autograd)](concepts/autograd.md).
3. Then follow the menu in order; each page ends with a link to the next.

## Install

You need Python 3.14 or newer.

```bash
pip install fromscratch-pyllm
pyllm --seed 1
```

That writes a few made-up Pokémon names. To score generated Pebble code with
Pebble's real parser, install the optional extra too:
`pip install "fromscratch-pyllm[pebble]"`. Or get the whole series at once with
`pip install fromscratch-pystack`.

To read the code or run the tests, clone it from
[GitHub](https://github.com/robcox2910/pyllm). You'll need
[uv](https://docs.astral.sh/uv/getting-started/installation/), the tool this
project uses to manage Python packages:

```bash
git clone https://github.com/robcox2910/pyllm.git
cd pyllm
uv sync --all-extras
uv run pytest
```

The commands on this page are written for a clone (`uv run pyllm ...`). If you
installed with `pip`, leave out `uv run` and type `pyllm ...` directly.

## Dream Up New Pokémon (Generates Instantly)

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

## Train Your Own Model

Pick a rung on the teaching ladder (`bigram`, `mlp`, or `gpt`) and point it at
any text file (defaults to the bundled Pokémon corpus):

```console
$ uv run pyllm train --model gpt --steps 2000 --seed 0 --out mine.npz
step 0: loss 3.4070
...
final loss 0.2996; saved checkpoint to mine.npz

$ uv run pyllm --checkpoint mine.npz --max-new-tokens 60 --seed 1
moltres
dratini
dragonair
drang
nidragonair
dragonite
mewtwo
```

Training takes a few minutes on a laptop. Your model uses the same bold
default dice as the bundled one (`--temperature 3 --top-k 3`); `drang` and
`nidragonair` are new.

## The Flagship: Teach PyLLM to Write Pebble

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

### Call in the Referee: Always-Valid Pebble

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

## See How Text Becomes Tokens

```console
$ uv run pyllm tokenize --text "pika"
'p' -> 16
'i' -> 9
'k' -> 11
'a' -> 1
```

## The Teaching Ladder

Each rung is a real, trainable language model that fixes a weakness of the one
below it, so you feel *why* each idea exists:

1. **Bigram** — "what character usually comes next?" A lookup table.
2. **MLP** (multi-layer perceptron) — a small neural net over the last few
   characters (embeddings + a hidden layer).
3. **GPT** (generative pre-trained transformer) — stacked Transformer blocks (multi-head attention + feed-forward +
   LayerNorm + residuals) with positional information. The real thing.

## The Concept Pages

Kid-friendly explanations of every idea, in learning order:

1. [The breadcrumb trail (autograd)](concepts/autograd.md): how a network
   remembers what it did so it can learn from mistakes.
2. [What is a token?](concepts/tokens.md): chopping text into Lego bricks.
3. [What is an embedding?](concepts/embeddings.md): giving each token a place
   on a map of meaning.
4. [Attention](concepts/attention.md): how a token decides which earlier
   letters matter.
5. [How a Transformer is built](concepts/transformer.md): stacking the pieces
   into a GPT.
6. [How a model learns](concepts/how-a-model-learns.md): loss, gradients and
   the training loop.
7. [Sampling](concepts/sampling.md): how the model chooses what to say next
   (temperature, top-k).
8. [When there's no data, grow your own](concepts/grow-your-own-data.md): the
   Pebble corpus (harvest, generate, grade).
9. [The referee](concepts/the-referee.md): vetoing illegal characters so
   generated Pebble always parses.

## Developing Alongside a Sibling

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

## PyLLM Inside PyStack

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

This project is part of the [From scratch in Python](https://robcox2910.github.io/) series.
