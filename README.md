# PyLLM

Build a tiny GPT-style language model from scratch in Python, then use it to
invent Pokémon names and write code in the Pebble language.

Part of the [From scratch in Python](https://robcox2910.github.io/) series.

Built step by step with test-driven development, and every concept is explained
with analogies a 12-year-old can follow. The only dependency is numpy (for fast
array maths). The autograd engine, neural-net layers, attention, the
Transformer, the tokenizer, the optimiser, the training loop and sampling are
all ours.

## Quick Start

You need Python 3.14 or newer. Install it with `pip install fromscratch-pyllm`
and run `pyllm --seed 1`. To work from a clone you need
[uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/robcox2910/pyllm.git
cd pyllm
uv sync --all-extras
uv run pytest
```

The full docs, with a build-along [tutorial](https://robcox2910.github.io/pyllm/tutorial/),
are at https://robcox2910.github.io/pyllm/.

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
wilder), and `--top-k` is the guardrail (see [Sampling](docs/concepts/sampling.md)). Start from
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
[`docs/concepts/the-referee.md`](docs/concepts/the-referee.md).

Grow a fresh synthetic corpus with `uv run pyllm gen-corpus`. Live scoring needs
the optional `fromscratch-pebble` dependency (`uv sync --all-extras`); generation and
training work without it. See [`docs/concepts/grow-your-own-data.md`](docs/concepts/grow-your-own-data.md).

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

## Learn the Ideas

Kid-friendly explanations live in [`docs/concepts/`](docs/concepts/README.md):
the breadcrumb trail (autograd), tokens, embeddings, attention, how a Transformer
is built, how a model learns, sampling, the referee, and — the flagship lesson —
growing your own data.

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

<!-- series:start -->
## Related Projects

This project is one of a series that builds real systems "from scratch in Python" to teach how they work. See the [series home](https://robcox2910.github.io/) for the full story.

| Project | What it teaches | Repository | Docs | PyPI |
| --- | --- | --- | --- | --- |
| PyOS | Operating systems | [py-os](https://github.com/robcox2910/py-os) | [Docs](https://robcox2910.github.io/py-os/) | [fromscratch-pyos](https://pypi.org/project/fromscratch-pyos/) |
| Pebble | Compilers and programming languages | [pebble-lang](https://github.com/robcox2910/pebble-lang) | [Docs](https://robcox2910.github.io/pebble-lang/) | [fromscratch-pebble](https://pypi.org/project/fromscratch-pebble/) |
| PyDB | Relational databases | [pydb](https://github.com/robcox2910/pydb) | [Docs](https://robcox2910.github.io/pydb/) | [fromscratch-pydb](https://pypi.org/project/fromscratch-pydb/) |
| PyKV | Key-value stores | [pykv](https://github.com/robcox2910/pykv) | [Docs](https://robcox2910.github.io/pykv/) | [fromscratch-pykv](https://pypi.org/project/fromscratch-pykv/) |
| PyDocDB | Document databases | [pydoc-db](https://github.com/robcox2910/pydoc-db) | [Docs](https://robcox2910.github.io/pydoc-db/) | [fromscratch-pydocdb](https://pypi.org/project/fromscratch-pydocdb/) |
| PyGraphDB | Graph databases | [pygraphdb](https://github.com/robcox2910/pygraphdb) | [Docs](https://robcox2910.github.io/pygraphdb/) | [fromscratch-pygraphdb](https://pypi.org/project/fromscratch-pygraphdb/) |
| PyTSDB | Time-series databases | [pytsdb](https://github.com/robcox2910/pytsdb) | [Docs](https://robcox2910.github.io/pytsdb/) | [fromscratch-pytsdb](https://pypi.org/project/fromscratch-pytsdb/) |
| PyVecDB | Vector databases | [pyvecdb](https://github.com/robcox2910/pyvecdb) | [Docs](https://robcox2910.github.io/pyvecdb/) | [fromscratch-pyvecdb](https://pypi.org/project/fromscratch-pyvecdb/) |
| PyColDB | Column-family databases | [pycoldb](https://github.com/robcox2910/pycoldb) | [Docs](https://robcox2910.github.io/pycoldb/) | [fromscratch-pycoldb](https://pypi.org/project/fromscratch-pycoldb/) |
| PyCrypt | Cryptography | [pycrypt](https://github.com/robcox2910/pycrypt) | [Docs](https://robcox2910.github.io/pycrypt/) | [fromscratch-pycrypt](https://pypi.org/project/fromscratch-pycrypt/) |
| PyNet | Computer networking | [pynet](https://github.com/robcox2910/pynet) | [Docs](https://robcox2910.github.io/pynet/) | [fromscratch-pynet](https://pypi.org/project/fromscratch-pynet/) |
| PyWeb | HTTP web servers | [pyweb](https://github.com/robcox2910/pyweb) | [Docs](https://robcox2910.github.io/pyweb/) | [fromscratch-pyweb](https://pypi.org/project/fromscratch-pyweb/) |
| PyGit | Version control | [pygit](https://github.com/robcox2910/pygit) | [Docs](https://robcox2910.github.io/pygit/) | [fromscratch-pygit](https://pypi.org/project/fromscratch-pygit/) |
| PySearch | Search engines | [pysearch](https://github.com/robcox2910/pysearch) | [Docs](https://robcox2910.github.io/pysearch/) | [fromscratch-pysearch](https://pypi.org/project/fromscratch-pysearch/) |
| PyMQ | Message queues | [pymq](https://github.com/robcox2910/pymq) | [Docs](https://robcox2910.github.io/pymq/) | [fromscratch-pymq](https://pypi.org/project/fromscratch-pymq/) |
| **PyLLM** | **Language models (the brain)** | [pyllm](https://github.com/robcox2910/pyllm) | [Docs](https://robcox2910.github.io/pyllm/) | [fromscratch-pyllm](https://pypi.org/project/fromscratch-pyllm/) |
| PyScheduler | Job scheduling | [pyscheduler](https://github.com/robcox2910/pyscheduler) | [Docs](https://robcox2910.github.io/pyscheduler/) | [fromscratch-pyscheduler](https://pypi.org/project/fromscratch-pyscheduler/) |
| PyCPU | Computers from logic gates | [pycpu](https://github.com/robcox2910/pycpu) | [Docs](https://robcox2910.github.io/pycpu/) | [fromscratch-pycpu](https://pypi.org/project/fromscratch-pycpu/) |
| PyStack | Full-stack integration | [pystack](https://github.com/robcox2910/pystack) | [Docs](https://robcox2910.github.io/pystack/) | [fromscratch-pystack](https://pypi.org/project/fromscratch-pystack/) |
<!-- series:end -->

<!-- docs:start -->
## Documentation

Full docs (with kid-friendly explanations of every idea): https://robcox2910.github.io/pyllm/

## Install

[![PyPI](https://img.shields.io/pypi/v/fromscratch-pyllm)](https://pypi.org/project/fromscratch-pyllm/)

```bash
pip install fromscratch-pyllm
```

Or get the whole series at once: `pip install fromscratch-pystack`.
<!-- docs:end -->
