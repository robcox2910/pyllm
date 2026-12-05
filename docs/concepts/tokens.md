---
title: "What is a token? How language models read text"
description: "How a language model chops text into tokens, from single characters to byte-pair encoding, explained simply with working Python code."
---

# What Is a Token? (Chopping Text into Lego Bricks)

> **Analogy:** A model can't read letters the way you do. First we chop text into
> small pieces called **tokens** -- like snapping a sentence into Lego bricks --
> and give every brick a number. The model only ever sees the numbers.

## Two ways to chop

**Character tokens** (`CharTokenizer`): every single letter is its own brick.
`"cat"` becomes `c, a, t` -> `[2, 0, 19]`. Simple and lossless for any character
it has already seen (an unseen character is a KeyError), but the model has to
spell out everything one letter at a time.

**BPE tokens** (`BPETokenizer`, short for byte-pair encoding): we let the computer *learn* common chunks. It
keeps gluing together the two neighbours that show up together most often, so
pieces like `"th"`, `"ing"`, or `"ab"` become single bricks. Now the model reads
in bigger, smarter gulps.

## Encode and decode

- **Encode** = text -> numbers (chop into bricks, write down their numbers).
- **Decode** = numbers -> text (look the bricks back up and glue them together).

They are perfect opposites: `decode(encode("hello")) == "hello"`.

## Try it

```python
from pyllm.tokenizer import BPETokenizer, CharTokenizer

chars = CharTokenizer("abcdefghijklmnopqrstuvwxyz")
print(chars.encode("cat"))
print(chars.decode([2, 0, 19]))

bpe = BPETokenizer()
bpe.train("the cat sat on the mat with the hat", num_merges=5)
ids = bpe.encode("the cat")
print(ids, [bpe.decode([i]) for i in ids])
```

Output:

```text
[2, 0, 19]
cat
[15, 2, 13] ['the ', 'c', 'at']
```

The character tokenizer needs three bricks for `cat`. The BPE tokenizer was
trained on a tiny sentence where `the ` and `at` come up a lot, so it learned
them as single bricks, and `the cat` takes only three bricks instead of seven.

## Why it matters

Tokens are the model's alphabet. Every other part of PyLLM -- embeddings,
attention, the whole GPT -- works on these token numbers, never on raw letters.
