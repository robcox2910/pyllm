---
title: "What is an embedding? A map of meaning"
description: "How a language model turns each token number into a list of numbers that places it on a learned map of meaning, explained simply with Python."
---

# What Is an Embedding? (A Map of Meaning)

> **Analogy:** An embedding gives every token its own spot on a giant "map of
> meaning". Tokens that mean similar things end up close together, the way
> similar towns sit near each other on a real map.

## From a Number to a Vector

A token id like `42` is just a label -- it tells us nothing about meaning. An
`Embedding` is a big lookup table with one row of numbers per token. We swap each
id for its row (its **vector**). That little list of numbers is the token's
position on the map.

```text
id 42  -->  [ 0.13, -0.88, 0.42, ... ]
```

## The Map Is *Learned*

At the start every row is random -- the map is nonsense. As the model trains
(practises guessing and learns from its mistakes),
tokens that get used in similar ways drift toward each other. Nobody tells the
model "cat and dog are similar"; it discovers it, and the map arranges itself.

## Why Does This Matter?

Only the rows the model actually uses get nudged when learning (look at
`embedding`'s breadcrumb rule in [the breadcrumb trail](autograd.md)). Embeddings turn cold id numbers into rich
vectors that attention and the Transformer can actually reason about.

## What's Next

Each token now has a place on the map. Next, see how tokens look back at each
other in [Attention](attention.md).
