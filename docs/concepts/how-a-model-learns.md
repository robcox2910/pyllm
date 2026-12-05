---
title: "How a language model learns: loss, gradients and training"
description: "How a language model learns by guessing the next letter, measuring its surprise (the loss), tracing the blame and nudging its weights, with a working example in Python."
---

# How a Model Learns (the Guessing Game)

Here's the analogy to hold onto: imagine a game where you try to guess the next
letter of a Pokémon name, over and over. Every time you guess, a friend tells you
how wrong you were. If you keep score and adjust after every round, you slowly
get better. That is exactly how our model learns.

## The Four Steps, on Repeat

1. **Guess.** The model reads some letters and gives a score to every possible
   next letter.
2. **Measure the surprise (the *loss*).** We look at how much probability the
   model gave the *correct* next letter. Confident and right → tiny loss.
   Confident and wrong → huge loss. This number is the **loss**: lower is better.
3. **Trace the blame (the *gradient*).** We walk backward through every step the
   model took and work out, for each internal dial, "which way should I turn you,
   and how much, to make the loss smaller?" That direction-and-amount is the
   **gradient** (see [the breadcrumb trail](autograd.md)).
4. **Nudge the dials.** The optimiser (the part of the code that updates the
   weights; PyLLM's lives in `pyllm/training/optim.py`) turns every dial a tiny step in the
   blame-reducing direction.

Repeat thousands of times and the loss falls: the model has learned.

## A Tiny Worked Example

Train a bigram (the simplest model: it only looks at the one letter before) on
`"abcabcabc..."`. At first it guesses randomly, so the loss is about the
natural log of the vocabulary size, the number of different tokens (here 3
letters, and ln 3 ≈ 1.10).
After about a thousand steps it has noticed "after `a` comes `b`, after `b` comes
`c`" and the loss drops close to zero — it has *memorised the pattern*.

You can watch it happen. Make a file of `abc` repeated 200 times, then train on
it (from a copy of the repository; leave out `uv run` if you installed with
`pip`):

```console
$ python -c "open('abc.txt', 'w').write('abc' * 200)"
$ uv run pyllm train --model bigram --corpus abc.txt --steps 1000 --seed 0 --out abc.npz
step 0: loss 1.0926
step 100: loss 0.7488
...
step 900: loss 0.0849
final loss 0.0719; saved checkpoint to abc.npz
```

## Why Does This Matter?

Neural networks that learn from data — from Pokémon-name dreamers to giant
chatbots — all run this same loop: guess, measure surprise, trace blame, nudge. The only
differences are how big the model is and how much text it reads.

## What's Next

A trained model gives a score to every possible next letter. Next, see how it
picks one in [Sampling](sampling.md).
