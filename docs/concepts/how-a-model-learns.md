# How a model learns (the guessing game)

Here's the analogy to hold onto: imagine a game where you try to guess the next
letter of a Pokémon name, over and over. Every time you guess, a friend tells you
how wrong you were. If you keep score and adjust after every round, you slowly
get better. That is exactly how our model learns.

## The four steps, on repeat

1. **Guess.** The model reads some letters and gives a score to every possible
   next letter.
2. **Measure the surprise (the *loss*).** We look at how much probability the
   model gave the *correct* next letter. Confident and right → tiny loss.
   Confident and wrong → huge loss. This number is the **loss**: lower is better.
3. **Trace the blame (the *gradient*).** We walk backward through every step the
   model took and work out, for each internal dial, "which way should I turn you,
   and how much, to make the loss smaller?" That direction-and-amount is the
   **gradient** (see [the breadcrumb trail](autograd.md)).
4. **Nudge the dials.** The optimizer turns every dial a tiny step in the
   blame-reducing direction.

Repeat thousands of times and the loss falls: the model has learned.

## A tiny worked example

Train a bigram on `"abcabcabc..."`. At first it guesses randomly, so the loss
is about the natural log of the vocab size (here 3 letters, and ln 3 ≈ 1.10).
After about a thousand steps it has noticed "after `a` comes `b`, after `b` comes
`c`" and the loss drops close to zero — it has *memorized the pattern*.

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

## Why does this matter?

Neural networks that learn from data — from Pokémon-name dreamers to giant
chatbots — all run this same loop: guess, measure surprise, trace blame, nudge. The only
differences are how big the model is and how much text it reads.
