# Sampling: how the model chooses what to say next

The model never hands you a single answer. It hands you a *score for every
possible next letter*. Turning those scores into an actual choice is called
**sampling**, and how boldly we choose changes the whole personality of the
output.

## The dice analogy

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

## A tiny worked example

Scores favour `u` after `q`. At `temperature = 0.2` you'll almost always get
`qu...`. Crank it to `temperature = 1.5` and you might see `qx` or `qe` — rarer,
riskier names. `top-k = 3` keeps the surprises to the three best letters only.

## Try it yourself

PyLLM comes with a small trained model that writes Pokémon names, one letter
at a time. Here it is at three settings (inside a copy of the repository; if
you installed with `pip`, leave out `uv run`). `--seed 0` fixes the dice
rolls, so you should see the same names as here.

```console
$ uv run pyllm --temperature 0 --max-new-tokens 40
dorina
nidoqueen
nidorino
nidoking
clefa

$ uv run pyllm --seed 0 --temperature 1.5 --max-new-tokens 40
ndbell
victafble
vulpix
nizweepinbell
vi

$ uv run pyllm --seed 0 --temperature 1.5 --top-k 3 --max-new-tokens 40
gen
omarowth
hyaunte
ometapod
butterfree
```

At `0` the model always takes its best guess, so it gives the same answer every
time, mostly real names it learned during training. At `1.5` it invents new ones
like `victafble` and `nizweepinbell`. Adding `--top-k 3` keeps the boldness but
lets only the three best letters onto the dice, so the new names (`omarowth`,
`hyaunte`) still look like Pokémon. A name can be cut short at the end
(`clefa`, `vi`) because the model stops after 40 characters.

## Why does this matter?

Sampling is the knob between *boring-but-correct* and *creative-but-chaotic*.
Many chatbots and other text-writing programs have a setting like this under
the hood; picking it well can be the difference between a dull answer and a
delightful one.
