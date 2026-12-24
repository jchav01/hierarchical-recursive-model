# Operational architecture

## Observable world

A world assigns one of four owners to each of six objects independently.
Split the 4,096 distinct assignments into 3,072 training, 512 validation and
512 test worlds before sampling starts or wording. Reports cycle through
key, cup, book, pen, map and bag from a random offset. Each report independently
uses one of two four-token forms, for example "Ada owns key ." or
"key belongs_to Ada .". The owner stays fixed in a world.

After eight reports, predict reports nine and ten simultaneously. Their
owners appeared in reports three and four. The order and wording of the
**future** reports never enter the forecast branch. A six-report copy rule
can solve ownership exactly. The task isolates memory across a bottleneck,
with no need for external knowledge or a judge model.

## Compute graph

```mermaid
flowchart LR
    X[8 past reports] --> R[Frozen token GRU]
    R --> S[Learned report signatures]
    S --> P[Level 2 forecasts]
    P --> G[Pair constructor]
    G --> Q[Level 3 forecast]
    X --> D[Direct predictor]
    Q --> E[Independent readout]
    D --> F[Independent readout]
    E --> M[Owner accuracy and token loss]
    F --> M
    Y[Actual reports 9 and 10] --> M
```

All representation widths are 32. Train stages sequentially with AdamW
at 0.004, batch size 96, 400 updates per stage by default. Freeze each
stage before fitting the next. The generator is deterministic per seed.

1. **Reader.** Reset a GRU at each report and train the three next-token
   transitions inside it. Keep all four states. Its final state alone
   supplies the short-context baseline.
2. **Level 2.** For each report, score its four states with a learned
   linear function, softmax across positions and take a weighted sum
   of transformed states. Each signature is a vector, with no internal
   word order required. States already encode order. A two-layer MLP
   maps the last four signatures to the predicted next signature.
   Apply this same window causally at every position with zero left padding.
3. **Level 3.** Group eight Level 2 outputs into four pairs. A second
   constructor and MLP forecast the signature of the next pair of outputs.
   For training targets only, run the frozen lower stages through reports
   nine and ten. Inference ends at report eight.
4. **Direct control.** Embed the same 32 observed tokens, flatten and
   predict a 32-dimensional vector with an MLP trained directly through
   the two-report token loss. No signature supervision.

### Losses

At each higher level let z be the forecast, s the constructed future
signature, and D a linear decoder with separate logits at each position.
Optimize the sum of three mean losses with unit weights.

- Mean squared distance between z and a detached copy of s.
- Cross-entropy of D(z) on all eight future tokens.
- Cross-entropy of D(s) on the first future report at Level 2 or both
  reports at Level 3.

The observed branch teaches the constructor to retain decodable detail.
The forecast branch pressures it to extract useful features from history.
Neither guarantees that higher stages retain the facts of interest.
The decoder receives no ground-truth previous token.

### Variants

| Mode | Level 2 to Level 3 | Pair representation |
|---|---|---|
| learned | Forecast alone | Learned weighted sum |
| last | Forecast alone | Last state at both grouping stages |
| residual | Forecast plus observed report signature | Learned weighted sum |
| ordered | Same addition as residual | Linear projection of concatenated pair |

Compare ordered against residual to isolate the pair representation.
The residual path uses observations only up to the current time. It
weakens the requirement that Level 3 use only the preceding forecast.

## Evaluation and limits

Freeze every predictor. Fit separate, equally sized linear readouts on
4,096 newly sampled training examples for 120 Adam steps at 0.04. Each
sees only one 32-dimensional vector. The blank control uses zeros and
can learn class frequencies. Measure ownership accuracy separately at
each horizon and mean token negative log likelihood in nats. The JSON
also includes mean per-coordinate standard deviation. Zero indicates
a constant vector, while nonzero variation alone says little about utility.

The hierarchy has 36,895 parameters in learned mode versus 17,440 for
the direct model, excluding evaluation probes. The hierarchy uses three
training stages. Counts include unused modules in some ablations.
This is a same-history comparison with unequal compute. The short and
Level 2 controls cannot access the relevant earlier occurrence.

For a stronger follow-up, first probe the owner at each intermediate
state to locate where information disappears. Then vary reporting periods
and test on unseen periods. Compare learned boundaries with fixed ones
at a matched average number of emissions, charging the boundary detector
to the compute budget. Select settings on validation worlds, lock the
protocol and use fresh worlds for confirmation. Add a level only if
held-out gains justify its cost. Depth and report boundaries are fixed
in this implementation.
