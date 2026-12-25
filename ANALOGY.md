# Can one sentence change transfer to another?

A frozen SmolLM2-135M supplied the vectors. No network was trained.
The experiment ranks supplied sentences. It does not generate a sentence
or modify the model during generation.

## A case where the starting sentence matters

Test pair 6 uses two demonstrations with the same endpoint, "A mechanic
at the garage tightens a rusty bolt." The query is always "An assistant
in the lab did not connect a red cable."

| Demonstration starts with | Change | Winning candidate |
|---|---|---|
| A mechanic at the garage tightened a rusty bolt. | Past to present | An assistant in the lab does not connect a red cable. |
| A mechanic at the garage does not tighten a rusty bolt. | Remove negation | An assistant in the lab connected a red cable. |

Both choices were correct for 8 of 12 test pairs. The two individual
scores were 9/12 and 11/12. This separate check is excluded from the
84 primary trials. An algorithm receiving only the common endpoint and
query would have identical inputs in both cases.

## Primary results

Each column counts correct top choices out of 12 unrelated sentence pairs.
The average uses the known change label to select six development examples.
That gives it more information than the single demonstration.

| Change | One example | Six-example average | Token counts |
|---|---:|---:|---:|
| Present to past | 6 | 11 | 0 |
| Past to present | 6 | 11 | 0 |
| Add negation | 11 | 12 | 11 |
| Remove negation | 11 | 10 | 0 |
| Make a question | 11 | 12 | 5 |
| Make passive | 7 | 8 | 4 |
| Substitute a contrasting verb | 0 | 0 | 0 |
| Total out of 84 | 52 | 64 | 20 |

The single shift increased cosine similarity to the target in 59 trials.
Adding B to C without subtracting A won 10. A random different change
from a development example won 1. Reversing the shift or swapping to a
specified wrong change won none. Copying B or leaving C alone scores zero
by construction because both are among the candidates and neither is D.

Token counts and the ten-candidate stress test were added after seeing
initial scores. Two extra candidates with different content but the target
form left the single-shift score unchanged. These controls are exploratory.

## Protocol

- Each consecutive pair of rows in analogy.py supplies demonstration and
  application content. Six pairs for selection, twelve for testing. Base
  verbs are disjoint. The same grammatical operations recur in both sets.
- Extract the last real token or the unweighted mean of nonpadding tokens
  from each of 30 layer outputs, including punctuation. No special tokens.
  The final output includes the model's final normalization.
- Pick the highest development accuracy for C + B - A across the seven
  primary changes. First maximum wins. Layer 13 mean won with 34/42.
  All main scores use this one choice. Other layer scores are descriptive.
- Rank by cosine against seven forms of the application sentence (present,
  past, negative, question, passive, contrast and past negative) and B.
  Require a lead greater than 0.000001 over every distractor.
- The paired bootstrap in the JSON resamples the 12 content pairs together
  with all their changes, 10,000 times. Single minus average was -14.3
  percentage points, with an approximate 95% interval of -23.8 to -3.6.
  These hand-written examples are few and share templates. The interval
  describes sensitivity to resampling them, not generalization to language.
  Only compare top-choice metrics with other top-choice metrics.
- Some contrasts are loose alternatives, such as waking versus calming.
  The task mixes different relations and does not establish a general
  result about antonyms. Recurring punctuation, auxiliary verbs and word
  order can explain part of the grammatical performance. No claim about
  an abstract semantic operation or the need for a larger model follows.

## Run on CPU

Use Python 3.13 and the repository's existing Transformers dependencies.

```sh
python -m pip install -r requirements-compass.txt
python analogy.py
python -m unittest -q
```

The first online run downloads the pinned checkpoint. To use an existing
copy, pass --model with its directory. Set --out to use another results
directory. Each batch contains up to 12 sentences. Full token activations
are released after pooling. Pooled vectors stay in RAM until scoring finishes.
Only metrics go to disk. The pretrained weights remain available for reuse.

[Summary](results/analogy.json) · [Trial records](results/analogy_trials.csv) · [Layer sweep](results/analogy_layers.csv) · [Sentences and code](analogy.py)
